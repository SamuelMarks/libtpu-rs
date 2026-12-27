"""Type stubs for `libtpu._webgpu_bridge` (`Pyodide` & async `WebGPU` + `WGSL` helpers)."""

import ctypes
from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol, TypeAlias, runtime_checkable

class _LibTpuCStatusBridge(ctypes.Structure):
    """C ABI `LibTpuCStatus` mirror (`code`, `message`)."""

    code: int
    message: bytes | None

class _LibTpuLowerWgslBundleArgs(ctypes.Structure):
    """C ABI `LibTpuLowerWgslBundleArgs` for `libtpu_rs_lower_hlo_to_wgsl_bundle_proto`."""

    struct_size: int
    format_ptr: bytes | None
    format_len: int
    code_ptr: int
    code_len: int
    tpu_generation: int
    wgsl_dispatch_mode: int
    adapter_feature_mask: int
    num_shards: int
    out_bytes: int
    max_out_len: int
    actual_out_len: ctypes._Pointer[ctypes.c_size_t]

@runtime_checkable
class JsWebGpuBufferBridge(Protocol):
    """Protocol implemented by JS/Pyodide `LibTpuWebBufferHandle` proxies."""

    def to_bytes_async(self) -> Awaitable[bytes]:
        """Reads device-resident `GPUBuffer` bytes back asynchronously.

        Returns:
            Awaitable resolving to raw little-endian tensor bytes.
        """
        ...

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
        ...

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
        ...

WebGpuJsClientFactory: TypeAlias = Callable[[str, str], Awaitable[JsWebGpuClientBridge | None]]

def is_pyodide_runtime(*, platform: str | None = ...) -> bool:
    """Returns `True` when running inside an in-browser Pyodide / Emscripten Python interpreter.

    Args:
        platform: Optional platform override for testing (defaults to `sys.platform`).

    Returns:
        `True` if the active platform is `"emscripten"` or `"wasi"`.
    """
    ...

def configure_pyodide_default_init_args(*, platform: str | None = ...) -> str:
    """Configures `LIBTPU_INIT_ARGS` for synchronous `wasm32_simd128` execution inside Pyodide.

    Args:
        platform: Optional platform override for testing (defaults to `sys.platform`).

    Returns:
        Effective `LIBTPU_INIT_ARGS` flag string after optional Pyodide defaulting.
    """
    ...

def lower_hlo_to_wgsl_bundle_proto(
    source: str | bytes,
    *,
    program_format: str = ...,
    generation: str = ...,
    wgsl_mode: str = ...,
    adapter_feature_mask: int = ...,
    num_shards: int = ...,
) -> bytes:
    """Lowers an MLIR / `StableHLO` / `HLO` module into `WgslExecutableBundleProto` bytes.

    Args:
        source: Textual or binary MLIR bytecode / `StableHLO` / `VHLO` / `HLO` module payload.
        program_format: Input format (`"mlir"`, `"hlo"`, or `"hlo_with_config"`).
        generation: Target Cloud TPU generation (`"v2"`..`"v7x"`).
        wgsl_mode: Lowering mode (`"auto"`, `"fused_kernels"`, `"raw_vliw_vm"`, `"wasm_simd128"`).
        adapter_feature_mask: Bitmask of `WgpuAdapterFeatureMask` flags (`1 = SHADER_F16`).
        num_shards: Participating virtual TPU shard count (`>= 1`).

    Returns:
        Serialized `libtpu.ext.WgslExecutableBundleProto` binary protobuf bytes.
    """
    ...

async def webgpu_execute_async(
    mlir_or_hlo: str | bytes,
    inputs: Sequence[bytes],
    *,
    input_shapes: Sequence[Sequence[int]],
    dtype: str = ...,
    generation: str = ...,
    wgsl_mode: str = ...,
    js_web_client_factory: WebGpuJsClientFactory | None = ...,
) -> list[bytes]:
    """Executes an MLIR / `StableHLO` / `HLO` module via Browser `WebGPU` or `wasm32_simd128`.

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
    """
    ...

async def webgpu_execute_raw_vliw_async(
    generation: str,
    imem_bytes: bytes,
    inputs: Sequence[bytes],
    output_byte_lengths: Sequence[int],
    *,
    sc_imem_bytes: bytes = ...,
    js_web_client_factory: WebGpuJsClientFactory | None = ...,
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
    """
    ...
