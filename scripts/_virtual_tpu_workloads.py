"""Declarative workload catalog, SIMD ISA scaling worker, and `float64` references for Phase 3.

Defines all 25 head-to-head Emulated-TPU vs. Native-CPU workload specifications across
Categories 1–5 (`JAX`, `PyTorch`, `TensorFlow`, `Keras 3`, and `LLM Serving`), intra-host
`--xla_tpu_host_isa` SIMD scaling microbenchmarks, and precision reference helpers.
"""

from __future__ import annotations

import importlib
import platform
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Final, Protocol, TypedDict, cast

import numpy as np
import numpy.typing as npt

from scripts._benchmark_integrity import (
    WorkloadProvenanceTelemetryDict,
    compute_telemetry_delta,
    sample_rusage_and_counters,
)

F64Array = npt.NDArray[np.float64]
F32Array = npt.NDArray[np.float32]
I32Array = npt.NDArray[np.int32]

ARM64_ISA_ORDER: Final[tuple[str, ...]] = (
    "scalar_portable",
    "aarch64_neon",
    "aarch64_neon_bf16",
)

X86_64_ISA_ORDER: Final[tuple[str, ...]] = (
    "scalar_portable",
    "x86_avx2_fma",
    "x86_avx512_fma",
    "x86_avx512_bf16",
    "x86_amx_bf16",
)

ISA_NAME_TO_LEVEL: Final[dict[str, int]] = {
    "scalar_portable": 0,
    "aarch64_neon": 1,
    "aarch64_neon_bf16": 2,
    "x86_avx2_fma": 3,
    "x86_avx512_fma": 4,
    "x86_avx512_bf16": 5,
    "x86_avx512_fp16_fp8": 6,
    "x86_amx_bf16": 7,
}


class DynFrameworkHandle(Protocol):
    """Recursive structural protocol wrapping dynamically imported ML framework modules."""

    def __getattr__(self, name: str) -> DynFrameworkHandle:
        """Accesses dynamic module/tensor attribute.

        Args:
            name: Attribute identifier.

        Returns:
            Wrapped dynamic handle.
        """

    def __call__(self, *args: object, **kwargs: object) -> DynFrameworkHandle:
        """Invokes dynamic framework callable.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Wrapped dynamic handle.
        """

    def __getitem__(self, key: object) -> DynFrameworkHandle:
        """Indexes dynamic tensor or sequence.

        Args:
            key: Slice or index key.

        Returns:
            Wrapped dynamic handle.
        """

    def __setitem__(self, key: object, value: object) -> None:
        """Mutates dynamic index or layout map entry.

        Args:
            key: Target index/key.
            value: Assigned value.
        """

    def __add__(self, other: object) -> DynFrameworkHandle:
        """Elementwise addition.

        Args:
            other: Right operand.

        Returns:
            Sum handle.
        """

    def __sub__(self, other: object) -> DynFrameworkHandle:
        """Elementwise subtraction.

        Args:
            other: Right operand.

        Returns:
            Difference handle.
        """

    def __mul__(self, other: object) -> DynFrameworkHandle:
        """Elementwise multiplication.

        Args:
            other: Right operand.

        Returns:
            Product handle.
        """

    def __rmul__(self, other: object) -> DynFrameworkHandle:
        """Reflected elementwise multiplication.

        Args:
            other: Left scalar or tensor operand.

        Returns:
            Product handle.
        """

    def __radd__(self, other: object) -> DynFrameworkHandle:
        """Reflected elementwise addition.

        Args:
            other: Left scalar or tensor operand.

        Returns:
            Sum handle.
        """

    def __iter__(self) -> Iterator[DynFrameworkHandle]:
        """Iterates over tuple/list/device handles.

        Returns:
            Iterator of wrapped handles.
        """

    def __truediv__(self, other: object) -> DynFrameworkHandle:
        """Elementwise division.

        Args:
            other: Divisor operand.

        Returns:
            Quotient handle.
        """

    def __neg__(self) -> DynFrameworkHandle:
        """Unary negation.

        Returns:
            Negated handle.
        """

    def __enter__(self) -> DynFrameworkHandle:
        """Enters framework context manager.

        Returns:
            Active context handle.
        """

    def __exit__(self, *args: object) -> None:
        """Exits framework context manager.

        Args:
            *args: Exception triple.
        """


def as_dyn(obj: object) -> DynFrameworkHandle:
    """Casts an imported framework object to `DynFrameworkHandle`.

    Args:
        obj: Imported Python module or tensor object.

    Returns:
        Typed `DynFrameworkHandle` view.
    """
    return cast(DynFrameworkHandle, obj)


@dataclass(frozen=True)
class VirtualTpuWorkloadSpec:
    """Declarative specification for one head-to-head Emulated-TPU vs. Native-CPU workload.

    Attributes:
        name: Canonical snake_case workload identifier.
        category: Category key (`"jax"`, `"pytorch"`, `"tensorflow"`, `"keras3"`, `"serving"`).
        framework: Target ML framework (`"jax"`, `"pytorch"`, `"tensorflow"`, `"keras3"`).
        dtype: Primary compute precision label (`"bf16"`, `"fp8_e4m3"`, `"mxfp4"`, `"f32"`, etc.).
        shape_desc: Human-readable tensor shape summary for full-scale execution.
        flops: Full-scale floating-point operations per invocation (`0` for non-FLOP kernels).
        tokens_per_call: Tokens processed per invocation (`> 0` for LLM serving workloads).
        virtual_topology: Virtual TPU mesh bounds (`"1,1,1"` or `"2,2,1"`).
        tpu_generation: Target TPU generation flag (`"v6e"` or `"v7x"`).
        tolerance: Maximum permissible normalized `|out - ref_f64|` error.
    """

    name: str
    category: str
    framework: str
    dtype: str
    shape_desc: str
    flops: int
    tokens_per_call: int
    virtual_topology: str
    tpu_generation: str
    tolerance: float


@dataclass(frozen=True)
class IsaScalingSpec:
    """Specification for an intra-host `--xla_tpu_host_isa` SIMD scaling microbenchmark.

    Attributes:
        name: Canonical scaling benchmark identifier.
        dtype: Input dtype (`"bf16"`, `"fp8_e4m3"`, or `"f32"`).
        m: Left-hand row dimension (`M`).
        k: Shared contraction dimension (`K`).
        n: Right-hand column dimension (`N`).
    """

    name: str
    dtype: str
    m: int
    k: int
    n: int

    def flops(self) -> int:
        """Computes dense GEMM FLOP count `2 * M * K * N`.

        Returns:
            Total floating-point operations per GEMM call.
        """
        return 2 * self.m * self.k * self.n


class _OptionalBackendTelemetry(TypedDict, total=False):
    """Optional `getrusage` host-CPU utilization & provenance telemetry on `BackendTimingSample`."""

    telemetry: WorkloadProvenanceTelemetryDict


class BackendTimingSample(_OptionalBackendTelemetry):
    """Per-backend measurement payload emitted by an isolated worker run."""

    status: str
    framework_version: str
    backend_mode: str
    cold_compile_ms: float
    warm_min_ms: float
    warm_median_ms: float
    gflops_per_sec: float
    tokens_per_sec: float
    ttft_ms: float
    itl_ms: float
    max_abs_diff_vs_f64_ref: float
    active_simd_isa: str
    note: str


class DifferentialWorkloadRow(TypedDict):
    """Combined head-to-head Emulated-TPU vs. Native-CPU benchmark row."""

    name: str
    category: str
    framework: str
    dtype: str
    shape_desc: str
    virtual_chip_topology: str
    host_os_arch: str
    active_simd_isa: str
    cpu_cold_ms: float
    tpu_cold_ms: float
    speedup_cold_vs_cpu: float
    cpu_warm_median_ms: float
    tpu_warm_min_ms: float
    tpu_warm_median_ms: float
    cpu_gflops_per_sec: float
    tpu_gflops_per_sec: float
    cpu_tokens_per_sec: float
    tpu_tokens_per_sec: float
    cpu_ttft_ms: float
    tpu_ttft_ms: float
    cpu_itl_ms: float
    tpu_itl_ms: float
    speedup_warm_vs_cpu: float
    max_abs_diff_vs_f64_ref: float
    parity_passed: bool
    cpu_note: str


class IsaScalingRow(TypedDict):
    """Single intra-host `--xla_tpu_host_isa` SIMD scaling measurement row."""

    workload: str
    dtype: str
    shape_desc: str
    simd_isa: str
    warm_min_ms: float
    warm_median_ms: float
    gflops_per_sec: float
    speedup_vs_scalar: float
    max_abs_diff_vs_scalar: float


class BugCatcherResult(TypedDict):
    """Result record for one pre-quota real-TPU bug-detection diagnostic test."""

    name: str
    category: str
    passed: bool
    diagnostic_code: str
    elapsed_ms: float
    summary: str


def quantize_bf16_np(arr: F64Array) -> F64Array:
    """Rounds `float64` values to IEEE-754 `bfloat16` round-to-nearest-even precision.

    Args:
        arr: Source `float64` array.

    Returns:
        `float64` array rounded to exact `bfloat16` grid points.
    """
    f32 = arr.astype(np.float32)
    bits = f32.view(np.dtype(np.uint32))
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = ((bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16)) << np.uint32(16)
    return np.asarray(rounded.view(np.dtype(np.float32)), dtype=np.float64)


def quantize_fp8_e4m3fn_np(arr: F64Array) -> F64Array:
    """Quantizes `float64` values to `float8_e4m3fn` (`[-448, 448]`), returning `float64`.

    Args:
        arr: Source `float64` array.

    Returns:
        `float64` array quantized to `float8_e4m3fn` representable values.
    """
    clipped = np.clip(arr, -448.0, 448.0)
    try:
        mld = as_dyn(importlib.import_module("ml_dtypes"))
        f8_dt = cast(np.dtype[np.generic], mld.float8_e4m3fn)
        q_arr = np.asarray(clipped.astype(np.float32)).astype(f8_dt).astype(np.float32)
        return np.asarray(q_arr, dtype=np.float64)
    except ImportError:
        return quantize_bf16_np(clipped)


def encode_bf16_bytes(arr: F64Array) -> bytes:
    """Packs a `float64` array into little-endian `uint16` `bfloat16` raw bytes.

    Args:
        arr: Source `float64` array.

    Returns:
        Packed `2 * arr.size` byte buffer.
    """
    f32 = arr.astype(np.float32)
    bits = f32.view(np.dtype(np.uint32))
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    u16 = np.asarray((bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16), dtype=np.dtype("<u2"))
    return u16.tobytes()


def encode_fp8_e4m3fn_bytes(arr: F64Array) -> tuple[bytes, F64Array]:
    """Packs a `float64` array into 1-byte `F8E4M3FN` raw bytes and returns quantized `float64`.

    Args:
        arr: Source `float64` array.

    Returns:
        Tuple `(raw_fp8_bytes, quantized_f64_array)`.
    """
    mld = as_dyn(importlib.import_module("ml_dtypes"))
    clipped = np.clip(arr, -448.0, 448.0)
    q_f8 = np.asarray(clipped.astype(np.float32)).astype(
        cast(np.dtype[np.generic], mld.float8_e4m3fn)
    )
    q_f64 = np.asarray(q_f8.astype(np.float32), dtype=np.float64)
    return (q_f8.tobytes(), q_f64)


def mxfp_quantize_blocks(arr: F64Array, block_size: int, is_fp4: bool) -> F64Array:
    """Quantizes `arr` using OCP MX `E8M0` shared block exponents (`MXFP4` or `MXFP8`).

    Args:
        arr: Input `float64` matrix whose last axis is divisible by `block_size`.
        block_size: Shared-exponent block width (`32`).
        is_fp4: When `True`, uses `E2M1` `MXFP4` grid; else `E4M3` `MXFP8` grid.

    Returns:
        Block-dequantized `float64` reference matrix.
    """
    orig_shape = arr.shape
    blocks = arr.reshape((-1, block_size))
    amax = np.maximum(np.max(np.abs(blocks), axis=-1, keepdims=True), 2.0**-126)
    max_norm = 6.0 if is_fp4 else 448.0
    e8m0 = np.exp2(np.ceil(np.log2(amax / max_norm)))
    scaled = blocks / e8m0
    if is_fp4:
        grid = np.array(
            [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
            dtype=np.float64,
        )
        idx = np.argmin(np.abs(scaled[..., None] - grid), axis=-1)
        q_blk = grid[idx] * e8m0
    else:
        q_blk = quantize_fp8_e4m3fn_np(scaled) * e8m0
    return np.asarray(q_blk.reshape(orig_shape), dtype=np.float64)


def normalized_max_diff(actual: F64Array, ref: F64Array) -> float:
    """Computes scale-normalized `max(|actual - ref|) / max(1.0, max(|ref|))`.

    Args:
        actual: Observed output array converted to `float64`.
        ref: Reference `float64` output array.

    Returns:
        Normalized maximum absolute difference.
    """
    denom = max(1.0, float(np.max(np.abs(ref)))) if ref.size > 0 else 1.0
    return float(np.max(np.abs(actual - ref))) / denom if actual.size > 0 else 0.0


_RAW_CATALOG_ROWS: Final[tuple[tuple[str, str, str, str, str, int, int, str, str, float], ...]] = (
    (
        "jax_gemm_1024_bf16",
        "jax",
        "jax",
        "bf16",
        "1024x1024x1024",
        2147483648,
        0,
        "1,1,1",
        "v6e",
        1.0e-4,
    ),
    (
        "jax_gemm_2048_bf16",
        "jax",
        "jax",
        "bf16",
        "2048x2048x2048",
        17179869184,
        0,
        "1,1,1",
        "v6e",
        1.0e-4,
    ),
    (
        "jax_gemm_1024_fp8_e4m3",
        "jax",
        "jax",
        "fp8_e4m3",
        "1024x1024x1024",
        2147483648,
        0,
        "1,1,1",
        "v6e",
        1.0e-4,
    ),
    (
        "jax_gemm_2048_fp8_e4m3",
        "jax",
        "jax",
        "fp8_e4m3",
        "2048x2048x2048",
        17179869184,
        0,
        "1,1,1",
        "v6e",
        1.0e-4,
    ),
    (
        "jax_ironwood_mxfp4_block32_gemm",
        "jax",
        "jax",
        "mxfp4_e2m1",
        "1024x1024 (blk=32)",
        2147483648,
        0,
        "1,1,1",
        "v7x",
        2.5e-4,
    ),
    (
        "jax_ironwood_mxfp8_block32_gemm",
        "jax",
        "jax",
        "mxfp8_e4m3",
        "1024x1024 (blk=32)",
        2147483648,
        0,
        "1,1,1",
        "v7x",
        2.5e-4,
    ),
    (
        "jax_gemm_1024_f32",
        "jax",
        "jax",
        "f32",
        "1024x1024x1024",
        2147483648,
        0,
        "1,1,1",
        "v6e",
        5.0e-6,
    ),
    (
        "jax_pallas_mosaic_block_kernel",
        "jax",
        "jax",
        "f32",
        "1024x1024 Mosaic VMEM",
        4194304,
        0,
        "1,1,1",
        "v6e",
        5.0e-6,
    ),
    (
        "jax_gqa_flash_attention_fwd_bwd",
        "jax",
        "jax",
        "bf16",
        "B=2,Hq=8,Hkv=2,S=512,D=64",
        3221225472,
        0,
        "1,1,1",
        "v6e",
        2.5e-3,
    ),
    (
        "jax_threefry_prng_1m",
        "jax",
        "jax",
        "f32",
        "1,048,576 Threefry2x32",
        20971520,
        0,
        "1,1,1",
        "v6e",
        5.0e-6,
    ),
    (
        "jax_sparsecore_1m_adagrad_probed",
        "jax",
        "jax",
        "f32",
        "1,000,000x16 (4096 idx)",
        393216,
        0,
        "1,1,1",
        "v6e",
        5.0e-6,
    ),
    (
        "jax_sparsecore_1m_adagrad_donated",
        "jax",
        "jax",
        "f32",
        "1,000,000x16 donated",
        393216,
        0,
        "1,1,1",
        "v6e",
        5.0e-6,
    ),
    (
        "jax_shard_map_4chip_3d_megatron_tp",
        "jax",
        "jax",
        "bf16",
        "4-chip [4,256,1024] TP",
        12884901888,
        1024,
        "2,2,1",
        "v6e",
        2.0e-3,
    ),
    (
        "pytorch_gemm_1024_bf16",
        "pytorch",
        "pytorch",
        "bf16",
        "1024x1024x1024",
        2147483648,
        0,
        "1,1,1",
        "v6e",
        1.0e-4,
    ),
    (
        "pytorch_gemm_2048_bf16",
        "pytorch",
        "pytorch",
        "bf16",
        "2048x2048x2048",
        17179869184,
        0,
        "1,1,1",
        "v6e",
        1.0e-4,
    ),
    (
        "pytorch_gemm_1024_f32",
        "pytorch",
        "pytorch",
        "f32",
        "1024x1024x1024",
        2147483648,
        0,
        "1,1,1",
        "v6e",
        5.0e-6,
    ),
    (
        "pytorch_sdpa_rmsnorm_train_step_bf16",
        "pytorch",
        "pytorch",
        "bf16",
        "B=2,S=256,H=512 SDPA+SwiGLU",
        4831838208,
        512,
        "1,1,1",
        "v6e",
        5.0e-3,
    ),
    (
        "tf_gemm_1024_bf16",
        "tensorflow",
        "tensorflow",
        "bf16",
        "1024x1024x1024",
        2147483648,
        0,
        "1,1,1",
        "v6e",
        1.0e-4,
    ),
    (
        "tf_gemm_1024_f32",
        "tensorflow",
        "tensorflow",
        "f32",
        "1024x1024x1024",
        2147483648,
        0,
        "1,1,1",
        "v6e",
        5.0e-6,
    ),
    (
        "tf_tpu_strategy_4chip_residual_mlp_bf16",
        "tensorflow",
        "tensorflow",
        "bf16",
        "4-chip TPUStrategy [256,1024]",
        4294967296,
        0,
        "2,2,1",
        "v6e",
        2.0e-3,
    ),
    (
        "tf_tpu_embedding_sparsecore_lookup_update",
        "tensorflow",
        "tensorflow",
        "f32",
        "1,000,000x16 TPUEmbedding",
        393216,
        0,
        "1,1,1",
        "v6e",
        5.0e-6,
    ),
    (
        "keras3_mixed_bf16_swiglu_mlp",
        "keras3",
        "keras3",
        "bf16",
        "[256,1024->2048->1024] BF16",
        3221225472,
        0,
        "1,1,1",
        "v6e",
        5.0e-3,
    ),
    (
        "keras3_model_parallel_4chip_transformer",
        "keras3",
        "keras3",
        "bf16",
        "4-chip ModelParallel [256,1024]",
        3221225472,
        0,
        "2,2,1",
        "v6e",
        5.0e-3,
    ),
    (
        "serving_prefill_4chip_tp_bf16_fp8",
        "serving",
        "jax",
        "bf16+fp8",
        "4-chip [B=2,S=512,H=2048] prefill",
        34359738368,
        1024,
        "2,2,1",
        "v6e",
        2.5e-3,
    ),
    (
        "serving_decode_pallas_paged_kv_bf16",
        "serving",
        "jax",
        "bf16",
        "[B=4,S=1,H=2048] 4096-ctx PagedKV",
        167772160,
        4,
        "1,1,1",
        "v6e",
        1.0e-3,
    ),
)


def get_differential_workload_catalog() -> tuple[VirtualTpuWorkloadSpec, ...]:
    """Returns all 25 declarative head-to-head Emulated-TPU vs. Native-CPU workload specs.

    Returns:
        Immutable tuple of `VirtualTpuWorkloadSpec` entries across Categories 1–5.
    """
    return tuple(VirtualTpuWorkloadSpec(*row) for row in _RAW_CATALOG_ROWS)


def get_isa_scaling_specs(*, quick: bool = False) -> tuple[IsaScalingSpec, ...]:
    """Returns the intra-host `--xla_tpu_host_isa` SIMD scaling microbenchmark catalog.

    Args:
        quick: When `True`, uses compact `128x128` / `256x256` shapes for `< 15 s` CI smoke runs.

    Returns:
        Tuple of `IsaScalingSpec` GEMM configurations covering `BF16`, `F8E4M3FN`, `F32`,
        and skinny-`M` decode.
    """
    if quick:
        return (
            IsaScalingSpec("gemm_1024_bf16", "bf16", 128, 128, 128),
            IsaScalingSpec("gemm_1024_fp8_e4m3", "fp8_e4m3", 128, 128, 128),
            IsaScalingSpec("gemm_1024_f32", "f32", 128, 128, 128),
            IsaScalingSpec("decode_skinny_m4_2048_bf16", "bf16", 4, 256, 256),
        )
    return (
        IsaScalingSpec("gemm_1024_bf16", "bf16", 1024, 1024, 1024),
        IsaScalingSpec("gemm_2048_bf16", "bf16", 2048, 2048, 2048),
        IsaScalingSpec("gemm_1024_fp8_e4m3", "fp8_e4m3", 1024, 1024, 1024),
        IsaScalingSpec("gemm_2048_fp8_e4m3", "fp8_e4m3", 2048, 2048, 2048),
        IsaScalingSpec("gemm_1024_f32", "f32", 1024, 1024, 1024),
        IsaScalingSpec("decode_skinny_m4_2048_bf16", "bf16", 4, 2048, 2048),
    )


def host_isa_sweep_order(
    machine: str | None = None,
    max_physical_level: int | None = None,
) -> tuple[str, ...]:
    """Determines the ordered `--xla_tpu_host_isa` sweep levels supported on the active CPU.

    Args:
        machine: Optional `platform.machine()` override.
        max_physical_level: Optional physical `SimdIsaLevel` discriminant ceiling.

    Returns:
        Ordered tuple starting with `"scalar_portable"` up to the host's highest SIMD tier.
    """
    arch = (machine if machine is not None else platform.machine()).lower()
    if arch in ("arm64", "aarch64"):
        candidates = ARM64_ISA_ORDER
    elif arch in ("x86_64", "amd64"):
        candidates = X86_64_ISA_ORDER
    else:
        return ("scalar_portable",)

    if max_physical_level is None:
        return candidates
    filtered = tuple(
        name for name in candidates if ISA_NAME_TO_LEVEL.get(name, 0) <= max_physical_level
    )
    return filtered if filtered else ("scalar_portable",)


def execute_tpu_gemm_via_pjrt(
    a_f64: F64Array,
    b_f64: F64Array,
    dtype: str,
    iterations: int,
) -> tuple[float, float, float, F64Array]:
    """Compiles and benchmarks an un-elided `DotGeneral` on `libtpu.TpuClient`.

    Args:
        a_f64: Left-hand `[M, K]` matrix in `float64`.
        b_f64: Right-hand `[K, N]` matrix in `float64`.
        dtype: Element precision (`"bf16"`, `"fp8_e4m3"`, or `"f32"`).
        iterations: Number of warm timed iterations (`>= 2`).

    Returns:
        Tuple `(cold_compile_ms, warm_min_ms, warm_median_ms, output_f64)`.
    """
    import libtpu

    m_dim, k_dim = int(a_f64.shape[0]), int(a_f64.shape[1])
    n_dim = int(b_f64.shape[1])
    t_out = f"tensor<{m_dim}x{n_dim}xf32>"
    with libtpu.TpuClient() as client:
        if dtype == "bf16":
            ta, tb = f"tensor<{m_dim}x{k_dim}xbf16>", f"tensor<{k_dim}x{n_dim}xbf16>"
            mlir = (
                f"module @gemm_bf16 {{\n"
                f"  func.func @main(%a: {ta}, %b: {tb}) -> {t_out} {{\n"
                f"    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]"
                f" : ({ta}, {tb}) -> {t_out}\n"
                f"    return %c : {t_out}\n"
                f"  }}\n"
                f"}}\n"
            )
            ba = client.buffer_from_bytes(
                0, libtpu.DataType.BF16, encode_bf16_bytes(a_f64), [m_dim, k_dim]
            )
            bb = client.buffer_from_bytes(
                0, libtpu.DataType.BF16, encode_bf16_bytes(b_f64), [k_dim, n_dim]
            )
            warm_pairs = [
                (ba, bb),
                (
                    client.buffer_from_bytes(
                        0,
                        libtpu.DataType.BF16,
                        encode_bf16_bytes(a_f64 + 0.0078125),
                        [m_dim, k_dim],
                    ),
                    client.buffer_from_bytes(
                        0,
                        libtpu.DataType.BF16,
                        encode_bf16_bytes(b_f64 - 0.0078125),
                        [k_dim, n_dim],
                    ),
                ),
                (
                    client.buffer_from_bytes(
                        0,
                        libtpu.DataType.BF16,
                        encode_bf16_bytes(a_f64 - 0.0078125),
                        [m_dim, k_dim],
                    ),
                    client.buffer_from_bytes(
                        0,
                        libtpu.DataType.BF16,
                        encode_bf16_bytes(b_f64 + 0.0078125),
                        [k_dim, n_dim],
                    ),
                ),
            ]
        elif dtype == "fp8_e4m3":
            ta8, tb8 = f"tensor<{m_dim}x{k_dim}xf8E4M3FN>", f"tensor<{k_dim}x{n_dim}xf8E4M3FN>"
            tab, tbb = f"tensor<{m_dim}x{k_dim}xbf16>", f"tensor<{k_dim}x{n_dim}xbf16>"
            mlir = (
                f"module @gemm_fp8 {{\n"
                f"  func.func @main(%a: {ta8}, %b: {tb8}) -> {t_out} {{\n"
                f"    %ab = stablehlo.convert %a : ({ta8}) -> {tab}\n"
                f"    %bb = stablehlo.convert %b : ({tb8}) -> {tbb}\n"
                f"    %c = stablehlo.dot_general %ab, %bb, contracting_dims = [1] x [0]"
                f" : ({tab}, {tbb}) -> {t_out}\n"
                f"    return %c : {t_out}\n"
                f"  }}\n"
                f"}}\n"
            )
            ab_raw, _ = encode_fp8_e4m3fn_bytes(a_f64)
            bb_raw, _ = encode_fp8_e4m3fn_bytes(b_f64)
            ba = client.buffer_from_bytes(0, libtpu.DataType.F8E4M3FN, ab_raw, [m_dim, k_dim])
            bb = client.buffer_from_bytes(0, libtpu.DataType.F8E4M3FN, bb_raw, [k_dim, n_dim])
            ab_raw1, _ = encode_fp8_e4m3fn_bytes(a_f64 + 0.0625)
            bb_raw1, _ = encode_fp8_e4m3fn_bytes(b_f64 - 0.0625)
            ab_raw2, _ = encode_fp8_e4m3fn_bytes(a_f64 - 0.0625)
            bb_raw2, _ = encode_fp8_e4m3fn_bytes(b_f64 + 0.0625)
            warm_pairs = [
                (ba, bb),
                (
                    client.buffer_from_bytes(0, libtpu.DataType.F8E4M3FN, ab_raw1, [m_dim, k_dim]),
                    client.buffer_from_bytes(0, libtpu.DataType.F8E4M3FN, bb_raw1, [k_dim, n_dim]),
                ),
                (
                    client.buffer_from_bytes(0, libtpu.DataType.F8E4M3FN, ab_raw2, [m_dim, k_dim]),
                    client.buffer_from_bytes(0, libtpu.DataType.F8E4M3FN, bb_raw2, [k_dim, n_dim]),
                ),
            ]
        else:
            taf, tbf = f"tensor<{m_dim}x{k_dim}xf32>", f"tensor<{k_dim}x{n_dim}xf32>"
            mlir = (
                f"module @gemm_f32 {{\n"
                f"  func.func @main(%a: {taf}, %b: {tbf}) -> {t_out} {{\n"
                f'    %c = "stablehlo.dot_general"(%a, %b)'
                f" {{dot_dimension_numbers = #stablehlo.dot<"
                f"lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>,"
                f" precision_config = [#stablehlo<precision HIGHEST>,"
                f" #stablehlo<precision HIGHEST>]}}"
                f" : ({taf}, {tbf}) -> {t_out}\n"
                f"    return %c : {t_out}\n"
                f"  }}\n"
                f"}}\n"
            )
            ba = client.buffer_from_bytes(
                0, libtpu.DataType.F32, a_f64.astype("<f4").tobytes(), [m_dim, k_dim]
            )
            bb = client.buffer_from_bytes(
                0, libtpu.DataType.F32, b_f64.astype("<f4").tobytes(), [k_dim, n_dim]
            )
            warm_pairs = [
                (ba, bb),
                (
                    client.buffer_from_bytes(
                        0,
                        libtpu.DataType.F32,
                        (a_f64 + 0.0078125).astype("<f4").tobytes(),
                        [m_dim, k_dim],
                    ),
                    client.buffer_from_bytes(
                        0,
                        libtpu.DataType.F32,
                        (b_f64 - 0.0078125).astype("<f4").tobytes(),
                        [k_dim, n_dim],
                    ),
                ),
                (
                    client.buffer_from_bytes(
                        0,
                        libtpu.DataType.F32,
                        (a_f64 - 0.0078125).astype("<f4").tobytes(),
                        [m_dim, k_dim],
                    ),
                    client.buffer_from_bytes(
                        0,
                        libtpu.DataType.F32,
                        (b_f64 + 0.0078125).astype("<f4").tobytes(),
                        [k_dim, n_dim],
                    ),
                ),
            ]

        try:
            t_c0 = time.perf_counter()
            with client.compile(mlir, fmt="mlir") as exe:
                with exe.execute(0, [ba, bb]) as out0:
                    cold_ms = (time.perf_counter() - t_c0) * 1000.0
                    raw_out = out0.to_bytes()
                out_arr = (
                    np.frombuffer(raw_out, dtype="<f4").astype(np.float64).reshape((m_dim, n_dim))
                )
                for warm_idx in range(min(12, max(1, iterations * 2))):
                    wa, wb = warm_pairs[warm_idx % len(warm_pairs)]
                    with exe.execute(0, [wa, wb]) as warm_i:
                        _ = warm_i
                timings: list[float] = []
                for step_idx in range(max(2, iterations)):
                    sa, sb = warm_pairs[step_idx % len(warm_pairs)]
                    t0 = time.perf_counter()
                    with exe.execute(0, [sa, sb]) as out_i:
                        _ = out_i
                    timings.append((time.perf_counter() - t0) * 1000.0)
        finally:
            for pair_a, pair_b in warm_pairs:
                pair_a.close()
                pair_b.close()
    return (cold_ms, float(min(timings)), float(statistics.median(timings)), out_arr)


def run_isa_scaling_worker(
    isa_name: str,
    iterations: int = 7,
    *,
    quick: bool = False,
) -> list[dict[str, object]]:
    """Executes all `IsaScalingSpec` GEMMs through `libtpu.TpuClient` at a pinned `SimdIsaLevel`.

    Args:
        isa_name: Expected active `SimdIsaLevel` name.
        iterations: Number of timed warm iterations (`>= 3`).
        quick: When `True`, runs compact smoke dimensions.

    Returns:
        List of raw timing dictionaries including checksum samples for parity verification.
    """
    specs = get_isa_scaling_specs(quick=quick)
    rows: list[dict[str, object]] = []
    warm_iters = max(3, iterations)

    for idx, spec in enumerate(specs):
        rng = np.random.default_rng(900 + idx)
        a_raw = rng.uniform(-0.5, 0.5, size=(spec.m, spec.k))
        b_raw = rng.uniform(-0.5, 0.5, size=(spec.k, spec.n))
        spec_iters = 2 if (isa_name == "scalar_portable" and spec.m >= 1024) else warm_iters
        _, min_ms, med_ms, out_arr = execute_tpu_gemm_via_pjrt(a_raw, b_raw, spec.dtype, spec_iters)
        flat = out_arr.reshape(-1)
        stride = max(1, flat.size // 64)
        sample_slice = [float(v) for v in flat[::stride][:64]]
        gflops = (float(spec.flops()) / max(med_ms * 1.0e-3, 1.0e-9)) / 1.0e9
        rows.append(
            {
                "workload": spec.name,
                "dtype": spec.dtype,
                "shape_desc": f"{spec.m}x{spec.k}x{spec.n}",
                "simd_isa": isa_name,
                "warm_min_ms": min_ms,
                "warm_median_ms": med_ms,
                "gflops_per_sec": gflops,
                "sample": sample_slice,
            }
        )
    return rows


def build_sample(
    *,
    fw_ver: str,
    mode: str,
    cold_ms: float,
    timings: list[float],
    flops: int,
    tokens: int,
    max_diff: float,
    backend: str,
    is_prefill: bool = False,
    is_decode: bool = False,
    note: str = "",
) -> BackendTimingSample:
    """Formats a normalized `BackendTimingSample` from raw timing measurements.

    Args:
        fw_ver: Framework version string.
        mode: Execution mode string (`"live"` or `"pjrt_bridge"`).
        cold_ms: First-call compile + execute latency in milliseconds.
        timings: Warm iteration durations in milliseconds.
        flops: Effective FLOP count for this invocation.
        tokens: Effective token count (`0` for non-LLM workloads).
        max_diff: Normalized max absolute error against `float64` reference.
        backend: `"native_cpu"` or `"emulated_tpu"`.
        is_prefill: Whether `warm_median_ms` represents prefill `TTFT`.
        is_decode: Whether `warm_median_ms` represents decode `ITL`.
        note: Optional diagnostic note.

    Returns:
        Populated `BackendTimingSample`.
    """
    if backend == "emulated_tpu":
        from libtpu.sdk import diagnostics

        isa_label = diagnostics.get_host_simd_capabilities()["simd_isa_name"]
    else:
        isa_label = "native_framework_cpu"
    med_ms = float(statistics.median(timings))
    min_ms = float(min(timings))
    sec = max(med_ms * 1.0e-3, 1.0e-9)
    gflops = (float(flops) / sec) / 1.0e9 if flops > 0 else 0.0
    tps = (float(tokens) / sec) if tokens > 0 else 0.0
    return {
        "status": "OK",
        "framework_version": fw_ver,
        "backend_mode": mode,
        "cold_compile_ms": cold_ms,
        "warm_min_ms": min_ms,
        "warm_median_ms": med_ms,
        "gflops_per_sec": gflops,
        "tokens_per_sec": tps,
        "ttft_ms": med_ms if is_prefill else 0.0,
        "itl_ms": med_ms if is_decode else 0.0,
        "max_abs_diff_vs_f64_ref": max_diff,
        "active_simd_isa": isa_label,
        "note": note,
    }


def execute_single_workload_in_process(
    workload_name: str,
    backend: str,
    iterations: int = 7,
    *,
    quick: bool = False,
    importer: Callable[[str], object] = importlib.import_module,
) -> BackendTimingSample:
    """Dispatches a single named workload inside the current isolated worker process.

    Args:
        workload_name: Exact `VirtualTpuWorkloadSpec.name` from the 25-workload catalog.
        backend: Either `"native_cpu"` or `"emulated_tpu"`.
        iterations: Number of timed warm runs post-warmup (`>= 2`).
        quick: When `True`, uses compact shapes for fast CI/unit-test verification.
        importer: Injectable module importer for isolated fallback testing.

    Returns:
        Populated `BackendTimingSample`.

    Raises:
        ValueError: If `workload_name` or `backend` is unknown.
    """
    from scripts import _virtual_tpu_framework_eval as fw_eval

    if backend not in ("native_cpu", "emulated_tpu"):
        raise ValueError(
            f"Unsupported backend={backend!r}; expected 'native_cpu' or 'emulated_tpu'"
        )
    catalog = {s.name: s for s in get_differential_workload_catalog()}
    if workload_name not in catalog:
        raise ValueError(f"Unknown workload {workload_name!r}")
    spec = catalog[workload_name]

    rusage_before = sample_rusage_and_counters()
    if spec.framework == "jax":
        sample = fw_eval.eval_jax_or_serving_workload(
            spec, backend, iterations, quick=quick, importer=importer
        )
    elif spec.framework == "pytorch":
        sample = fw_eval.eval_pytorch_workload(
            spec, backend, iterations, quick=quick, importer=importer
        )
    else:
        sample = fw_eval.eval_tensorflow_or_keras_workload(
            spec, backend, iterations, quick=quick, importer=importer
        )
    rusage_after = sample_rusage_and_counters()
    sample["telemetry"] = compute_telemetry_delta(
        rusage_before,
        rusage_after,
        is_official_libtpu=False,
        workload_name=workload_name,
        warm_median_ms=sample["warm_median_ms"],
        explicit_flops=spec.flops if spec.flops > 0 else None,
    )
    return sample
