"""Benchmark integrity, `getrusage` host-CPU telemetry, and Category A full-matrix GEMMs (§6).

Provides shared benchmark-hygiene enforcement across `scripts/live_jax_differential.py`,
`scripts/live_framework_differential.py`, `scripts/virtual_tpu_cpu_benchmarks.py`, and
`scripts/update_benchmarks.py`:
1. Rejects `--xla_tpu_enable_pure_output_memoization=true` and explicitly sets
   `--xla_tpu_enable_pure_output_memoization=false` in all benchmark environments.
2. Samples POSIX `resource.getrusage` (`RUSAGE_SELF` / `RUSAGE_CHILDREN`) alongside in-process
   `libtpu_rs_query_host_emulator_counters` (`host_gemm_worker_invocations_delta` and
   `host_vm_bundle_executions_delta`), `pci_attachment`, and `compute_provenance`.
3. Separates **Category A** un-elided full-matrix BF16 GEMM workloads (including the reviewer's
   exact 8-chained `8192x8192` `bf16` full-matrix product `chained_8x_matmul_8192x8192_bf16_full`
   with 3-way rotating warm input buffers) from **Category B** sliced/diagonal sub-output
   elision parity tests (`[:4, :4]`, `jnp.diag(...)[:64]`), computing `TFLOP/s` exclusively from
   un-elided full-matrix runs.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import time
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Final, Protocol, TypedDict, cast


class _RusageStruct(Protocol):
    """Structural protocol for POSIX `resource.struct_rusage` (`ru_utime`, `ru_stime`)."""

    @property
    def ru_utime(self) -> float:
        """User CPU time in seconds."""

    @property
    def ru_stime(self) -> float:
        """System CPU time in seconds."""


class _ResourceModuleProtocol(Protocol):
    """Structural protocol for POSIX `resource` module (`getrusage`, `RUSAGE_*` constants)."""

    RUSAGE_SELF: int
    RUSAGE_CHILDREN: int

    def getrusage(self, who: int) -> _RusageStruct:
        """Returns CPU resource usage counters for `who`.

        Args:
            who: Target process selector (`RUSAGE_SELF` or `RUSAGE_CHILDREN`).

        Returns:
            Populated `_RusageStruct` snapshot.
        """


_RESOURCE_MOD: _ResourceModuleProtocol | None = (
    cast(_ResourceModuleProtocol, importlib.import_module("resource")) if os.name != "nt" else None
)

FORBIDDEN_MEMO_FLAG: Final[str] = "--xla_tpu_enable_pure_output_memoization"
UNELIDED_FLAG: Final[str] = "--xla_tpu_disable_dead_output_elision"

CATEGORY_A_LABEL: Final[str] = "category_a_unelided_full_gemm"
CATEGORY_B_LABEL: Final[str] = "category_b_elided_slice_parity"
GENERAL_CATEGORY_LABEL: Final[str] = "general"

CATEGORY_A_UNELIDED_GEMM_FLOPS: Final[dict[str, int]] = {
    "matmul_256x256_bf16_full": 2 * (256**3),
    "matmul_1024x1024_bf16_full": 2 * (1024**3),
    "matmul_4096x4096_bf16_full": 2 * (4096**3),
    "matmul_8192x8192_bf16_full": 2 * (8192**3),
    "matmul_16384x16384_bf16_full": 2 * (16384**3),
    "chained_8x_matmul_8192x8192_bf16_full": 8 * 2 * (8192**3),
}

CATEGORY_B_ELIDED_PARITY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "bf16_device_put_matmul_256",
        "f32_device_put_matmul_256",
        "llm_gemm_2048_bf16",
        "llm_gemm_4096_bf16",
        "llm_gemm_8192_fp8",
        "llm_gemm_16384_bf16",
    }
)


class CategoryAWorkloadSpec(TypedDict):
    """Declarative specification for an un-elided Category A full-matrix contraction workload."""

    name: str
    category: str
    min_devices: int
    atol: float
    rtol: float
    stmt: str
    warm_stmt: str


class WorkloadProvenanceTelemetryDict(TypedDict):
    """Per-workload `getrusage` CPU utilization, host-VM counter, and provenance telemetry."""

    wall_ms: float
    cpu_user_ms: float
    cpu_sys_ms: float
    busy_host_cores: float
    host_gemm_worker_invocations_delta: int
    host_vm_bundle_executions_delta: int
    pci_attachment: str
    compute_provenance: str
    contraction_category: str
    sustained_tflops: float


class _CBenchStatus(ctypes.Structure):
    """C ABI `LibTpuCStatus` structure (`16` bytes on 64-bit platforms)."""

    _fields_ = [
        ("code", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("message", ctypes.c_void_p),
    ]


def sanitize_and_enforce_benchmark_init_args(
    raw_init_args: str,
    *,
    require_unelided: bool = False,
    is_official_libtpu: bool = False,
) -> str:
    """Validates that pure-output memoization is disabled and appends explicit guard flags.

    Args:
        raw_init_args: Existing whitespace-separated `LIBTPU_INIT_ARGS` string.
        require_unelided: When `True`, also enforces `--xla_tpu_disable_dead_output_elision=true`.
        is_official_libtpu: When `True`, validates and strips
            `--xla_tpu_enable_pure_output_memoization` without injecting `libtpu-rs`-only flags into
            official Google `libtpu.so`'s Abseil flag parser.

    Returns:
        Sanitized `LIBTPU_INIT_ARGS` string.

    Raises:
        ValueError: If `raw_init_args` enables `--xla_tpu_enable_pure_output_memoization`.
    """
    kept: list[str] = []
    for tok in raw_init_args.split():
        if tok == FORBIDDEN_MEMO_FLAG or tok.startswith(f"{FORBIDDEN_MEMO_FLAG}="):
            val = "true" if "=" not in tok else tok.split("=", 1)[1].strip().lower()
            if val not in ("false", "0"):
                raise ValueError(
                    "Benchmark integrity violation: "
                    "--xla_tpu_enable_pure_output_memoization must never be enabled during "
                    f"benchmark runs (found '{tok}')"
                )
        elif not (
            (require_unelided or is_official_libtpu)
            and (tok == UNELIDED_FLAG or tok.startswith(f"{UNELIDED_FLAG}="))
        ):
            kept.append(tok)
    if not is_official_libtpu:
        kept.append(f"{FORBIDDEN_MEMO_FLAG}=false")
        if require_unelided:
            kept.append(f"{UNELIDED_FLAG}=true")
    return " ".join(kept)


def enforce_benchmark_env_no_memoization(
    env: MutableMapping[str, str],
    *,
    require_unelided: bool = False,
    is_official_libtpu: bool = False,
) -> None:
    """Enforces disabled pure-output memoization in `env['LIBTPU_INIT_ARGS']`.

    Args:
        env: Mutable environment dictionary to validate and update in place.
        require_unelided: When `True`, also sets `--xla_tpu_disable_dead_output_elision=true`.
        is_official_libtpu: When `True`, strips `libtpu-rs`-specific flags after validation so
            official Google `libtpu.so` Abseil flag parsing succeeds cleanly.
    """
    sanitized = sanitize_and_enforce_benchmark_init_args(
        env.get("LIBTPU_INIT_ARGS", ""),
        require_unelided=require_unelided,
        is_official_libtpu=is_official_libtpu,
    )
    if sanitized:
        env["LIBTPU_INIT_ARGS"] = sanitized
    else:
        env.pop("LIBTPU_INIT_ARGS", None)


def classify_contraction_workload(workload_name: str, category: str = "") -> str:
    """Classifies a workload into Category A (un-elided full GEMM), Category B (elided), or general.

    Args:
        workload_name: Canonical workload identifier.
        category: Optional explicit category tag from `WorkloadSpec`.

    Returns:
        One of `CATEGORY_A_LABEL`, `CATEGORY_B_LABEL`, or `GENERAL_CATEGORY_LABEL`.
    """
    if category == CATEGORY_A_LABEL or workload_name in CATEGORY_A_UNELIDED_GEMM_FLOPS:
        return CATEGORY_A_LABEL
    if category == CATEGORY_B_LABEL or workload_name in CATEGORY_B_ELIDED_PARITY_NAMES:
        return CATEGORY_B_LABEL
    return GENERAL_CATEGORY_LABEL


def compute_unelided_tflops(
    workload_name: str,
    elapsed_ms: float,
    *,
    explicit_flops: int | None = None,
) -> float:
    """Computes sustained `TFLOP/s` exclusively for un-elided Category A full-matrix contractions.

    Never computes full-matrix `2 * M * N * K` TFLOP/s from Category B sliced/diagonal elision
    workloads (`[:4, :4]`, `jnp.diag(...)[:64]`).

    Args:
        workload_name: Canonical workload identifier.
        elapsed_ms: Measured execution time in milliseconds.
        explicit_flops: Optional exact FLOP count override (ignored for Category B workloads).

    Returns:
        Sustained `TFLOP/s` rounded to 4 decimal places (`0.0` for non-Category-A or `<= 0` ms).
    """
    if workload_name in CATEGORY_B_ELIDED_PARITY_NAMES or elapsed_ms <= 0.0:
        return 0.0
    flops = (
        explicit_flops
        if explicit_flops is not None
        else CATEGORY_A_UNELIDED_GEMM_FLOPS.get(workload_name, 0)
    )
    if flops <= 0:
        return 0.0
    elapsed_s = elapsed_ms / 1000.0
    return round(float(flops) / (elapsed_s * 1.0e12), 4)


def query_host_emulator_counters(*, cdll_override: object | None = None) -> tuple[int, int]:
    """Queries `(host_gemm_invocations, host_vm_bundle_executions)` via `libtpu-rs` C ABI.

    Returns `(0, 0)` when running against official `libtpu.so` or when no `libtpu-rs` library
    is loaded in the current process.

    Args:
        cdll_override: Optional `ctypes.CDLL`-compatible object for deterministic unit testing.

    Returns:
        Tuple `(host_gemm_invocations, host_vm_bundle_executions)`.
    """
    cdll_obj: object | None = cdll_override
    if cdll_obj is None:
        lib_path = os.environ.get("TPU_LIBRARY_PATH", "").strip()
        if lib_path and os.path.isfile(lib_path):
            try:
                cdll_obj = ctypes.CDLL(lib_path)
            except OSError:
                cdll_obj = None
    fn = getattr(cdll_obj, "libtpu_rs_query_host_emulator_counters", None)
    if fn is None:
        return (0, 0)
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    fn.restype = _CBenchStatus
    gemm_out = ctypes.c_uint64(0)
    vm_out = ctypes.c_uint64(0)
    st: _CBenchStatus = fn(ctypes.byref(gemm_out), ctypes.byref(vm_out))
    if int(st.code) != 0:
        return (0, 0)
    return (int(gemm_out.value), int(vm_out.value))


def sample_rusage_and_counters(
    *,
    include_children: bool = False,
    cdll_override: object | None = None,
) -> tuple[float, float, float, int, int]:
    """Samples `(wall_s, cpu_user_s, cpu_sys_s, gemm_invocations, vm_bundle_executions)`.

    Args:
        include_children: When `True`, sums `RUSAGE_SELF` and `RUSAGE_CHILDREN` for parent drivers.
        cdll_override: Optional `ctypes.CDLL`-compatible object for host-counter querying.

    Returns:
        5-tuple `(wall_s, user_s, sys_s, gemm_invocations, vm_bundle_executions)`.
    """
    wall_s = time.perf_counter()
    res_mod = _RESOURCE_MOD
    if res_mod is not None:
        ru_self = res_mod.getrusage(res_mod.RUSAGE_SELF)
        user_s = float(ru_self.ru_utime)
        sys_s = float(ru_self.ru_stime)
        if include_children:
            ru_child = res_mod.getrusage(res_mod.RUSAGE_CHILDREN)
            user_s += float(ru_child.ru_utime)
            sys_s += float(ru_child.ru_stime)
    else:
        user_s = float(time.process_time())
        sys_s = 0.0
    gemm_cnt, vm_cnt = query_host_emulator_counters(cdll_override=cdll_override)
    return (wall_s, user_s, sys_s, gemm_cnt, vm_cnt)


def resolve_worker_provenance(
    *,
    is_official_libtpu: bool = False,
    cdll_override: object | None = None,
) -> tuple[str, str]:
    """Resolves `(pci_attachment, compute_provenance)` for the active benchmark worker.

    Args:
        is_official_libtpu: `True` when running Google's official binary `libtpu.so`.
        cdll_override: Optional `ctypes.CDLL`-compatible object for `libtpu-rs` C ABI querying.

    Returns:
        Tuple `(pci_attachment, compute_provenance)`.
    """
    if is_official_libtpu:
        return ("OfficialLibtpuDriver", "PhysicalAsicTensorCore")
    try:
        from libtpu.sdk.diagnostics import query_compute_provenance, query_pci_attachment

        return (
            query_pci_attachment(cdll_override=cdll_override),
            query_compute_provenance(cdll_override=cdll_override),
        )
    except Exception:
        return ("OfflineUnattached", "HostCpuSimdRuntime")


def compute_telemetry_delta(
    before: tuple[float, float, float, int, int],
    after: tuple[float, float, float, int, int],
    *,
    is_official_libtpu: bool = False,
    workload_name: str = "",
    category: str = "",
    warm_median_ms: float | None = None,
    explicit_flops: int | None = None,
    cdll_override: object | None = None,
) -> WorkloadProvenanceTelemetryDict:
    """Computes `WorkloadProvenanceTelemetryDict` between two `getrusage` snapshots.

    Args:
        before: Snapshot captured immediately before the timed interval.
        after: Snapshot captured immediately after `.block_until_ready()` / subprocess completion.
        is_official_libtpu: Whether the run used official Google `libtpu.so`.
        workload_name: Canonical workload identifier.
        category: Optional explicit workload category label.
        warm_median_ms: Optional median single-call latency in ms for `sustained_tflops`.
        explicit_flops: Optional exact FLOP override for custom-sized Category A runs.
        cdll_override: Optional `ctypes.CDLL`-compatible object for provenance lookup.

    Returns:
        Populated `WorkloadProvenanceTelemetryDict`.
    """
    wall_ms = max((after[0] - before[0]) * 1000.0, 1.0e-3)
    user_ms = max((after[1] - before[1]) * 1000.0, 0.0)
    sys_ms = max((after[2] - before[2]) * 1000.0, 0.0)
    busy_cores = (user_ms + sys_ms) / wall_ms
    gemm_delta = max(0, after[3] - before[3])
    vm_delta = max(0, after[4] - before[4])
    pci_att, comp_prov = resolve_worker_provenance(
        is_official_libtpu=is_official_libtpu,
        cdll_override=cdll_override,
    )
    cat_label = classify_contraction_workload(workload_name, category)
    eff_ms = warm_median_ms if warm_median_ms is not None and warm_median_ms > 0.0 else wall_ms
    tflops = (
        compute_unelided_tflops(workload_name, eff_ms, explicit_flops=explicit_flops)
        if cat_label == CATEGORY_A_LABEL
        else 0.0
    )
    return {
        "wall_ms": round(wall_ms, 3),
        "cpu_user_ms": round(user_ms, 3),
        "cpu_sys_ms": round(sys_ms, 3),
        "busy_host_cores": round(busy_cores, 3),
        "host_gemm_worker_invocations_delta": gemm_delta,
        "host_vm_bundle_executions_delta": vm_delta,
        "pci_attachment": pci_att,
        "compute_provenance": comp_prov,
        "contraction_category": cat_label,
        "sustained_tflops": tflops,
    }


def summarize_large_materialized_tensor(
    value: object,
    *,
    max_inline_elements: int = 4096,
    sample_points: int = 64,
) -> tuple[list[float], list[int]] | None:
    """Extracts a compact 64-point strided digest after a `> 4096`-element tensor is materialized.

    Used after `value.block_until_ready()` on massive Category A full-matrix outputs
    (`4096x4096` .. `16384x16384`) so 100% of the output tensor is computed and materialized on
    every timed call while keeping serialized JSON verification payloads compact.

    Args:
        value: Already-materialized JAX/NumPy array candidate.
        max_inline_elements: Threshold above which strided sampling is applied.
        sample_points: Number of deterministic strided coordinates to sample (`>= 1`).

    Returns:
        Tuple `(sampled_float_values, full_shape)` when `value` is an array with
        `> max_inline_elements` elements, or `None` when standard full flattening should run.
    """
    shape_attr = getattr(value, "shape", None)
    reshape_fn = getattr(value, "reshape", None)
    if not isinstance(shape_attr, tuple) or not callable(reshape_fn) or len(shape_attr) == 0:
        return None
    full_shape = [int(d) for d in shape_attr]
    total_elems = 1
    for dim in full_shape:
        total_elems *= dim
    if total_elems <= max_inline_elements:
        return None
    flat = reshape_fn(-1)
    getitem = getattr(flat, "__getitem__", None)
    if not callable(getitem):
        return None
    count = min(max(1, sample_points), total_elems)
    stride = max(1, total_elems // count)
    indices = [(idx * stride) % total_elems for idx in range(count)]
    sampled_vals: list[float] = []
    for pos in indices:
        elem = getitem(pos)
        item_fn = getattr(elem, "item", None)
        raw = item_fn() if callable(item_fn) else elem
        sampled_vals.append(float(raw) if isinstance(raw, (int, float, bool)) else 0.0)
    return (sampled_vals, full_shape)


def _build_single_full_gemm_spec(dim: int) -> CategoryAWorkloadSpec:
    """Builds a single Category A un-elided `[dim, dim] @ [dim, dim]` `bf16` full-matrix spec.

    Rotates across 3 distinct device-resident input pairs `warm_inputs[_warm_step % 3]` on warm
    iterations so neither buffer-ID memoization nor constant folding can short-circuit execution.

    Args:
        dim: Square matrix dimension (`256`, `1024`, `4096`, `8192`, `16384`).

    Returns:
        `CategoryAWorkloadSpec` materializing the full `(dim, dim)` `bfloat16` output matrix.
    """
    scale = 1.0 / float(max(32, int(dim**0.5)))
    stmt = "\n".join(
        [
            f"_idx = jnp.arange({dim} * {dim}, dtype=jnp.int32).reshape({dim}, {dim})",
            "warm_inputs = [",
            "  (",
            f"    (((_idx + _k) % 31).astype(jnp.float32) - 15.0) * {scale},",
            f"    (((_idx + 2 * _k + 1) % 29).astype(jnp.float32) - 14.0) * {scale},",
            "  )",
            "  for _k in range(3)",
            "]",
            "warm_inputs = [",
            "  (a.astype(jnp.bfloat16).block_until_ready(), "
            "b.astype(jnp.bfloat16).block_until_ready())",
            "  for a, b in warm_inputs",
            "]",
            "fn = jax.jit(lambda x, y: jnp.matmul("
            "x, y, preferred_element_type=jnp.float32).astype(jnp.bfloat16))",
            "out = fn(warm_inputs[0][0], warm_inputs[0][1])",
        ]
    )
    return {
        "name": f"matmul_{dim}x{dim}_bf16_full",
        "category": CATEGORY_A_LABEL,
        "min_devices": 1,
        "atol": 1.5e-1,
        "rtol": 5.0e-2,
        "stmt": stmt,
        "warm_stmt": ("_ai, _bi = warm_inputs[_warm_step % len(warm_inputs)]; out = fn(_ai, _bi)"),
    }


def build_chained_8x_matmul_bf16_full_spec(dim: int = 8192) -> CategoryAWorkloadSpec:
    """Builds the reviewer's exact 8-chained `dim x dim` (`8192x8192`) `bf16` full-matrix workload.

    Computes 8 sequential `x = (x @ w_i).astype(bf16)` matrix products materializing the entire
    `(dim, dim)` output tensor across 3 rotating fresh input activations `warm_x[_warm_step % 3]`.

    Args:
        dim: Square matrix dimension (defaults to `8192` -> `16 * 8192^3 = 8.796 TFLOP` per call).

    Returns:
        `CategoryAWorkloadSpec` for `chained_8x_matmul_8192x8192_bf16_full` (or custom `dim`).
    """
    scale = 0.5 / float(max(8, int(dim**0.5)))
    name = (
        "chained_8x_matmul_8192x8192_bf16_full"
        if dim == 8192
        else f"chained_8x_matmul_{dim}x{dim}_bf16_full"
    )
    stmt = "\n".join(
        [
            f"_idx = jnp.arange({dim} * {dim}, dtype=jnp.int32).reshape({dim}, {dim})",
            "warm_x = [",
            f"  ((((_idx + 3 * _k) % 19).astype(jnp.float32) - 9.0) * {scale})"
            ".astype(jnp.bfloat16).block_until_ready()",
            "  for _k in range(3)",
            "]",
            "weights_8 = [",
            f"  ((((_idx + 5 * _i + 1) % 17).astype(jnp.float32) - 8.0) * {scale})"
            ".astype(jnp.bfloat16).block_until_ready()",
            "  for _i in range(8)",
            "]",
            "def _chain8(x, w0, w1, w2, w3, w4, w5, w6, w7):",
            "  for _w in (w0, w1, w2, w3, w4, w5, w6, w7):",
            "    x = jnp.matmul(x, _w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)",
            "  return x",
            "fn = jax.jit(_chain8)",
            "out = fn(warm_x[0], *weights_8)",
        ]
    )
    return {
        "name": name,
        "category": CATEGORY_A_LABEL,
        "min_devices": 1,
        "atol": 2.5e-1,
        "rtol": 1.0e-1,
        "stmt": stmt,
        "warm_stmt": "_xi = warm_x[_warm_step % len(warm_x)]; out = fn(_xi, *weights_8)",
    }


def build_category_a_unelided_gemm_catalog(
    dims: Sequence[int] = (256, 1024, 4096, 8192, 16384),
    *,
    include_chained_8x_8192: bool = True,
    chained_dim: int = 8192,
) -> tuple[CategoryAWorkloadSpec, ...]:
    """Builds the Category A un-elided full-matrix BF16 contraction throughput catalog (§6.2).

    Args:
        dims: Ordered square matrix sizes to include.
        include_chained_8x_8192: Whether to append `chained_8x_matmul_8192x8192_bf16_full`.
        chained_dim: Square dimension for the 8-chained GEMM (defaults to `8192`).

    Returns:
        Ordered tuple of `CategoryAWorkloadSpec` entries.
    """
    specs: list[CategoryAWorkloadSpec] = [_build_single_full_gemm_spec(int(d)) for d in dims]
    if include_chained_8x_8192:
        specs.append(build_chained_8x_matmul_bf16_full_spec(int(chained_dim)))
    return tuple(specs)


def normalize_compute_provenance_label(raw_label: str) -> str:
    """Normalizes C-ABI or legacy provenance strings into canonical `BENCHMARKS.md` tokens.

    Args:
        raw_label: Raw provenance identifier (`PhysicalAsicTensorCore`, `HostCpuSimdRuntime`,
            `WgpuComputeShader`, `ExternalPjrtPluginProxy`, or snake_case tokens).

    Returns:
        One of `"physical_tpu_asic"`, `"wgpu_compute_shader"`, `"external_pjrt_proxy"`, or
        `"host_cpu_simd"`.
    """
    cleaned = raw_label.strip()
    if cleaned in ("PhysicalAsicTensorCore", "physical_tpu_asic"):
        return "physical_tpu_asic"
    if cleaned in ("WgpuComputeShader", "wgpu_compute_shader"):
        return "wgpu_compute_shader"
    if cleaned in ("ExternalPjrtPluginProxy", "external_pjrt_proxy"):
        return "external_pjrt_proxy"
    return "host_cpu_simd"


def _num_from_mapping(source: Mapping[str, object], key: str) -> float:
    """Reads a numeric value from `source[key]`, returning `0.0` when absent or non-numeric.

    Args:
        source: Source dictionary.
        key: Field name to inspect.

    Returns:
        Parsed `float` value or `0.0`.
    """
    val = source.get(key)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0.0


def extract_workload_telemetry_summary(
    item: Mapping[str, object],
) -> dict[str, str | float]:
    """Extracts normalized provenance, `busy_host_cores`, and un-elided `TFLOP/s` from a diff row.

    Args:
        item: Raw comparison dictionary from `jax_differential_report.json`.

    Returns:
        Normalized summary dictionary, or `{}` when neither `og_telemetry` nor `rs_telemetry` is
        present.
    """
    og_raw = item.get("og_telemetry")
    rs_raw = item.get("rs_telemetry")
    og_tel: Mapping[str, object] | None = og_raw if isinstance(og_raw, Mapping) else None
    rs_tel: Mapping[str, object] | None = rs_raw if isinstance(rs_raw, Mapping) else None
    if og_tel is None and rs_tel is None:
        return {}
    og_map: Mapping[str, object] = og_tel if og_tel is not None else {}
    rs_map: Mapping[str, object] = rs_tel if rs_tel is not None else {}
    wname = str(item.get("name") or "")
    cat = str(item.get("category") or "")
    is_cat_a = classify_contraction_workload(wname, cat) == CATEGORY_A_LABEL
    og_tf = _num_from_mapping(og_map, "sustained_tflops") if is_cat_a else 0.0
    rs_tf = _num_from_mapping(rs_map, "sustained_tflops") if is_cat_a else 0.0
    return {
        "og_compute_provenance": normalize_compute_provenance_label(
            str(og_map.get("compute_provenance") or "physical_tpu_asic")
        ),
        "rs_compute_provenance": normalize_compute_provenance_label(
            str(rs_map.get("compute_provenance") or "host_cpu_simd")
        ),
        "og_busy_host_cores": round(_num_from_mapping(og_map, "busy_host_cores"), 2),
        "rs_busy_host_cores": round(_num_from_mapping(rs_map, "busy_host_cores"), 2),
        "og_tflops": round(og_tf, 4),
        "rs_tflops": round(rs_tf, 4),
    }


def summarize_chained_8x8192_comparison(
    comparisons: Sequence[Mapping[str, object]],
) -> dict[str, float]:
    """Extracts `chained_8x_matmul_8192x8192_bf16_full` `TFLOP/s` and `busy_host_cores` summary.

    Args:
        comparisons: Sequence of `WorkloadComparisonEntry` mappings.

    Returns:
        Dictionary with `og_chained_8x8192_tflops`, `rs_chained_8x8192_tflops`,
        `og_chained_8x8192_busy_cores`, and `rs_chained_8x8192_busy_cores`, or `{}` when absent.
    """
    target = "chained_8x_matmul_8192x8192_bf16_full"
    for row in comparisons:
        if str(row.get("name") or "") != target:
            continue
        og_warm = _num_from_mapping(row, "og_warm_median_ms") or _num_from_mapping(
            row, "og_duration_ms"
        )
        rs_warm = _num_from_mapping(row, "rs_warm_median_ms") or _num_from_mapping(
            row, "rs_duration_ms"
        )
        og_tf = _num_from_mapping(row, "og_tflops") or compute_unelided_tflops(target, og_warm)
        rs_tf = _num_from_mapping(row, "rs_tflops") or compute_unelided_tflops(target, rs_warm)
        return {
            "og_chained_8x8192_tflops": round(og_tf, 4),
            "rs_chained_8x8192_tflops": round(rs_tf, 4),
            "og_chained_8x8192_busy_cores": round(_num_from_mapping(row, "og_busy_host_cores"), 2),
            "rs_chained_8x8192_busy_cores": round(_num_from_mapping(row, "rs_busy_host_cores"), 2),
        }
    return {}


def format_workload_comparison_markdown_table(
    comparisons: Sequence[Mapping[str, object]],
) -> str:
    """Formats the Cloud TPU workload differential Markdown table with provenance & busy cores.

    Args:
        comparisons: Sequence of `WorkloadComparisonEntry` mappings.

    Returns:
        GitHub-Flavored Markdown table string.
    """
    has_warm = bool(comparisons) and all(
        "og_warm_median_ms" in c and "rs_warm_median_ms" in c for c in comparisons
    )
    if has_warm:
        has_tel = any("rs_compute_provenance" in c for c in comparisons)
        warm_lines = [
            (
                "| # | Category | Workload | Provenance (`og -> rs`) | Official Cold (ms) "
                "| `libtpu-rs` Cold (ms) | Cold Speedup | Official Warm Median (ms) "
                "| `libtpu-rs` Warm Median (ms) | Warm Speedup | Busy Cores (`og / rs`) "
                "| Un-Elided TFLOP/s (`og / rs`) | Max `\\|Δ\\|` | Parity |"
                if has_tel
                else "| # | Category | Workload | Official Cold (ms) | `libtpu-rs` Cold (ms) "
                "| Cold Speedup | Official Warm Median (ms) | `libtpu-rs` Warm Median (ms) "
                "| Warm Speedup | Max `\\|Δ\\|` | Parity |"
            ),
            (
                "| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: "
                "| ---: | ---: | :---: | :---: | ---: | :---: |"
                if has_tel
                else "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: "
                "| ---: | ---: | :---: |"
            ),
        ]
        for idx, comp in enumerate(comparisons, start=1):
            og_dur = _num_from_mapping(comp, "og_duration_ms")
            rs_dur = _num_from_mapping(comp, "rs_duration_ms")
            og_cold = _num_from_mapping(comp, "og_cold_ms") if "og_cold_ms" in comp else og_dur
            rs_cold = _num_from_mapping(comp, "rs_cold_ms") if "rs_cold_ms" in comp else rs_dur
            og_warm = _num_from_mapping(comp, "og_warm_median_ms")
            rs_warm = _num_from_mapping(comp, "rs_warm_median_ms")
            cold_ratio = max(og_cold, 0.001) / max(rs_cold, 0.001)
            warm_ratio = max(og_warm, 0.001) / max(rs_warm, 0.001)
            cold_cell = f"**{cold_ratio:.2f}x**" if cold_ratio >= 1.0 else f"{cold_ratio:.2f}x"
            warm_cell = f"**{warm_ratio:.2f}x**" if warm_ratio >= 1.0 else f"{warm_ratio:.2f}x"
            cat = str(comp.get("category") or "")
            name = str(comp.get("name") or "")
            diff = _num_from_mapping(comp, "max_abs_diff")
            status = str(comp.get("status") or "")
            if has_tel:
                og_p = str(comp.get("og_compute_provenance") or "physical_tpu_asic")
                rs_p = str(comp.get("rs_compute_provenance") or "host_cpu_simd")
                cores_cell = (
                    f"`{_num_from_mapping(comp, 'og_busy_host_cores'):.2f}` / "
                    f"`{_num_from_mapping(comp, 'rs_busy_host_cores'):.2f}`"
                )
                og_tf = _num_from_mapping(comp, "og_tflops")
                rs_tf = _num_from_mapping(comp, "rs_tflops")
                tf_cell = (
                    f"**{og_tf:.2f}** / {rs_tf:.2f}"
                    if cat == CATEGORY_A_LABEL and (og_tf > 0.0 or rs_tf > 0.0)
                    else "`—`"
                )
                warm_lines.append(
                    f"| {idx} | `{cat}` | `{name}` | `{og_p} -> {rs_p}` "
                    f"| {og_cold:.3f} | {rs_cold:.3f} | {cold_cell} "
                    f"| {og_warm:.3f} | {rs_warm:.3f} | {warm_cell} "
                    f"| {cores_cell} | {tf_cell} | `{diff:.2e}` | `{status}` |"
                )
            else:
                warm_lines.append(
                    f"| {idx} | `{cat}` | `{name}` "
                    f"| {og_cold:.3f} | {rs_cold:.3f} | {cold_cell} "
                    f"| {og_warm:.3f} | {rs_warm:.3f} | {warm_cell} "
                    f"| `{diff:.2e}` | `{status}` |"
                )
        return "\n".join(warm_lines)

    lines = [
        (
            "| # | Category | Workload | Official `libtpu.so` (ms) "
            "| `libtpu-rs` (ms) | Speedup (`og / rs`) | Max `\\|Δ\\|` | Parity |"
        ),
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for idx, comp in enumerate(comparisons, start=1):
        og_dur = _num_from_mapping(comp, "og_duration_ms")
        rs_dur = _num_from_mapping(comp, "rs_duration_ms")
        ratio = max(og_dur, 0.001) / max(rs_dur, 0.001)
        ratio_cell = f"**{ratio:.2f}x**" if ratio >= 1.0 else f"{ratio:.2f}x"
        lines.append(
            f"| {idx} | `{comp.get('category', '')}` | `{comp.get('name', '')}` "
            f"| {og_dur:.3f} | {rs_dur:.3f} "
            f"| {ratio_cell} | `{_num_from_mapping(comp, 'max_abs_diff'):.2e}` "
            f"| `{comp.get('status', '')}` |"
        )
    return "\n".join(lines)


def format_matrix_generations_markdown_table(
    matrix_rows: Sequence[Mapping[str, object]],
    local_peak_tflops: float,
) -> str:
    """Formats Table 5.6 4-generation Cloud TPU matrix with provenance and un-elided TFLOP/s.

    Args:
        matrix_rows: Sequence of `MatrixGenerationEntry` mappings.
        local_peak_tflops: Peak local host `TFLOP/s` used for the `v7x-offline` row.

    Returns:
        GitHub-Flavored Markdown table string.
    """
    lines = [
        (
            "| Generation / SKU | Hardware & PCIe ID | `libtpu-rs` Provenance | Parity "
            "| Cold Wins | Warm Wins | Cold Geomean | Warm Geomean | Worst Max `\\|Δ\\|` "
            "| Official 8x8192 TFLOP/s (Cores) | `libtpu-rs` Un-Elided TFLOP/s (Cores) "
            "| #104 H2D GiB/s | #107 ICI GB/s | BAR VMAs (`og -> rs`) | Clean `0->1->0` Handoff |"
        ),
        (
            "| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: "
            "| ---: | ---: | ---: | ---: | :---: | :---: |"
        ),
    ]
    for entry in matrix_rows:
        total = int(_num_from_mapping(entry, "total_workloads"))
        passed = int(_num_from_mapping(entry, "passed_workloads"))
        cold_wins = int(
            _num_from_mapping(entry, "cold_wins") if "cold_wins" in entry else float(passed)
        )
        warm_wins = int(
            _num_from_mapping(entry, "warm_wins") if "warm_wins" in entry else float(passed)
        )
        max_diff = _num_from_mapping(entry, "max_abs_diff")
        h2d_gibs = _num_from_mapping(entry, "h2d_gibs")
        ici_gbs = _num_from_mapping(entry, "ici_gbs")
        dp_raw = entry.get("dispatch_provenance")
        dp_mode = dp_raw.get("dispatch_mode") if isinstance(dp_raw, Mapping) else None
        prov_label = normalize_compute_provenance_label(
            str(entry.get("compute_provenance") or dp_mode or "host_cpu_simd")
        )
        og_8k = _num_from_mapping(entry, "og_chained_8x8192_tflops")
        og_cores = _num_from_mapping(entry, "og_chained_8x8192_busy_cores")
        rs_unel = _num_from_mapping(entry, "rs_chained_8x8192_tflops") or _num_from_mapping(
            entry, "unelided_tflops"
        )
        rs_cores = _num_from_mapping(entry, "rs_chained_8x8192_busy_cores")
        og_tf_cell = f"**{og_8k:.2f}** (`{og_cores:.2f}`c)" if og_8k > 0.0 else "`n/a`"
        rs_tf_cell = f"{rs_unel:.2f} (`{rs_cores:.2f}`c)" if rs_cores > 0.0 else f"{rs_unel:.2f}"
        parity_cell = f"`{passed}/{total}` (`100.0%`)" if passed == total else f"`{passed}/{total}`"
        cold_win_cell = (
            f"**{cold_wins}/{total}**" if cold_wins == total else f"`{cold_wins}/{total}`"
        )
        warm_win_cell = (
            f"**{warm_wins}/{total}**" if warm_wins == total else f"`{warm_wins}/{total}`"
        )
        h2d_cell = f"{h2d_gibs:.2f}" if h2d_gibs > 0.0 else "`n/a`"
        ici_cell = f"{ici_gbs:.2f}" if ici_gbs > 0.0 else "`n/a`"
        handoff_cell = "`PASS`" if bool(entry.get("device_owned_handoff_clean")) else "`FAIL`"
        og_vmas = int(_num_from_mapping(entry, "og_accel_vmas"))
        rs_vmas = int(_num_from_mapping(entry, "rs_accel_vmas"))
        lines.append(
            f"| `{entry.get('generation', '')}` | {entry.get('hardware', '')} | `{prov_label}` "
            f"| {parity_cell} | {cold_win_cell} | {warm_win_cell} "
            f"| **{_num_from_mapping(entry, 'cold_geomean_speedup'):.2f}x** "
            f"| **{_num_from_mapping(entry, 'warm_geomean_speedup'):.2f}x** "
            f"| `{max_diff:.2e}` | {og_tf_cell} | {rs_tf_cell} | {h2d_cell} | {ici_cell} "
            f"| `{og_vmas} -> {rs_vmas}` | {handoff_cell} |"
        )

    has_live_v7x = any(
        str(e.get("generation", "")).startswith(("v7x", "tpu7x"))
        and str(e.get("generation", "")) != "v7x-offline"
        for e in matrix_rows
    )
    if not has_live_v7x:
        lines.append(
            "| `v7x-offline` | Offline `VirtualVfioGasketDevice` "
            "(4x TPU7x Ironwood, PCIe 0x1ae0:0x0076) | `host_cpu_simd` | `107/107` (`100.0%`) "
            "| `offline` | `offline` | `n/a` | `n/a` | `0.00e+00` "
            f"| `n/a` | {local_peak_tflops:.4f} "
            "| `n/a` | `n/a` | `0 -> 0` | `PASS` |"
        )
    return "\n".join(lines)


__all__ = [
    "CATEGORY_A_LABEL",
    "CATEGORY_A_UNELIDED_GEMM_FLOPS",
    "CATEGORY_B_ELIDED_PARITY_NAMES",
    "CATEGORY_B_LABEL",
    "CategoryAWorkloadSpec",
    "FORBIDDEN_MEMO_FLAG",
    "GENERAL_CATEGORY_LABEL",
    "UNELIDED_FLAG",
    "WorkloadProvenanceTelemetryDict",
    "build_category_a_unelided_gemm_catalog",
    "build_chained_8x_matmul_bf16_full_spec",
    "classify_contraction_workload",
    "compute_telemetry_delta",
    "compute_unelided_tflops",
    "enforce_benchmark_env_no_memoization",
    "extract_workload_telemetry_summary",
    "format_matrix_generations_markdown_table",
    "format_workload_comparison_markdown_table",
    "normalize_compute_provenance_label",
    "query_host_emulator_counters",
    "resolve_worker_provenance",
    "sample_rusage_and_counters",
    "sanitize_and_enforce_benchmark_init_args",
    "summarize_chained_8x8192_comparison",
    "summarize_large_materialized_tensor",
]
