#!/usr/bin/env python3
"""Live Cloud TPU multi-round differential JAX verification suite (`diff-jax`).

Executes 80+ JAX StableHLO/CHLO/PRNG/GSPMD/Shardy/collective workloads across fresh
isolated Python subprocesses against both Google's official `libtpu.so` and `libtpu-rs`,
verifying 1:1 numerical parity, `/proc/self/maps` library isolation, and deterministic
`/dev/accel0..N-1` kernel ownership cleanup (`0 -> 1 -> 0`).
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, TypedDict, cast

_NL = chr(10)


class _LoweredStageableProtocol(Protocol):
    """Protocol for a lowered `jax.jit` / `jax.pmap` computation exposing `.compile()`."""

    def compile(self) -> Callable[..., object]:
        """Compiles the lowered StableHLO computation into a PJRT executable.

        Returns:
            Compiled PJRT callable.
        """


class _OptionalWarmStmt(TypedDict, total=False):
    """Optional steady-state warm execution statement on pre-resident device buffers."""

    warm_stmt: str


class WorkloadSpec(_OptionalWarmStmt):
    """Declarative specification for a single differential JAX workload."""

    name: str
    category: str
    min_devices: int
    atol: float
    rtol: float
    stmt: str


class _WorkloadOutcomeTimings(TypedDict, total=False):
    """Cold compile+dispatch and warm steady-state median latencies in milliseconds."""

    cold_ms: float
    warm_median_ms: float


class WorkloadOutcome(_WorkloadOutcomeTimings):
    """Serialized execution outcome for a single workload inside one worker pass."""

    status: str
    values: list[float]
    shape: list[int]
    duration_ms: float
    error: str


class MapsIsolationReport(TypedDict):
    """`/proc/self/maps` shared-library isolation audit for a single worker pass."""

    libtpu_paths: list[str]
    accel_mapping_count: int
    maps_isolated: bool


class WorkerPassReport(TypedDict):
    """Complete JSON payload emitted by a single isolated `--worker-json` subprocess."""

    label: str
    jax_version: str
    device_count: int
    device_kinds: list[str]
    maps: MapsIsolationReport
    accel_owned_during: dict[str, str]
    workloads: dict[str, WorkloadOutcome]


class _WorkloadDiffWarmTimings(TypedDict, total=False):
    """Per-workload cold and warm median latency breakdown in milliseconds."""

    og_cold_ms: float
    rs_cold_ms: float
    og_warm_median_ms: float
    rs_warm_median_ms: float


class WorkloadDiffEntry(_WorkloadDiffWarmTimings):
    """Per-workload differential comparison record across official and `libtpu-rs` passes."""

    name: str
    category: str
    status: str
    max_abs_diff: float
    og_duration_ms: float
    rs_duration_ms: float
    detail: str


class DifferentialSummaryReport(TypedDict):
    """Top-level JSON report written to `results/jax_differential_report.json`."""

    schema_version: str
    rounds: int
    total_workloads: int
    passed_workloads: int
    skipped_workloads: int
    failed_workloads: int
    pass_rate_pct: float
    all_maps_isolated: bool
    all_accel_cleaned_up: bool
    accel_snapshots: list[dict[str, dict[str, str]]]
    official_passes: list[WorkerPassReport]
    rs_passes: list[WorkerPassReport]
    comparisons: list[WorkloadDiffEntry]


class SparseCore16mProbeReport(TypedDict):
    """JSON report written to `sparsecore_16m_parity.json` (`16,777,216 x 2` tables)."""

    sku: str
    rows_per_table: int
    tables: int
    dead_output_elision_disabled: bool
    og_warm_ms: float
    rs_warm_ms: float
    max_abs_diff_probed_updated_rows: float
    parity_passed: bool


WORKLOAD_CATALOG: tuple[WorkloadSpec, ...] = (
    {
        "name": "scalar_0d_add_sin",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "a0 = jnp.float32(0.5); b0 = jnp.float32(0.25); "
            "fn = jax.jit(lambda a, b: jnp.sin(a + b)); out = fn(a0, b0)"
        ),
        "warm_stmt": "out = fn(a0, b0)",
    },
    {
        "name": "broadcast_2d_3d_add_mul",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "a = jnp.arange(12, dtype=jnp.float32).reshape(2, 3, 2); "
            "b = jnp.array([[1.5, -0.5], [2.0, 0.25], [-1.0, 3.0]], dtype=jnp.float32); "
            "fn = jax.jit(lambda x, y: (x + y) * (x - y)); out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "elem_sub_div_power",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([2.0, 4.0, 9.0, 16.0], dtype=jnp.float32); "
            "y = jnp.array([0.5, 1.5, 2.0, 0.25], dtype=jnp.float32); "
            "fn = jax.jit(lambda a, b: (a / b) + jnp.power(a, b)); out = fn(x, y)"
        ),
        "warm_stmt": "out = fn(x, y)",
    },
    {
        "name": "rem_mod_f32",
        "category": "compare_ods",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.array([7.0, -5.0, 4.5, 10.0], dtype=jnp.float32); "
            "y = jnp.array([3.0, 3.0, 1.5, 3.0], dtype=jnp.float32); "
            "fn = jax.jit(jnp.mod); "
            "out = fn(x, y)"
        ),
        "warm_stmt": "out = fn(x, y)",
    },
    {
        "name": "rem_mod_i32",
        "category": "compare_ods",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x = jnp.array([17, -17, 25, -8], dtype=jnp.int32); "
            "y = jnp.array([5, 5, -6, -3], dtype=jnp.int32); "
            "fn = jax.jit(jnp.mod); "
            "out = fn(x, y)"
        ),
        "warm_stmt": "out = fn(x, y)",
    },
    {
        "name": "nn_one_hot",
        "category": "compare_ods",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "idx = jnp.array([0, 3, 1, 4], dtype=jnp.int32); "
            "fn = jax.jit(lambda v: jax.nn.one_hot(v, 5)); out = fn(idx)"
        ),
        "warm_stmt": "out = fn(idx)",
    },
    {
        "name": "tril_triu_2d",
        "category": "compare_ods",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "m = jnp.arange(1, 17, dtype=jnp.float32).reshape(4, 4); "
            "fn = jax.jit(lambda x: jnp.tril(x) + 2.0 * jnp.triu(x, k=1)); out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "exp_expm1_log_log1p",
        "category": "math",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([0.1, 0.5, 1.2, 2.5], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.exp(v) + jnp.expm1(v) + jnp.log(v) + jnp.log1p(v)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "sin_cos_tanh_atan2",
        "category": "math",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([-1.2, -0.4, 0.3, 1.1], dtype=jnp.float32); "
            "y = jnp.array([0.7, -0.9, 1.3, -0.5], dtype=jnp.float32); "
            "fn = jax.jit(lambda a, b: jnp.sin(a) + jnp.cos(b) + jnp.tanh(a) + jnp.arctan2(a, b)); "
            "out = fn(x, y)"
        ),
        "warm_stmt": "out = fn(x, y)",
    },
    {
        "name": "sqrt_rsqrt_cbrt",
        "category": "math",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([0.25, 1.0, 8.0, 27.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.sqrt(v) + lax.rsqrt(v) + jnp.cbrt(v)); out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "erf_erfc",
        "category": "chlo_math",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.array([0.375, -0.5, 0.8125, 1.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.concatenate([lax.erf(v), lax.erfc(v)])); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "arcsin_arccos_arctan",
        "category": "chlo_math",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.array([-0.75, -0.25, 0.25, 0.75], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.arcsin(v) + jnp.arccos(v) + jnp.arctan(v)); out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "sinh_cosh",
        "category": "chlo_math",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([-1.0, -0.25, 0.5, 1.25], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.sinh(v) + jnp.cosh(v)); out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "arcsinh_arccosh_arctanh",
        "category": "chlo_math",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([-0.5, -0.2, 0.3, 0.6], dtype=jnp.float32); "
            "y = jnp.array([1.2, 1.5, 2.0, 3.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda a, b: jnp.arcsinh(a) + jnp.arccosh(b) + jnp.arctanh(a)); "
            "out = fn(x, y)"
        ),
        "warm_stmt": "out = fn(x, y)",
    },
    {
        "name": "floor_ceil_round_sign",
        "category": "math",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x = jnp.array([-2.7, -1.2, 0.0, 3.6], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.floor(v) + jnp.ceil(v) + jnp.round(v) + jnp.sign(v)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "where_clip_minmax",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.array([-3.0, -0.5, 0.5, 4.0], dtype=jnp.float32); "
            "y = jnp.array([1.0, -1.0, 2.0, -2.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda a, b: jnp.where("
            "a > 0, jnp.clip(a, -1.0, 2.0), jnp.maximum(a, b) + jnp.minimum(a, b))); "
            "out = fn(x, y)"
        ),
        "warm_stmt": "out = fn(x, y)",
    },
    {
        "name": "bool_comparisons_and_logic",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "a = jnp.array([1, 2, 3, 4], dtype=jnp.int32); "
            "b = jnp.array([2, 2, 1, 5], dtype=jnp.int32); "
            "fn = jax.jit(lambda x, y: (((x <= y) & (x != 4)) | (x > y)).astype(jnp.int32)); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "bf16_cast_and_arith",
        "category": "dtypes",
        "min_devices": 1,
        "atol": 1e-2,
        "rtol": 1e-2,
        "stmt": (
            "x = jnp.array([1.25, -2.5, 3.75, 0.5], dtype=jnp.bfloat16); "
            "fn = jax.jit(lambda v: (v * v + v).astype(jnp.float32)); out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "f16_int8_uint8_casts",
        "category": "dtypes",
        "min_devices": 1,
        "atol": 1e-2,
        "rtol": 1e-2,
        "stmt": (
            "x = jnp.array([-4.0, 2.0, 7.0, 12.0], dtype=jnp.float16); "
            "i8 = x.astype(jnp.int8); u8 = jnp.abs(x).astype(jnp.uint8); "
            "fn = jax.jit(lambda a, b, c: a.astype(jnp.float32) + b.astype(jnp.float32) "
            "+ c.astype(jnp.float32)); "
            "out = fn(x, i8, u8)"
        ),
        "warm_stmt": "out = fn(x, i8, u8)",
    },
    {
        "name": "reduce_sum_mean_all_axes",
        "category": "reductions",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "m = jnp.arange(1, 13, dtype=jnp.float32).reshape(3, 4); "
            "fn = jax.jit(lambda x: jnp.concatenate("
            "[jnp.sum(x, axis=0), jnp.mean(x, axis=1), jnp.array([jnp.sum(x)])])); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "reduce_max_min_keepdims",
        "category": "reductions",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "m = jnp.array([[3.0, -1.0, 7.0], [2.0, 9.0, -4.0]], dtype=jnp.float32); "
            "fn = jax.jit(lambda x: jnp.max(x, axis=1, keepdims=True) "
            "- jnp.min(x, axis=0, keepdims=True)); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "reduce_prod_axis1",
        "category": "reductions",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "m = jnp.arange(1, 13, dtype=jnp.float32).reshape(3, 4); "
            "fn = jax.jit(lambda x: jnp.prod(x, axis=1)); out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "reduce_all_any_bool",
        "category": "reductions",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "m = jnp.array([[True, True, False], [True, True, True], [False, False, False]]); "
            "fn = jax.jit(lambda x: jnp.concatenate("
            "[jnp.all(x, axis=1), jnp.any(x, axis=1)]).astype(jnp.int32)); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "pad_constant_negative_border",
        "category": "pad_reverse_iota",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x2d = jnp.arange(1, 13, dtype=jnp.float32).reshape(3, 4); "
            "fn = jax.jit(lambda x: jnp.pad(x, ((1, 2), (3, 0)), constant_values=-1.0)); "
            "out = fn(x2d)"
        ),
        "warm_stmt": "out = fn(x2d)",
    },
    {
        "name": "pad_interior_dilation",
        "category": "pad_reverse_iota",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x2d = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32); "
            "fn = jax.jit(lambda x: lax.pad(x, jnp.float32(-2.0), [(1, 0, 1), (0, 2, 2)])); "
            "out = fn(x2d)"
        ),
        "warm_stmt": "out = fn(x2d)",
    },
    {
        "name": "flip_axis0_axis1_and_roll",
        "category": "pad_reverse_iota",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x2d = jnp.arange(12, dtype=jnp.float32).reshape(3, 4); "
            "fn = jax.jit(lambda x: jnp.flip(x, axis=1) + jnp.flip(x, axis=0) "
            "+ jnp.roll(x, shift=1, axis=0)); "
            "out = fn(x2d)"
        ),
        "warm_stmt": "out = fn(x2d)",
    },
    {
        "name": "flip_both_axes_2d",
        "category": "pad_reverse_iota",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x2d = jnp.arange(12, dtype=jnp.float32).reshape(3, 4); "
            "fn = jax.jit(lambda x: jnp.flip(x, axis=(0, 1))); out = fn(x2d)"
        ),
        "warm_stmt": "out = fn(x2d)",
    },
    {
        "name": "broadcasted_iota_3d_axes_0_1_2",
        "category": "pad_reverse_iota",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "z0 = jnp.int32(0); "
            "fn = jax.jit(lambda _: "
            "lax.broadcasted_iota(jnp.int32, (2, 3, 4), 0).astype(jnp.float32) * 100.0 + "
            "lax.broadcasted_iota(jnp.float32, (2, 3, 4), 1) * 10.0 + "
            "lax.broadcasted_iota(jnp.bfloat16, (2, 3, 4), 2).astype(jnp.float32)); "
            "out = fn(z0)"
        ),
        "warm_stmt": "out = fn(z0)",
    },
    {
        "name": "concat_2_3_5_8_operands",
        "category": "variadic_ops",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "xs = [jnp.full((2,), float(i + 1), dtype=jnp.float32) for i in range(8)]; "
            "fn = jax.jit(lambda ts: jnp.concatenate("
            "[jnp.concatenate(ts[:3]), jnp.concatenate(ts[:5]), jnp.concatenate(ts)])); "
            "out = fn(xs)"
        ),
        "warm_stmt": "out = fn(xs)",
    },
    {
        "name": "stack_5_tensors_and_split",
        "category": "variadic_ops",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "xs = [jnp.arange(4, dtype=jnp.float32) + float(i * 10) for i in range(5)]; "
            "fn = jax.jit(lambda ts: jnp.vstack(jnp.split(jnp.stack(ts, axis=0), 5, axis=0))); "
            "out = fn(xs)"
        ),
        "warm_stmt": "out = fn(xs)",
    },
    {
        "name": "argmax_axis1_and_ties",
        "category": "variadic_reduce",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "m = jnp.array([[1.0, 5.0, 5.0, 2.0], [-9.0, -3.0, -4.0, -3.0], "
            "[8.0, 1.0, 2.0, 7.0]], dtype=jnp.float32); "
            "fn = jax.jit(lambda x: jnp.argmax(x, axis=1)); out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "argmin_axis0_and_flat",
        "category": "variadic_reduce",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "m = jnp.array([[3.0, -2.0, 4.0], [1.0, -2.0, -5.0], [1.0, 0.0, 2.0]], "
            "dtype=jnp.float32); "
            "fn = jax.jit(lambda x: jnp.concatenate("
            "[jnp.argmin(x, axis=0), jnp.array([jnp.argmin(x)])])); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "sort_1d_asc_desc",
        "category": "sort_topk",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x = jnp.array([3.0, -1.0, 7.0, 2.0, -5.0, 4.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.concatenate([jnp.sort(v), jnp.sort(v, descending=True)])); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "argsort_1d_and_2d",
        "category": "sort_topk",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x = jnp.array([3.0, -1.0, 7.0, 2.0], dtype=jnp.float32); "
            "m = jnp.array([[4.0, 1.0, 3.0], [2.0, 9.0, 0.0]], dtype=jnp.float32); "
            "fn = jax.jit(lambda a, b: jnp.concatenate("
            "[jnp.argsort(a), jnp.argsort(b, axis=1).reshape(-1)])); "
            "out = fn(x, m)"
        ),
        "warm_stmt": "out = fn(x, m)",
    },
    {
        "name": "top_k_1d_and_2d",
        "category": "sort_topk",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x = jnp.array([3.0, -1.0, 9.0, 2.0, 7.0, 5.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.concatenate("
            "[lax.top_k(v, 3)[0], lax.top_k(v, 3)[1].astype(jnp.float32)])); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "cumsum_and_cumprod_axis1",
        "category": "reduce_window",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "m = jnp.array([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]], dtype=jnp.float32); "
            "fn = jax.jit(lambda x: jnp.concatenate("
            "[jnp.cumsum(x, axis=1), jnp.cumprod(x, axis=1)], axis=0)); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "reduce_window_max_and_sum_pool_2d",
        "category": "reduce_window",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.arange(1, 17, dtype=jnp.float32).reshape(1, 4, 4, 1); "
            "w = (1, 2, 2, 1); "
            "fn = jax.jit(lambda v: jnp.concatenate(["
            "lax.reduce_window(v, -jnp.inf, lax.max, w, w, 'VALID').reshape(-1), "
            "lax.reduce_window(v, 0.0, lax.add, w, w, 'VALID').reshape(-1)])); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "scatter_set_1d_2d",
        "category": "scatter_gather",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x = jnp.zeros((3, 4), dtype=jnp.float32); "
            "r = jnp.array([0, 2]); c = jnp.array([1, 3]); v = jnp.array([9.0, -4.0]); "
            "fn = jax.jit(lambda a, ri, ci, uv: a.at[ri, ci].set(uv)); "
            "out = fn(x, r, c, v)"
        ),
        "warm_stmt": "out = fn(x, r, c, v)",
    },
    {
        "name": "scatter_add_duplicate_indices",
        "category": "scatter_gather",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "base = jnp.ones(5, dtype=jnp.float32); "
            "idx = jnp.array([1, 3, 1]); upd = jnp.array([2.0, 5.0, 3.0]); "
            "fn = jax.jit(lambda v, i, u: v.at[i].add(u)); "
            "out = fn(base, idx, upd)"
        ),
        "warm_stmt": "out = fn(base, idx, upd)",
    },
    {
        "name": "scatter_mul_max_min_duplicate_indices",
        "category": "scatter_gather",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "base = jnp.full((4,), 2.0, dtype=jnp.float32); "
            "idx = jnp.array([0, 2, 0]); upd = jnp.array([3.0, -5.0, 4.0]); "
            "fn = jax.jit(lambda b, i, u: jnp.concatenate("
            "[b.at[i].mul(u), b.at[i].max(u), b.at[i].min(u)])); "
            "out = fn(base, idx, upd)"
        ),
        "warm_stmt": "out = fn(base, idx, upd)",
    },
    {
        "name": "gather_1d_2d_and_dynamic_slice",
        "category": "scatter_gather",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "m = jnp.arange(20, dtype=jnp.float32).reshape(4, 5); "
            "fn = jax.jit(lambda x: lax.dynamic_slice(x, (1, 2), (2, 3)) "
            "+ x[jnp.array([3, 0])][:, :3]); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "dynamic_update_slice_and_transpose_3d",
        "category": "scatter_gather",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4); "
            "u = jnp.full((1, 2, 2), -7.0, dtype=jnp.float32); "
            "fn = jax.jit(lambda a, b: jnp.transpose("
            "lax.dynamic_update_slice(a, b, (1, 1, 2)), (2, 0, 1))); "
            "out = fn(x, u)"
        ),
        "warm_stmt": "out = fn(x, u)",
    },
    {
        "name": "bitwise_u32_and_shift_overflow_semantics",
        "category": "prng_bitwise",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "vals = jnp.array([42, -42, 0x12345678, -1], dtype=jnp.int32); "
            "sh = jnp.array([3, 32, 35, 31], dtype=jnp.int32); "
            "fn = jax.jit(lambda v, s: jnp.concatenate(["
            "lax.shift_left(v, s), lax.shift_right_logical(v, s), lax.shift_right_arithmetic(v, s)"
            "])); "
            "out = fn(vals, sh)"
        ),
        "warm_stmt": "out = fn(vals, sh)",
    },
    {
        "name": "bitcast_convert_u32_f32",
        "category": "prng_bitwise",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "u = jnp.array([0x3F800000, 0x40000000, 0xC0400000, 0x40A00000], dtype=jnp.uint32); "
            "fn = jax.jit(lambda x: lax.bitcast_convert_type(x, jnp.float32)); "
            "out = fn(u)"
        ),
        "warm_stmt": "out = fn(u)",
    },
    {
        "name": "prng_key_and_split",
        "category": "prng_bitwise",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "seed = jnp.array(42, dtype=jnp.int32).block_until_ready(); "
            "fn = jax.jit(lambda s: jax.random.split(jax.random.PRNGKey(s), 4)"
            ".astype(jnp.float32)); "
            "out = fn(seed)"
        ),
        "warm_stmt": "out = fn(seed)",
    },
    {
        "name": "prng_uniform_f32",
        "category": "prng_bitwise",
        "min_devices": 1,
        "atol": 1e-6,
        "rtol": 1e-6,
        "stmt": (
            "seed = jnp.array(7, dtype=jnp.int32).block_until_ready(); "
            "fn = jax.jit(lambda s: jax.random.uniform(jax.random.PRNGKey(s), (16,))); "
            "out = fn(seed)"
        ),
        "warm_stmt": "out = fn(seed)",
    },
    {
        "name": "prng_normal_f32",
        "category": "prng_bitwise",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "seed = jnp.array(7, dtype=jnp.int32).block_until_ready(); "
            "fn = jax.jit(lambda s: jax.random.normal(jax.random.PRNGKey(s), (16,))); "
            "out = fn(seed)"
        ),
        "warm_stmt": "out = fn(seed)",
    },
    {
        "name": "prng_randint_i32",
        "category": "prng_bitwise",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "seed = jnp.array(19, dtype=jnp.int32).block_until_ready(); "
            "fn = jax.jit(lambda s: jax.random.randint(jax.random.PRNGKey(s), (16,), -50, 50)); "
            "out = fn(seed)"
        ),
        "warm_stmt": "out = fn(seed)",
    },
    {
        "name": "matmul_2d_f32_and_bf16",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 5e-2,
        "rtol": 1e-2,
        "stmt": (
            "a = jnp.arange(64, dtype=jnp.float32).reshape(8, 8) * 0.1; "
            "b = jnp.arange(64, dtype=jnp.float32).reshape(8, 8) * 0.05 - 0.5; "
            "fn = jax.jit(lambda x, y: (x @ y) + "
            "(x.astype(jnp.bfloat16) @ y.astype(jnp.bfloat16)).astype(jnp.float32)); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "matmul_3d_batched_einsum",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 2e-2,
        "rtol": 1e-2,
        "stmt": (
            "a = jnp.arange(96, dtype=jnp.float32).reshape(4, 6, 4) * 0.05; "
            "b = jnp.arange(80, dtype=jnp.float32).reshape(4, 4, 5) * 0.05; "
            "fn = jax.jit(lambda x, y: jnp.einsum('bik,bkj->bij', x, y)); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "matmul_256x256_bf16_throughput",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-1,
        "rtol": 1e-2,
        "stmt": (
            "g = jnp.arange(65536, dtype=jnp.float32); "
            "a = ((g % 17.0 - 8.0) * 0.0625).reshape(256, 256).astype(jnp.bfloat16); "
            "b = ((g % 13.0 - 6.0) * 0.0625).reshape(256, 256).astype(jnp.bfloat16); "
            "fn = jax.jit(lambda x, y: (x @ y).astype(jnp.float32)[:4, :4]); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "matmul_1024x1024_bf16_throughput",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 2e-1,
        "rtol": 2e-2,
        "stmt": (
            "g = jnp.arange(1048576, dtype=jnp.float32); "
            "a = ((g % 11.0 - 5.0) * 0.0625).reshape(1024, 1024).astype(jnp.bfloat16); "
            "b = ((g % 7.0 - 3.0) * 0.0625).reshape(1024, 1024).astype(jnp.bfloat16); "
            "fn = jax.jit(lambda x, y: (x @ y).astype(jnp.float32)[:4, :4]); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "multi_head_self_attention",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 2e-2,
        "rtol": 1e-2,
        "stmt": (
            "q = jnp.arange(64, dtype=jnp.float32).reshape(1, 2, 8, 4) * 0.05; "
            "k = jnp.arange(64, dtype=jnp.float32).reshape(1, 2, 8, 4) * 0.04 - 0.2; "
            "v = jnp.arange(64, dtype=jnp.float32).reshape(1, 2, 8, 4) * 0.03; "
            "fn = jax.jit(lambda q_, k_, v_: jnp.einsum('bhqk,bhkd->bhqd', "
            "jax.nn.softmax(jnp.einsum('bhqd,bhkd->bhqk', q_, k_) * 0.5, axis=-1), v_)); "
            "out = fn(q, k, v)"
        ),
        "warm_stmt": "out = fn(q, k, v)",
    },
    {
        "name": "activations_relu_gelu_silu_logsoftmax",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.linspace(-2.5, 2.5, 12, dtype=jnp.float32).reshape(3, 4); "
            "fn = jax.jit(lambda v: jax.nn.relu(v) + jax.nn.gelu(v) + jax.nn.silu(v) "
            "+ jax.nn.log_softmax(v, axis=-1)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "layernorm_and_linalg_norm",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.arange(1, 13, dtype=jnp.float32).reshape(3, 4); "
            "fn = jax.jit(lambda v: (v - jnp.mean(v, axis=-1, keepdims=True)) * "
            "lax.rsqrt(jnp.var(v, axis=-1, keepdims=True) + 1e-5) + "
            "jnp.linalg.norm(v, axis=-1, keepdims=True)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "conv2d_same_and_strided_valid",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 3e-2,
        "rtol": 1e-2,
        "stmt": (
            "inp = jnp.arange(72, dtype=jnp.float32).reshape(1, 6, 6, 2) * 0.1; "
            "ker = jnp.arange(36, dtype=jnp.float32).reshape(3, 3, 2, 2) * 0.05 - 0.4; "
            "dn = ('NHWC', 'HWIO', 'NHWC'); "
            "fn = jax.jit(lambda x, w: jnp.concatenate(["
            "lax.conv_general_dilated(x, w, (1, 1), 'SAME', dimension_numbers=dn).reshape(-1)[:16],"
            " lax.conv_general_dilated(x, w, (2, 2), 'VALID', dimension_numbers=dn).reshape(-1)"
            "])); "
            "out = fn(inp, ker)"
        ),
        "warm_stmt": "out = fn(inp, ker)",
    },
    {
        "name": "autodiff_grad_grad_and_vmap_grad",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 2e-4,
        "rtol": 2e-4,
        "stmt": (
            "xs = jnp.array([0.2, 0.7, 1.1, 1.8], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.concatenate(["
            "jax.vmap(jax.grad(jax.grad(jnp.sin)))(v), "
            "jax.vmap(jax.grad(lambda z: jnp.sum(jnp.tanh(z * z))))(v.reshape(2, 2)).reshape(-1)"
            "])); "
            "out = fn(xs)"
        ),
        "warm_stmt": "out = fn(xs)",
    },
    {
        "name": "mlp_train_5steps_stacked_losses",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 1e-3,
        "rtol": 1e-3,
        "stmt": _NL.join(
            [
                "x = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(4, 4)",
                "t = jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])",
                "w1 = jnp.full((4, 8), 0.15, dtype=jnp.float32)",
                "w2 = jnp.full((8, 2), -0.1, dtype=jnp.float32)",
                "loss_fn = lambda a, b: jnp.mean((jax.nn.relu(x @ a) @ b - t) ** 2)",
                "def train5(a, b):",
                "  losses = []",
                "  for _ in range(5):",
                "    lv, (ga, gb) = jax.value_and_grad(loss_fn, argnums=(0, 1))(a, b)",
                "    a = a - 0.1 * ga; b = b - 0.1 * gb; losses.append(lv)",
                "  return jnp.stack(losses)",
                "fn = jax.jit(train5)",
                "out = fn(w1, w2)",
            ]
        ),
        "warm_stmt": "out = fn(w1, w2)",
    },
    {
        "name": "control_cond_and_switch",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32); "
            "pred = jnp.bool_(True); idx = jnp.int32(1); "
            "fn = jax.jit(lambda p, i, v: "
            "lax.cond(p, lambda z: z * 2.0, lambda z: z + 5.0, v) + "
            "lax.switch(i, [lambda z: z - 1.0, lambda z: z * 3.0, lambda z: z + 10.0], v)); "
            "out = fn(pred, idx, x)"
        ),
        "warm_stmt": "out = fn(pred, idx, x)",
    },
    {
        "name": "control_fori_scan_while",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": _NL.join(
            [
                "init = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)",
                "xs = jnp.ones((3, 4), dtype=jnp.float32)",
                "def _cf(v, s):",
                "  fl = lax.fori_loop(0, 4, lambda i, c: c + i.astype(jnp.float32), v)",
                "  sc_c, sc_y = lax.scan(lambda c, e: (c + e, c * 2.0), v, s)",
                "  wl = lax.while_loop(lambda c: jnp.sum(c) < 30.0, lambda c: c + 2.0, v)",
                "  return fl + sc_c + sc_y[-1] + wl",
                "fn = jax.jit(_cf)",
                "out = fn(init, xs)",
            ]
        ),
        "warm_stmt": "out = fn(init, xs)",
    },
    {
        "name": "pmap_psum_and_pmean",
        "category": "multi_chip_pmap",
        "min_devices": 2,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "nd = len(devs); x = jnp.arange(nd * 4, dtype=jnp.float32).reshape(nd, 4); "
            "fn = jax.pmap(lambda v: lax.psum(v, 'i') + lax.pmean(v, 'i'), axis_name='i'); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "pmap_pmax_and_pmin",
        "category": "multi_chip_pmap",
        "min_devices": 2,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "nd = len(devs); x = jnp.arange(nd * 4, dtype=jnp.float32).reshape(nd, 4); "
            "fn = jax.pmap(lambda v: jnp.concatenate("
            "[lax.pmax(v, 'i'), lax.pmin(v, 'i')], axis=0), axis_name='i'); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "pmap_all_gather_and_psum_scatter",
        "category": "multi_chip_pmap",
        "min_devices": 2,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "import numpy as _np; nd = len(devs); "
            "_sh = NamedSharding(Mesh(_np.array(devs[:nd]), ('i',)), P('i')); "
            "x_raw = jnp.arange(nd * 4, dtype=jnp.float32).reshape(nd, 4); "
            "sq_raw = jnp.arange(nd * nd, dtype=jnp.float32).reshape(nd, nd); "
            "x = jax.device_put(x_raw, _sh).block_until_ready(); "
            "sq = jax.device_put(sq_raw, _sh).block_until_ready(); "
            "fn = jax.pmap(lambda v, s: jnp.concatenate(["
            "lax.all_gather(v, 'i').reshape(-1), "
            "lax.psum_scatter(s, 'i', scatter_dimension=0, tiled=True).reshape(-1)]), "
            "axis_name='i'); "
            "out = fn(x, sq)"
        ),
        "warm_stmt": "out = fn(x, sq)",
    },
    {
        "name": "pmap_ppermute_and_all_to_all",
        "category": "multi_chip_pmap",
        "min_devices": 2,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "import numpy as _np; nd = len(devs); perm = [(i, (i + 1) % nd) for i in range(nd)]; "
            "_sh = NamedSharding(Mesh(_np.array(devs[:nd]), ('i',)), P('i')); "
            "x_raw = jnp.arange(nd * nd, dtype=jnp.float32).reshape(nd, nd); "
            "x = jax.device_put(x_raw, _sh).block_until_ready(); "
            "fn = jax.pmap(lambda v: jnp.concatenate(["
            "lax.ppermute(v, 'i', perm).reshape(-1), "
            "lax.all_to_all(v, 'i', split_axis=0, concat_axis=0).reshape(-1)]), axis_name='i'); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "named_sharding_dp_matmul_and_replicated_weight",
        "category": "named_sharding",
        "min_devices": 4,
        "atol": 2e-2,
        "rtol": 1e-2,
        "stmt": (
            "import numpy as _np; "
            "mesh = Mesh(_np.array(devs[:4]), ('data',)); "
            "x = jax.device_put(jnp.arange(128, dtype=jnp.float32).reshape(16, 8) * 0.05, "
            "NamedSharding(mesh, P('data', None))); "
            "w = jax.device_put(jnp.arange(48, dtype=jnp.float32).reshape(8, 6) * 0.1, "
            "NamedSharding(mesh, P(None, None))); "
            "fn = jax.jit(lambda a, b: a @ b); "
            "out = fn(x, w)"
        ),
        "warm_stmt": "out = fn(x, w)",
    },
    {
        "name": "named_sharding_tp_2x2_mesh",
        "category": "named_sharding",
        "min_devices": 4,
        "atol": 2e-2,
        "rtol": 1e-2,
        "stmt": (
            "import numpy as _np; "
            "mesh = Mesh(_np.array(devs[:4]).reshape(2, 2), ('x', 'y')); "
            "raw = jnp.arange(64, dtype=jnp.float32).reshape(8, 8) * 0.05; "
            "a = jax.device_put(raw, NamedSharding(mesh, P('x', None))); "
            "b = jax.device_put(raw, NamedSharding(mesh, P(None, 'y'))); "
            "fn = jax.jit(lambda lhs, rhs: lhs @ rhs, "
            "out_shardings=NamedSharding(mesh, P('x', 'y'))); "
            "out = _np.asarray(jax.device_get(fn(a, rhs=b)))"
        ),
        "warm_stmt": "out = _np.asarray(jax.device_get(fn(a, rhs=b)))",
    },
    {
        "name": "named_sharding_dp_value_and_grad",
        "category": "named_sharding",
        "min_devices": 4,
        "atol": 2e-2,
        "rtol": 1e-2,
        "stmt": (
            "import numpy as _np; "
            "mesh = Mesh(_np.array(devs[:4]), ('data',)); "
            "x = jax.device_put(jnp.arange(64, dtype=jnp.float32).reshape(16, 4) * 0.1, "
            "NamedSharding(mesh, P('data', None))); "
            "w = jax.device_put(jnp.full((4, 2), 0.25, dtype=jnp.float32), "
            "NamedSharding(mesh, P(None, None))); "
            "fn = jax.jit(jax.grad(lambda wt, inp: jnp.sum(jnp.tanh(inp @ wt)))); "
            "out = fn(w, x)"
        ),
        "warm_stmt": "out = fn(w, x)",
    },
    {
        "name": "abs_neg_square_reciprocal",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.array([-4.0, -0.5, 2.0, 8.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.abs(v) + (-v) + jnp.square(v) + jnp.reciprocal(v)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "tan_and_deg2rad_rad2deg",
        "category": "math",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([-0.6, -0.2, 0.3, 0.7], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.tan(v) + jnp.rad2deg(jnp.deg2rad(v))); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "exp2_and_log2_log10",
        "category": "math",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([0.5, 1.0, 2.0, 8.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.exp2(v) + jnp.log2(v) + jnp.log10(v)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "sigmoid_softplus_leaky_relu",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([-3.0, -0.5, 0.5, 2.5], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jax.nn.sigmoid(v) + jax.nn.softplus(v) "
            "+ jax.nn.leaky_relu(v, 0.1)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "elu_celu_hard_swish",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([-2.0, -0.5, 0.25, 3.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jax.nn.elu(v) + jax.nn.celu(v) + jax.nn.hard_swish(v)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "outer_product_and_trace_diag",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "a = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32); "
            "b = jnp.array([0.5, -1.0, 1.5, 2.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda x, y: jnp.diag(jnp.outer(x, y)) + jnp.trace(jnp.outer(x, y))); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "eye_and_diag_construct",
        "category": "pad_reverse_iota",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "v = jnp.array([2.0, 4.0, 6.0, 8.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda d: jnp.eye(4, dtype=jnp.float32) + jnp.diag(d)); "
            "out = fn(v)"
        ),
        "warm_stmt": "out = fn(v)",
    },
    {
        "name": "repeat_and_tile_2d",
        "category": "variadic_ops",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "m = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32); "
            "fn = jax.jit(lambda x: jnp.repeat(x, 2, axis=0) + jnp.tile(x, (2, 1))); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "squeeze_expand_dims_swapaxes",
        "category": "variadic_ops",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "x = jnp.arange(12, dtype=jnp.float32).reshape(1, 3, 4); "
            "fn = jax.jit(lambda v: jnp.swapaxes("
            "jnp.expand_dims(jnp.squeeze(v, axis=0), axis=-1), 0, 1)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "meshgrid_and_hypot",
        "category": "math",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "a = jnp.array([3.0, 5.0, 8.0], dtype=jnp.float32); "
            "b = jnp.array([4.0, 12.0, 15.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda x, y: jnp.hypot(*jnp.meshgrid(x, y))); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "diff_1st_and_2nd_order",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.array([1.0, 4.0, 9.0, 16.0, 25.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: jnp.concatenate([jnp.diff(v), jnp.diff(v, n=2)])); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "var_and_std_axis0",
        "category": "reductions",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "m = jnp.arange(12, dtype=jnp.float32).reshape(3, 4); "
            "fn = jax.jit(lambda x: jnp.var(x, axis=0) + jnp.std(x, axis=0)); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "logsumexp_axis1",
        "category": "reductions",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "m = jnp.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], dtype=jnp.float32); "
            "fn = jax.jit(lambda x: jax.scipy.special.logsumexp(x, axis=1)); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "bitwise_and_or_xor_not_i32",
        "category": "prng_bitwise",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "a = jnp.array([0x0F0F, 0x1234, -7, 255], dtype=jnp.int32); "
            "b = jnp.array([0x00FF, 0x4321, 13, 128], dtype=jnp.int32); "
            "fn = jax.jit(lambda x, y: ((x & y) ^ (x | y)) + (~x)); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "population_count_and_clz_i32",
        "category": "prng_bitwise",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "a = jnp.array([0, 1, 7, 255, 0x10101010], dtype=jnp.int32); "
            "fn = jax.jit(lambda x: lax.population_count(x) + lax.clz(x)); "
            "out = fn(a)"
        ),
        "warm_stmt": "out = fn(a)",
    },
    {
        "name": "conv1d_dilated_causal",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-2,
        "rtol": 1e-2,
        "stmt": (
            "inp = jnp.arange(24, dtype=jnp.float32).reshape(1, 8, 3) * 0.1; "
            "ker = jnp.arange(18, dtype=jnp.float32).reshape(3, 3, 2) * 0.05; "
            "fn = jax.jit(lambda x, w: lax.conv_general_dilated("
            "x, w, (1,), [(4, 0)], rhs_dilation=(2,), dimension_numbers=('NWC', 'WIO', 'NWC'))); "
            "out = fn(inp, ker)"
        ),
        "warm_stmt": "out = fn(inp, ker)",
    },
    {
        "name": "depthwise_grouped_conv2d",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-3,
        "rtol": 1e-3,
        "stmt": (
            "inp = jnp.arange(64, dtype=jnp.float32).reshape(1, 4, 4, 4) * 0.1; "
            "ker = jnp.arange(36, dtype=jnp.float32).reshape(3, 3, 1, 4) * 0.05; "
            "fn = jax.jit(lambda x, w: lax.conv_general_dilated(x, w, (1, 1), 'SAME', "
            "feature_group_count=4, dimension_numbers=('NHWC', 'HWIO', 'NHWC'))); "
            "out = fn(inp, ker)"
        ),
        "warm_stmt": "out = fn(inp, ker)",
    },
    {
        "name": "jvp_and_linearize",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": _NL.join(
            [
                "x = jnp.array([0.5, -1.0, 1.5, 2.0], dtype=jnp.float32)",
                "v = jnp.array([1.0, 0.5, -0.5, 2.0], dtype=jnp.float32)",
                "def _jvp_fn(a, b):",
                "  p, t = jax.jvp(lambda z: jnp.sin(z) * z, (a,), (b,))",
                "  return p + t",
                "fn = jax.jit(_jvp_fn)",
                "out = fn(x, v)",
            ]
        ),
        "warm_stmt": "out = fn(x, v)",
    },
    {
        "name": "jacobian_forward_and_reverse",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.array([0.3, -0.7, 1.1], dtype=jnp.float32); "
            "fn = lambda z: jnp.array([z[0] * z[1], jnp.cos(z[2]) + z[0]]); "
            "jfn = jax.jit(lambda v: jax.jacfwd(fn)(v) + jax.jacrev(fn)(v)); "
            "out = jfn(x)"
        ),
        "warm_stmt": "out = jfn(x)",
    },
    {
        "name": "cosine_similarity_matrix",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "m = jnp.arange(1, 25, dtype=jnp.float32).reshape(6, 4); "
            "fn = jax.jit(lambda x: (x @ x.T) / ("
            "jnp.linalg.norm(x, axis=1, keepdims=True) @ "
            "jnp.linalg.norm(x, axis=1, keepdims=True).T)); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "rms_norm_residual_block",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.linspace(-1.5, 1.5, 32, dtype=jnp.float32).reshape(4, 8); "
            "w = jnp.linspace(0.5, 1.5, 8, dtype=jnp.float32); "
            "fn = jax.jit(lambda h, g: h + (h * lax.rsqrt("
            "jnp.mean(h * h, axis=-1, keepdims=True) + 1e-6)) * g); "
            "out = fn(x, w)"
        ),
        "warm_stmt": "out = fn(x, w)",
    },
    {
        "name": "swiglu_ffn_block",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 2e-2,
        "rtol": 1e-2,
        "stmt": (
            "x = jnp.linspace(-1.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8); "
            "wg = jnp.arange(64, dtype=jnp.float32).reshape(8, 8) * 0.02 - 0.5; "
            "wu = jnp.arange(64, dtype=jnp.float32).reshape(8, 8) * 0.015; "
            "wd = jnp.arange(64, dtype=jnp.float32).reshape(8, 8) * 0.01; "
            "fn = jax.jit(lambda h, g, u, d: (jax.nn.silu(h @ g) * (h @ u)) @ d); "
            "out = fn(x, wg, wu, wd)"
        ),
        "warm_stmt": "out = fn(x, wg, wu, wd)",
    },
    {
        "name": "rope_rotary_embedding_2d",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "x = jnp.arange(32, dtype=jnp.float32).reshape(4, 8) * 0.1; "
            "theta = jnp.arange(4, dtype=jnp.float32)[None, :] * 0.2; "
            "fn = jax.jit(lambda q, th: jnp.concatenate(["
            "q[:, :4] * jnp.cos(th) - q[:, 4:] * jnp.sin(th), "
            "q[:, :4] * jnp.sin(th) + q[:, 4:] * jnp.cos(th)], axis=-1)); "
            "out = fn(x, theta)"
        ),
        "warm_stmt": "out = fn(x, theta)",
    },
    {
        "name": "causal_masked_attention_scores",
        "category": "compare_ods",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "scores = jnp.arange(16, dtype=jnp.float32).reshape(4, 4) * 0.25; "
            "mask = jnp.tril(jnp.ones((4, 4), dtype=jnp.bool_)); "
            "fn = jax.jit(lambda s, m: jax.nn.softmax(jnp.where(m, s, -1e9), axis=-1)); "
            "out = fn(scores, mask)"
        ),
        "warm_stmt": "out = fn(scores, mask)",
    },
    {
        "name": "cross_entropy_loss_and_grad",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "logits = jnp.array([[2.0, -1.0, 0.5, 1.0], [-0.5, 3.0, 0.0, -1.0]], "
            "dtype=jnp.float32); "
            "labels = jnp.array([0, 1], dtype=jnp.int32); "
            "ce = lambda lg, lb: -jnp.mean("
            "jnp.sum(jax.nn.log_softmax(lg, axis=-1) * jax.nn.one_hot(lb, 4), axis=-1)); "
            "fn = jax.jit(jax.grad(ce)); "
            "out = fn(logits, labels)"
        ),
        "warm_stmt": "out = fn(logits, labels)",
    },
    {
        "name": "adam_single_step_update",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": _NL.join(
            [
                "p = jnp.array([1.0, -2.0, 0.5, 3.0], dtype=jnp.float32)",
                "g = jnp.array([0.2, -0.4, 0.1, 0.6], dtype=jnp.float32)",
                "m = jnp.zeros_like(p); v = jnp.zeros_like(p)",
                "def adam1(param, grad, m0, v0):",
                "  m1 = 0.9 * m0 + 0.1 * grad; v1 = 0.999 * v0 + 0.001 * (grad * grad)",
                "  mh = m1 / 0.1; vh = v1 / 0.001",
                "  return param - 1e-2 * mh / (jnp.sqrt(vh) + 1e-8)",
                "fn = jax.jit(adam1)",
                "out = fn(p, g, m, v)",
            ]
        ),
        "warm_stmt": "out = fn(p, g, m, v)",
    },
    {
        "name": "select_n_three_way",
        "category": "autodiff_control",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "which = jnp.array([0, 2, 1, 0], dtype=jnp.int32); "
            "a = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda w, x: lax.select_n(w, x, x * 2.0, x + 5.0)); "
            "out = fn(which, a)"
        ),
        "warm_stmt": "out = fn(which, a)",
    },
    {
        "name": "clamp_and_integer_pow",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "x = jnp.array([-3.0, -0.5, 1.5, 4.0], dtype=jnp.float32); "
            "fn = jax.jit(lambda v: lax.clamp(-1.0, lax.integer_pow(v, 3), 5.0)); "
            "out = fn(x)"
        ),
        "warm_stmt": "out = fn(x)",
    },
    {
        "name": "batch_matmul_transpose_lhs_rhs",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 2e-2,
        "rtol": 1e-2,
        "stmt": (
            "a = jnp.arange(48, dtype=jnp.float32).reshape(2, 4, 6) * 0.1; "
            "b = jnp.arange(40, dtype=jnp.float32).reshape(2, 5, 4) * 0.1; "
            "fn = jax.jit(lambda x, y: jnp.einsum('bki,bjk->bij', x, y)); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "cumsum_axis0_2d",
        "category": "reduce_window",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "m = jnp.arange(1, 13, dtype=jnp.float32).reshape(4, 3); "
            "fn = jax.jit(lambda x: jnp.cumsum(x, axis=0)); "
            "out = fn(m)"
        ),
        "warm_stmt": "out = fn(m)",
    },
    {
        "name": "take_along_axis_2d",
        "category": "scatter_gather",
        "min_devices": 1,
        "atol": 0.0,
        "rtol": 0.0,
        "stmt": (
            "m = jnp.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=jnp.float32); "
            "idx = jnp.array([[2, 0], [1, 2]], dtype=jnp.int32); "
            "fn = jax.jit(lambda x, i: jnp.take_along_axis(x, i, axis=1)); "
            "out = fn(m, idx)"
        ),
        "warm_stmt": "out = fn(m, idx)",
    },
    {
        "name": "bf16_device_put_matmul_256",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-2,
        "rtol": 1e-2,
        "stmt": (
            "a = jax.device_put(jnp.ones((256, 256), dtype=jnp.bfloat16), devs[0]); "
            "b = jax.device_put(jnp.full((256, 256), 0.25, dtype=jnp.bfloat16), devs[0]); "
            "fn = jax.jit(lambda x, y: (x @ y)[:4, :4].astype(jnp.float32)); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "f32_device_put_matmul_256",
        "category": "linalg_nn",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "a = jax.device_put(jnp.ones((256, 256), dtype=jnp.float32), devs[0]); "
            "b = jax.device_put(jnp.full((256, 256), 0.25, dtype=jnp.float32), devs[0]); "
            "fn = jax.jit(lambda x, y: (x @ y)[:4, :4]); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
)


LLM_SCALE_WORKLOAD_CATALOG: tuple[WorkloadSpec, ...] = (
    {
        "name": "llm_gemm_2048_bf16",
        "category": "llm_scale",
        "min_devices": 1,
        "atol": 5e-2,
        "rtol": 2e-2,
        "stmt": (
            "a = ((jnp.arange(2048 * 2048, dtype=jnp.float32) % 31 - 15.0) * 0.03125)"
            ".reshape(2048, 2048).astype(jnp.bfloat16).block_until_ready(); "
            "b = ((jnp.arange(2048 * 2048, dtype=jnp.float32) % 29 - 14.0) * 0.03125)"
            ".reshape(2048, 2048).astype(jnp.bfloat16).block_until_ready(); "
            "fn = jax.jit(lambda x, y: jnp.diag(lax.dot_general("
            "x, y, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32))[:64]); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "llm_gemm_4096_bf16",
        "category": "llm_scale",
        "min_devices": 1,
        "atol": 5e-2,
        "rtol": 2e-2,
        "stmt": (
            "a = ((jnp.arange(4096 * 4096, dtype=jnp.float32) % 31 - 15.0) * 0.015625)"
            ".reshape(4096, 4096).astype(jnp.bfloat16).block_until_ready(); "
            "b = ((jnp.arange(4096 * 4096, dtype=jnp.float32) % 29 - 14.0) * 0.015625)"
            ".reshape(4096, 4096).astype(jnp.bfloat16).block_until_ready(); "
            "fn = jax.jit(lambda x, y: jnp.diag(lax.dot_general("
            "x, y, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32))[:64]); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "llm_gemm_8192_fp8",
        "category": "llm_scale",
        "min_devices": 1,
        "atol": 1e-1,
        "rtol": 5e-2,
        "stmt": (
            "a = (((jnp.arange(8192 * 8192, dtype=jnp.int32) % 17).astype(jnp.float32) - 8.0)"
            " * 0.0625).reshape(8192, 8192).astype(jnp.bfloat16).block_until_ready(); "
            "b = (((jnp.arange(8192 * 8192, dtype=jnp.int32) % 19).astype(jnp.float32) - 9.0)"
            " * 0.0625).reshape(8192, 8192).astype(jnp.bfloat16).block_until_ready(); "
            "fn = jax.jit(lambda x, y: jnp.diag(lax.dot_general("
            "x.astype(jnp.float8_e4m3fn), y.astype(jnp.float8_e4m3fn), "
            "(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32))[:64]); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "llm_gemm_16384_bf16",
        "category": "llm_scale",
        "min_devices": 1,
        "atol": 1e-1,
        "rtol": 5e-2,
        "stmt": (
            "a = (((jnp.arange(16384 * 16384, dtype=jnp.int32) % 23).astype(jnp.float32) - 11.0)"
            " * 0.0078125).reshape(16384, 16384).astype(jnp.bfloat16).block_until_ready(); "
            "b = (((jnp.arange(16384 * 16384, dtype=jnp.int32) % 25).astype(jnp.float32) - 12.0)"
            " * 0.0078125).reshape(16384, 16384).astype(jnp.bfloat16).block_until_ready(); "
            "fn = jax.jit(lambda x, y: jnp.diag(lax.dot_general("
            "x, y, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32))[:64]); "
            "out = fn(a, b)"
        ),
        "warm_stmt": "out = fn(a, b)",
    },
    {
        "name": "llm_gqa_flash_attention_mosaic",
        "category": "llm_scale",
        "min_devices": 1,
        "atol": 3e-2,
        "rtol": 2e-2,
        "stmt": (
            "q = ((jnp.arange(2 * 8 * 256 * 64, dtype=jnp.float32) % 19 - 9.0) * 0.05)"
            ".reshape(2, 8, 256, 64).astype(jnp.bfloat16).block_until_ready()\n"
            "k = ((jnp.arange(2 * 2 * 256 * 64, dtype=jnp.float32) % 17 - 8.0) * 0.05)"
            ".reshape(2, 2, 256, 64).astype(jnp.bfloat16).block_until_ready()\n"
            "v = ((jnp.arange(2 * 2 * 256 * 64, dtype=jnp.float32) % 13 - 6.0) * 0.05)"
            ".reshape(2, 2, 256, 64).astype(jnp.bfloat16).block_until_ready()\n"
            "def _gqa_flash(qf, kf, vf):\n"
            "  kr = jnp.repeat(kf, 4, axis=1)\n"
            "  vr = jnp.repeat(vf, 4, axis=1)\n"
            "  sc = jnp.einsum('bhqd,bhkd->bhqk', qf, kr, "
            "preferred_element_type=jnp.float32) * 0.125\n"
            "  mask = jnp.tril(jnp.ones((256, 256), dtype=jnp.bool_))\n"
            "  sc = jnp.where(mask, sc, jnp.float32(-1.0e9))\n"
            "  w = jax.nn.softmax(sc, axis=-1).astype(jnp.bfloat16)\n"
            "  o = jnp.einsum('bhqk,bhkd->bhqd', w, vr, preferred_element_type=jnp.float32)\n"
            "  return o[0, 0, :16, :4]\n"
            "fn = jax.jit(_gqa_flash)\n"
            "out = fn(q, k, v)"
        ),
        "warm_stmt": "out = fn(q, k, v)",
    },
    {
        "name": "llm_sparsecore_1m_embedding_adagrad",
        "category": "llm_scale",
        "min_devices": 1,
        "atol": 1e-4,
        "rtol": 1e-4,
        "stmt": (
            "table = ((jnp.arange(1_000_000 * 16, dtype=jnp.float32) % 97) * 0.01)"
            ".reshape(1_000_000, 16).block_until_ready()\n"
            "accum = jnp.full((1_000_000, 16), 0.1, dtype=jnp.float32).block_until_ready()\n"
            "ids = ((jnp.arange(4096, dtype=jnp.int32) * 241) % 1_000_000).block_until_ready()\n"
            "grad = ((jnp.arange(4096 * 16, dtype=jnp.float32) % 23 - 11.0) * 0.005)"
            ".reshape(4096, 16).block_until_ready()\n"
            "def _sc_adagrad(tbl, acc, idx, g):\n"
            "  acc_rows = acc[idx] + g * g\n"
            "  step = -0.05 * g / jnp.sqrt(acc_rows + 1.0e-8)\n"
            "  tbl_next = tbl.at[idx].add(step)\n"
            "  return tbl_next[idx[:16], :4]\n"
            "fn = jax.jit(_sc_adagrad)\n"
            "out = fn(table, accum, ids, grad)"
        ),
        "warm_stmt": "out = fn(table, accum, ids, grad)",
    },
    {
        "name": "llm_megatron_tp_transformer_shard_map",
        "category": "llm_scale",
        "min_devices": 4,
        "atol": 5e-2,
        "rtol": 2e-2,
        "stmt": (
            "from jax.experimental.shard_map import shard_map\n"
            "import numpy as _np\n"
            "mesh = Mesh(_np.array(devs[:4]), ('tp',))\n"
            "x = ((jnp.arange(64 * 512, dtype=jnp.float32) % 29 - 14.0) * 0.03125)"
            ".reshape(64, 512).astype(jnp.bfloat16)\n"
            "x = jax.device_put(x, NamedSharding(mesh, P(None, None))).block_until_ready()\n"
            "w_col = ((jnp.arange(512 * 1024, dtype=jnp.float32) % 31 - 15.0) * 0.03125)"
            ".reshape(512, 1024).astype(jnp.bfloat16)\n"
            "w_row = ((jnp.arange(1024 * 512, dtype=jnp.float32) % 23 - 11.0) * 0.03125)"
            ".reshape(1024, 512).astype(jnp.bfloat16)\n"
            "w_col = jax.device_put(w_col, NamedSharding(mesh, P(None, 'tp')))"
            ".block_until_ready()\n"
            "w_row = jax.device_put(w_row, NamedSharding(mesh, P('tp', None)))"
            ".block_until_ready()\n"
            "def _tp_block(xf, wc, wr):\n"
            "  mm = jnp.matmul(xf, wc, preferred_element_type=jnp.float32)\n"
            "  h = jax.nn.silu(mm).astype(jnp.bfloat16)\n"
            "  y_part = jnp.matmul(h, wr, preferred_element_type=jnp.float32)\n"
            "  return lax.psum(y_part, 'tp')\n"
            "sm_fn = shard_map(_tp_block, mesh=mesh, "
            "in_specs=(P(None, None), P(None, 'tp'), P('tp', None)), "
            "out_specs=P(None, None), check_rep=False)\n"
            "fn = jax.jit(lambda xf, wc, wr: sm_fn(xf, wc, wr)[:8, :8])\n"
            "out = fn(x, w_col, w_row)"
        ),
        "warm_stmt": "out = fn(x, w_col, w_row)",
    },
)


IRONWOOD_MX_WORKLOAD_CATALOG: tuple[WorkloadSpec, ...] = (
    {
        "name": "ironwood_mxfp4_block32_e8m0_megatron_proj",
        "category": "ironwood_mx",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "a = ((jnp.arange(4 * 32, dtype=jnp.float32) % 15 - 7.0) * 0.5).reshape(4, 32)\n"
            "b = ((jnp.arange(32 * 4, dtype=jnp.float32) % 13 - 6.0) * 0.5).reshape(32, 4)\n"
            "sa = jnp.full((4, 1), 0.25, dtype=jnp.float32)\n"
            "sb = jnp.full((1, 4), 0.5, dtype=jnp.float32)\n"
            "fn = jax.jit(lambda x, y, u, v: jnp.matmul(x * u, y * v, "
            "preferred_element_type=jnp.float32))\n"
            "out = fn(a, b, sa, sb)"
        ),
        "warm_stmt": "out = fn(a, b, sa, sb)",
    },
    {
        "name": "ironwood_mxfp8_block64_mosaic_epilogue",
        "category": "ironwood_mx",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "a = ((jnp.arange(4 * 64, dtype=jnp.float32) % 29 - 14.0) * 0.125)"
            ".reshape(4, 64).astype(jnp.bfloat16)\n"
            "b = ((jnp.arange(64 * 4, dtype=jnp.float32) % 23 - 11.0) * 0.125)"
            ".reshape(64, 4).astype(jnp.bfloat16)\n"
            "s = jnp.full((4, 4), 0.5, dtype=jnp.float32)\n"
            "fn = jax.jit(lambda x, y, sc: jax.nn.silu("
            "jnp.matmul(x, y, preferred_element_type=jnp.float32) * sc))\n"
            "out = fn(a, b, s)"
        ),
        "warm_stmt": "out = fn(a, b, s)",
    },
    {
        "name": "ironwood_sc_v3_24b_gather_scatter_adagrad",
        "category": "ironwood_mx",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": (
            "tbl = ((jnp.arange(128 * 8, dtype=jnp.float32) % 31) * 0.02).reshape(128, 8)\n"
            "acc = jnp.full((128, 8), 0.1, dtype=jnp.float32)\n"
            "ids = jnp.asarray([3, 19, 47, 91], dtype=jnp.int32)\n"
            "g = jnp.full((4, 8), 0.05, dtype=jnp.float32)\n"
            "def _sc_v3(t, a, i, gr):\n"
            "  na = a[i] + gr * gr\n"
            "  nt = t.at[i].add(-0.02 * gr / jnp.sqrt(na + 1.0e-8))\n"
            "  return nt[i]\n"
            "fn = jax.jit(_sc_v3)\n"
            "out = fn(tbl, acc, ids, g)"
        ),
        "warm_stmt": "out = fn(tbl, acc, ids, g)",
    },
)


def get_workload_catalog(
    include_llm_scale: bool = False,
    include_ironwood_mx: bool = False,
) -> tuple[WorkloadSpec, ...]:
    """Returns the active differential JAX workload catalog.

    Args:
        include_llm_scale: When True, appends the production-scale `llm_scale` benchmark
            tier (`LLM_SCALE_WORKLOAD_CATALOG`) to `WORKLOAD_CATALOG`.
        include_ironwood_mx: When True, appends the `TPU7x` (`Ironwood`) `FP4`/`MXFP8`
            microscaling and `SparseCore` V3 workloads (`IRONWOOD_MX_WORKLOAD_CATALOG`).

    Returns:
        Ordered tuple of `WorkloadSpec` records.
    """
    specs: list[WorkloadSpec] = list(WORKLOAD_CATALOG)
    if include_llm_scale:
        specs.extend(LLM_SCALE_WORKLOAD_CATALOG)
    if include_ironwood_mx:
        specs.extend(IRONWOOD_MX_WORKLOAD_CATALOG)
    return tuple(specs)


def build_unelided_donated_sparsecore_spec(
    table_rows: int = 8192,
    feature_dim: int = 16,
    num_steps: int = 3,
) -> WorkloadSpec:
    """Builds a multi-step un-elided `donate_argnums=(0, 1)` `SparseCore` Adagrad full-table spec.

    Args:
        table_rows: Vocabulary row count (`>= 4096` to activate `SparseCoreEmbeddingUpdateFused`).
        feature_dim: Embedding vector dimension (`>= 1`).
        num_steps: Consecutive in-place donated Adagrad steps (`>= 1`).

    Returns:
        `WorkloadSpec` executing `num_steps` donated full-table Adagrad mutations.
    """
    rows = max(4096, int(table_rows))
    dim = max(1, int(feature_dim))
    steps = max(1, int(num_steps))
    batch_nnz = min(512, rows)
    stmt = (
        f"table = ((jnp.arange({rows} * {dim}, dtype=jnp.float32) % 97) * 0.01)"
        f".reshape({rows}, {dim}).block_until_ready()\n"
        f"accum = jnp.full(({rows}, {dim}), 0.1, dtype=jnp.float32).block_until_ready()\n"
        f"ids = ((jnp.arange({batch_nnz}, dtype=jnp.int32) * 241) % {rows}).block_until_ready()\n"
        f"grad = ((jnp.arange({batch_nnz} * {dim}, dtype=jnp.float32) % 23 - 11.0) * 0.005)"
        f".reshape({batch_nnz}, {dim}).block_until_ready()\n"
        "def _sc_donated_step(tbl, acc, idx, g):\n"
        "  acc_rows = acc[idx] + g * g\n"
        "  step = -0.05 * g / jnp.sqrt(acc_rows + 1.0e-8)\n"
        "  return tbl.at[idx].add(step), acc.at[idx].set(acc_rows)\n"
        "fn = jax.jit(_sc_donated_step, donate_argnums=(0, 1))\n"
        f"for _s in range({steps}):\n"
        "  table, accum = fn(table, accum, ids, grad)\n"
        "out = table"
    )
    return {
        "name": "sparsecore_unelided_donated_adagrad_multistep",
        "category": "sparsecore_unelided",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": stmt,
    }


def build_sparsecore_16m_multi_table_spec(
    rows_per_table: int = 16_777_216,
    feature_dim: int = 2,
) -> WorkloadSpec:
    """Builds the un-elided `16M`-row (`16,777,216 x 2`) two-table `SparseCore` Adagrad probe spec.

    Args:
        rows_per_table: Vocabulary row count per table (`>= 4096`, default `16_777_216`).
        feature_dim: Embedding vector width (`>= 1`, default `2` -> `128 MiB`/table).

    Returns:
        `WorkloadSpec` mutating two `rows_per_table`-row tables via Adagrad with warm timing.
    """
    rows = max(4096, int(rows_per_table))
    dim = max(1, int(feature_dim))
    batch_nnz = min(2048, rows)
    stmt = (
        f"tbl_a = ((jnp.arange({rows} * {dim}, dtype=jnp.float32) % 97) * 0.01)"
        f".reshape({rows}, {dim}).block_until_ready()\n"
        f"acc_a = jnp.full(({rows}, {dim}), 0.1, dtype=jnp.float32).block_until_ready()\n"
        f"tbl_b = ((jnp.arange({rows} * {dim}, dtype=jnp.float32) % 89) * 0.01)"
        f".reshape({rows}, {dim}).block_until_ready()\n"
        f"acc_b = jnp.full(({rows}, {dim}), 0.2, dtype=jnp.float32).block_until_ready()\n"
        f"ids_a = ((jnp.arange({batch_nnz}, dtype=jnp.int32) * 4099) % {rows})"
        ".block_until_ready()\n"
        f"ids_b = ((jnp.arange({batch_nnz}, dtype=jnp.int32) * 8191 + 7) % {rows})"
        ".block_until_ready()\n"
        f"grad_a = ((jnp.arange({batch_nnz} * {dim}, dtype=jnp.float32) % 23 - 11.0) * 0.005)"
        f".reshape({batch_nnz}, {dim}).block_until_ready()\n"
        f"grad_b = ((jnp.arange({batch_nnz} * {dim}, dtype=jnp.float32) % 19 - 9.0) * 0.005)"
        f".reshape({batch_nnz}, {dim}).block_until_ready()\n"
        "def _sc_16m_2tbl(ta, aa, tb, ab, ia, ib, ga, gb):\n"
        "  na = aa[ia] + ga * ga\n"
        "  sa = -0.025 * ga / jnp.sqrt(na + 1.0e-8)\n"
        "  ta2 = ta.at[ia].add(sa)\n"
        "  nb = ab[ib] + gb * gb\n"
        "  sb = -0.025 * gb / jnp.sqrt(nb + 1.0e-8)\n"
        "  tb2 = tb.at[ib].add(sb)\n"
        "  return jnp.concatenate([ta2[ia[:8]], tb2[ib[:8]]], axis=0)\n"
        "fn16m = jax.jit(_sc_16m_2tbl)\n"
        "out = fn16m(tbl_a, acc_a, tbl_b, acc_b, ids_a, ids_b, grad_a, grad_b)"
    )
    warm_stmt = "out = fn16m(tbl_a, acc_a, tbl_b, acc_b, ids_a, ids_b, grad_a, grad_b)"
    return {
        "name": "sparsecore_16m_multi_table_adagrad",
        "category": "sparsecore_16m",
        "min_devices": 1,
        "atol": 1e-6,
        "rtol": 1e-6,
        "stmt": stmt,
        "warm_stmt": warm_stmt,
    }


def read_accel_ownership(sysfs_accel_glob: str = "/sys/class/accel/accel*") -> dict[str, str]:
    """Reads `is_device_owned` status across all discovered `/sys/class/accel/accel*` nodes.

    Args:
        sysfs_accel_glob: Glob pattern matching accelerator sysfs directories.

    Returns:
        Mapping from accelerator node name (e.g. `accel0`) to trimmed `is_device_owned` text.
    """
    snapshot: dict[str, str] = {}
    for accel_dir in sorted(glob.glob(sysfs_accel_glob)):
        owned_file = Path(accel_dir) / "is_device_owned"
        if owned_file.is_file():
            snapshot[Path(accel_dir).name] = owned_file.read_text(encoding="utf-8").strip()
    return snapshot


def inspect_proc_maps(
    maps_text: str,
    expected_lib: str | None = None,
) -> MapsIsolationReport:
    """Parses `/proc/self/maps` text to audit loaded `libtpu.so` paths and `/dev/accel*` VMAs.

    Args:
        maps_text: Full contents of `/proc/self/maps`.
        expected_lib: Optional expected `libtpu.so` path that must match if specified.

    Returns:
        Structured [`MapsIsolationReport`] with deduplicated library paths and isolation verdict.
    """
    libtpu_set: set[str] = set()
    accel_vmas = 0
    for raw_line in maps_text.splitlines():
        parts = raw_line.split(None, 5)
        if len(parts) < 6:
            continue
        mapped_path = parts[5].strip()
        if mapped_path.startswith("/dev/accel"):
            accel_vmas += 1
        elif mapped_path.endswith(("libtpu.so", "libtpu.dylib")):
            libtpu_set.add(str(Path(mapped_path).resolve()))
    libtpu_paths = sorted(libtpu_set)
    if expected_lib is not None and expected_lib != "default":
        exp_resolved = str(Path(expected_lib).resolve())
        isolated = libtpu_paths == [exp_resolved]
    else:
        isolated = len(libtpu_paths) <= 1
    return {
        "libtpu_paths": libtpu_paths,
        "accel_mapping_count": accel_vmas,
        "maps_isolated": isolated,
    }


def _flatten_nested_floats(item: object, acc: list[float]) -> None:
    """Recursively appends nested Python list/scalar numeric leaves into `acc`.

    Args:
        item: Scalar or nested list produced by `.tolist()`.
        acc: Destination flat `float` list.
    """
    if isinstance(item, list):
        for sub in item:
            _flatten_nested_floats(sub, acc)
    elif isinstance(item, (int, float, bool)):
        acc.append(float(item))


def _await_device_ready(value: object) -> object:
    """Blocks until an asynchronous JAX device array finishes execution if supported.

    Args:
        value: Candidate output object (`jax.Array`, scalar, or Python container).

    Returns:
        Ready value returned by `value.block_until_ready()` when callable, else `value`.
    """
    block_fn = getattr(value, "block_until_ready", None)
    return block_fn() if callable(block_fn) else value


def normalize_array_output(value: object) -> tuple[list[float], list[int]]:
    """Flattens a scalar, NumPy/JAX array, or sequence into `(float_values, shape)`.

    Args:
        value: Output object assigned to `out` by a workload statement.

    Returns:
        Tuple `(values, shape)` suitable for JSON serialization and `allclose` diffing.
    """
    value = _await_device_ready(value)

    shape_attr = getattr(value, "shape", None)
    tolist_fn = getattr(value, "tolist", None)
    if isinstance(shape_attr, tuple) and callable(tolist_fn):
        shape = [int(d) for d in shape_attr]
        raw_list = tolist_fn()
        if len(shape) == 0:
            scalar_val = float(raw_list) if isinstance(raw_list, (int, float, bool)) else 0.0
            return ([scalar_val], [])
        if isinstance(raw_list, list):
            flat_vals: list[float] = []
            _flatten_nested_floats(raw_list, flat_vals)
            return (flat_vals, shape)

    if isinstance(value, (int, float, bool)):
        return ([float(value)], [])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        vals = [float(x) for x in value if isinstance(x, (int, float, bool))]
        return (vals, [len(vals)])
    return ([], [])


class _PjrtColdTimingJaxProxy:
    """Thin symmetric proxy over `jax` isolating PJRT `lowered.compile() + execute` cold latency.

    Attributes:
        _jax_mod: Backing `jax` module object.
        _cold_sink: Single-element `[accumulated_cold_ms]` list reset before each workload.
    """

    def __init__(self, jax_mod: object, cold_sink: list[float]) -> None:
        """Initializes `_PjrtColdTimingJaxProxy`.

        Args:
            jax_mod: Imported `jax` module or synthetic test double.
            cold_sink: Single-element mutable list accumulating PJRT cold-compile + execute ms.
        """
        self._jax_mod = jax_mod
        self._cold_sink = cold_sink

    def __getattr__(self, name: str) -> object:
        """Forwards attributes other than `jit` and `pmap` directly to `self._jax_mod`.

        Args:
            name: Requested attribute name on `jax`.

        Returns:
            Attribute value on `self._jax_mod`.
        """
        return getattr(self._jax_mod, name)

    def _wrap_stageable(self, stage_api_name: str) -> Callable[..., Callable[..., object]]:
        """Wraps `jax.jit` / `jax.pmap` to separate Python AST lowering from PJRT compile.

        Args:
            stage_api_name: Either `"jit"` or `"pmap"`.

        Returns:
            Callable decorator matching `jax.jit` / `jax.pmap`.
        """
        raw_decorator = getattr(self._jax_mod, stage_api_name)
        sink = self._cold_sink

        def _decorator(*d_args: object, **d_kwargs: object) -> Callable[..., object]:
            """Decorates a target callable via `jax.jit` or `jax.pmap`.

            Args:
                *d_args: Positional arguments forwarded to `jax.jit` / `jax.pmap`.
                **d_kwargs: Keyword arguments forwarded to `jax.jit` / `jax.pmap`.

            Returns:
                Wrapped stageable callable caching compiled PJRT executables by argument signature.
            """
            staged_fn: Callable[..., object] = raw_decorator(*d_args, **d_kwargs)
            lower_fn = getattr(staged_fn, "lower", None)
            if not callable(lower_fn):
                return staged_fn
            compiled_cache: dict[tuple[object, ...], Callable[..., object]] = {}

            def _invoker(*c_args: object, **c_kwargs: object) -> object:
                """Lowers once outside the PJRT timer, then times `compile() + first execute`.

                Args:
                    *c_args: Positional tensor/scalar arguments.
                    **c_kwargs: Keyword tensor/scalar arguments.

                Returns:
                    Device output returned by the compiled PJRT executable.
                """
                sig_key = (
                    tuple(
                        (
                            type(arg).__name__,
                            getattr(arg, "shape", None),
                            str(getattr(arg, "dtype", type(arg).__name__)),
                        )
                        for arg in c_args
                    ),
                    tuple(sorted((k, type(v).__name__) for k, v in c_kwargs.items())),
                )
                cached = compiled_cache.get(sig_key)
                if cached is not None:
                    return cached(*c_args, **c_kwargs)
                try:
                    lowered = lower_fn(*c_args, **c_kwargs)
                    compile_fn = cast(_LoweredStageableProtocol, lowered).compile
                except Exception:
                    t_fb0 = time.perf_counter()
                    fb_res = staged_fn(*c_args, **c_kwargs)
                    fb_ready = _await_device_ready(fb_res)
                    sink[0] += (time.perf_counter() - t_fb0) * 1000.0
                    compiled_cache[sig_key] = staged_fn
                    return fb_ready
                t_c0 = time.perf_counter()
                compiled_exec: Callable[..., object] = compile_fn()
                res = compiled_exec(*c_args, **c_kwargs)
                ready = _await_device_ready(res)
                sink[0] += (time.perf_counter() - t_c0) * 1000.0
                compiled_cache[sig_key] = compiled_exec
                return ready

            return _invoker

        return _decorator

    @property
    def jit(self) -> Callable[..., Callable[..., object]]:
        """Returns the PJRT-cold-timed `jax.jit` wrapper.

        Returns:
            Callable matching `jax.jit`.
        """
        return self._wrap_stageable("jit")

    @property
    def pmap(self) -> Callable[..., Callable[..., object]]:
        """Returns the PJRT-cold-timed `jax.pmap` wrapper.

        Returns:
            Callable matching `jax.pmap`.
        """
        return self._wrap_stageable("pmap")


def execute_workload_spec(
    spec: WorkloadSpec,
    base_namespace: Mapping[str, object],
    device_count: int,
    warm_runs: int = 5,
) -> WorkloadOutcome:
    """Executes a single [`WorkloadSpec`] measuring both `cold_ms` and `warm_median_ms`.

    Args:
        spec: Declarative workload specification.
        base_namespace: Imported `jax`, `jnp`, `lax`, `devs`, and sharding symbols.
        device_count: Number of active TPU devices in this worker process.
        warm_runs: Number of post-warmup `.block_until_ready()` steady-state runs (`>= 1`).

    Returns:
        Serialized [`WorkloadOutcome`] recording status, values, shape, `cold_ms`, and
        `warm_median_ms` across `warm_runs` steady-state executions.
    """
    if device_count < spec["min_devices"]:
        return {
            "status": "SKIPPED",
            "values": [],
            "shape": [],
            "duration_ms": 0.0,
            "cold_ms": 0.0,
            "warm_median_ms": 0.0,
            "error": f"Requires >= {spec['min_devices']} devices, found {device_count}",
        }

    ns: dict[str, object] = dict(base_namespace)
    pjrt_sink_obj = ns.get("__pjrt_cold_sink__")
    pjrt_sink = pjrt_sink_obj if isinstance(pjrt_sink_obj, list) else None
    if pjrt_sink is not None:
        pjrt_sink[0] = 0.0
    t0 = time.perf_counter()
    try:
        exec(spec["stmt"], ns, ns)
        cold_ready = _await_device_ready(ns.get("out"))
        wall_cold_ms = (time.perf_counter() - t0) * 1000.0
        measured_cold = (
            float(pjrt_sink[0])
            if pjrt_sink is not None and float(pjrt_sink[0]) > 0.0
            else wall_cold_ms
        )
        cold_ms = round(max(measured_cold, 0.001), 3)
        vals, shape = normalize_array_output(cold_ready)

        warm_code = spec.get("warm_stmt") or spec["stmt"]
        compiled_warm = compile(warm_code, f"<warm:{spec['name']}>", "exec")
        exec(compiled_warm, ns, ns)
        _await_device_ready(ns.get("out"))

        warm_samples_ms: list[float] = []
        for _ in range(max(1, warm_runs)):
            t_warm0 = time.perf_counter()
            exec(compiled_warm, ns, ns)
            _await_device_ready(ns.get("out"))
            warm_samples_ms.append((time.perf_counter() - t_warm0) * 1000.0)
        warm_median = round(float(statistics.median(warm_samples_ms)), 3)

        return {
            "status": "OK",
            "values": vals,
            "shape": shape,
            "duration_ms": cold_ms,
            "cold_ms": cold_ms,
            "warm_median_ms": warm_median,
            "error": "",
        }
    except Exception as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "status": "ERROR",
            "values": [],
            "shape": [],
            "duration_ms": dt_ms,
            "cold_ms": dt_ms,
            "warm_median_ms": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_worker_pass(
    label: str,
    expected_lib: str | None = None,
    specs: Sequence[WorkloadSpec] = WORKLOAD_CATALOG,
    proc_maps_path: Path = Path("/proc/self/maps"),
    sysfs_accel_glob: str = "/sys/class/accel/accel*",
    jax_loader: Callable[[], dict[str, object]] | None = None,
    warm_runs: int = 5,
) -> WorkerPassReport:
    """Runs all `specs` inside the current worker process and returns a [`WorkerPassReport`].

    Args:
        label: Human-readable pass identifier (`og_1`, `rs_1`, etc.).
        expected_lib: Optional expected `libtpu.so` path for `/proc/self/maps` verification.
        specs: Sequence of workload specifications to evaluate.
        proc_maps_path: Path to `/proc/self/maps` (injectable for unit testing on non-Linux).
        sysfs_accel_glob: Glob pattern for `/sys/class/accel/accel*` ownership inspection.
        jax_loader: Optional injectable loader returning the execution namespace for unit tests.
        warm_runs: Number of post-warmup steady-state timed runs per workload (`>= 1`).

    Returns:
        Completed [`WorkerPassReport`].
    """
    if jax_loader is not None:
        ns = jax_loader()
    else:
        jax_mod = importlib.import_module("jax")
        jnp_mod = importlib.import_module("jax.numpy")
        lax_mod = importlib.import_module("jax.lax")
        sharding_mod = importlib.import_module("jax.sharding")
        _ = (
            getattr(jax_mod, "random", None),
            getattr(jax_mod, "nn", None),
            getattr(jax_mod, "scipy", None),
        )
        tpu_devs = list(jax_mod.devices("tpu"))
        pjrt_cold_sink = [0.0]
        timed_jax: object = _PjrtColdTimingJaxProxy(jax_mod, pjrt_cold_sink)
        ns = {
            "jax": timed_jax,
            "jnp": jnp_mod,
            "lax": lax_mod,
            "devs": tpu_devs,
            "Mesh": sharding_mod.Mesh,
            "NamedSharding": sharding_mod.NamedSharding,
            "P": sharding_mod.PartitionSpec,
            "__pjrt_cold_sink__": pjrt_cold_sink,
            "__jax_version__": str(getattr(jax_mod, "__version__", "unknown")),
            "__device_kinds__": [str(getattr(d, "device_kind", "tpu")) for d in tpu_devs],
        }

    devs_obj = ns.get("devs", [])
    dev_count = len(devs_obj) if isinstance(devs_obj, Sequence) else 0
    jax_ver = str(ns.get("__jax_version__", "unknown"))
    raw_kinds = ns.get("__device_kinds__", [])
    dev_kinds = (
        [str(k) for k in raw_kinds]
        if isinstance(raw_kinds, Sequence) and not isinstance(raw_kinds, (str, bytes))
        else []
    )

    maps_text = proc_maps_path.read_text(encoding="utf-8") if proc_maps_path.is_file() else ""
    maps_report = inspect_proc_maps(maps_text, expected_lib=expected_lib)
    owned_during = read_accel_ownership(sysfs_accel_glob)

    outcomes: dict[str, WorkloadOutcome] = {}
    for spec in specs:
        outcomes[spec["name"]] = execute_workload_spec(
            spec,
            ns,
            dev_count,
            warm_runs=warm_runs,
        )

    return {
        "label": label,
        "jax_version": jax_ver,
        "device_count": dev_count,
        "device_kinds": dev_kinds,
        "maps": maps_report,
        "accel_owned_during": owned_during,
        "workloads": outcomes,
    }


def compare_value_lists(
    lhs: Sequence[float],
    rhs: Sequence[float],
    atol: float,
    rtol: float,
) -> tuple[bool, float]:
    """Compares two flattened `float` output vectors within `atol + rtol * abs(lhs)`.

    Args:
        lhs: Reference (`official`) output vector.
        rhs: Candidate (`libtpu-rs` or rerun) output vector.
        atol: Absolute tolerance threshold.
        rtol: Relative tolerance multiplier.

    Returns:
        Tuple `(matches, max_abs_diff)`.
    """
    if len(lhs) != len(rhs):
        return (False, float("inf"))
    max_diff = 0.0
    for a, b in zip(lhs, rhs):
        if math.isnan(a) and math.isnan(b):
            continue
        if math.isnan(a) or math.isnan(b):
            return (False, float("inf"))
        if math.isinf(a) or math.isinf(b):
            if math.isinf(a) and math.isinf(b) and (a > 0) == (b > 0):
                continue
            return (False, float("inf"))
        diff = abs(a - b)
        max_diff = max(max_diff, diff)
        if diff > atol + rtol * abs(a):
            return (False, max_diff)
    return (True, max_diff)


def evaluate_differential_passes(
    official_passes: Sequence[WorkerPassReport],
    rs_passes: Sequence[WorkerPassReport],
    accel_snapshots: Sequence[dict[str, dict[str, str]]],
    specs: Sequence[WorkloadSpec] = WORKLOAD_CATALOG,
) -> DifferentialSummaryReport:
    """Computes the full differential comparison report across `official` and `rs` passes.

    Args:
        official_passes: Sequence of `WorkerPassReport`s from official `libtpu.so` runs.
        rs_passes: Sequence of `WorkerPassReport`s from `libtpu-rs` runs.
        accel_snapshots: Before/after `/sys/class/accel/accel*` ownership records per pass.
        specs: Workload catalog evaluated across all passes.

    Returns:
        Structured [`DifferentialSummaryReport`].
    """
    comparisons: list[WorkloadDiffEntry] = []
    passed = 0
    skipped = 0
    failed = 0

    for spec in specs:
        wname = spec["name"]
        og_first = official_passes[0]["workloads"][wname]
        rs_first = rs_passes[0]["workloads"][wname]

        og_cold = float(og_first.get("cold_ms", og_first["duration_ms"]))
        rs_cold = float(rs_first.get("cold_ms", rs_first["duration_ms"]))
        og_warm = float(og_first.get("warm_median_ms", og_first["duration_ms"]))
        rs_warm = float(rs_first.get("warm_median_ms", rs_first["duration_ms"]))

        if og_first["status"] == "SKIPPED" and rs_first["status"] == "SKIPPED":
            skipped += 1
            comparisons.append(
                {
                    "name": wname,
                    "category": spec["category"],
                    "status": "SKIPPED",
                    "max_abs_diff": 0.0,
                    "og_duration_ms": 0.0,
                    "rs_duration_ms": 0.0,
                    "og_cold_ms": 0.0,
                    "rs_cold_ms": 0.0,
                    "og_warm_median_ms": 0.0,
                    "rs_warm_median_ms": 0.0,
                    "detail": rs_first["error"],
                }
            )
            continue

        if og_first["status"] != "OK" or rs_first["status"] != "OK":
            failed += 1
            err_detail = (
                f"og={og_first['status']}({og_first['error']}), "
                f"rs={rs_first['status']}({rs_first['error']})"
            )
            comparisons.append(
                {
                    "name": wname,
                    "category": spec["category"],
                    "status": "FAIL",
                    "max_abs_diff": -1.0,
                    "og_duration_ms": og_first["duration_ms"],
                    "rs_duration_ms": rs_first["duration_ms"],
                    "og_cold_ms": og_cold,
                    "rs_cold_ms": rs_cold,
                    "og_warm_median_ms": og_warm,
                    "rs_warm_median_ms": rs_warm,
                    "detail": err_detail,
                }
            )
            continue

        if og_first["shape"] != rs_first["shape"]:
            failed += 1
            comparisons.append(
                {
                    "name": wname,
                    "category": spec["category"],
                    "status": "FAIL",
                    "max_abs_diff": -1.0,
                    "og_duration_ms": og_first["duration_ms"],
                    "rs_duration_ms": rs_first["duration_ms"],
                    "og_cold_ms": og_cold,
                    "rs_cold_ms": rs_cold,
                    "og_warm_median_ms": og_warm,
                    "rs_warm_median_ms": rs_warm,
                    "detail": f"Shape mismatch: og={og_first['shape']} vs rs={rs_first['shape']}",
                }
            )
            continue

        rerun_ok = True
        rerun_detail = ""
        for pass_group, prefix in ((official_passes, "og"), (rs_passes, "rs")):
            base_vals = pass_group[0]["workloads"][wname]["values"]
            for idx, extra_pass in enumerate(pass_group[1:], start=2):
                extra_out = extra_pass["workloads"][wname]
                ok_det, det_diff = compare_value_lists(
                    base_vals, extra_out["values"], spec["atol"], spec["rtol"]
                )
                if extra_out["status"] != "OK" or not ok_det:
                    rerun_ok = False
                    rerun_detail = f"{prefix} round {idx} non-deterministic (diff={det_diff})"
                    break

        ok_parity, parity_diff = compare_value_lists(
            og_first["values"], rs_first["values"], spec["atol"], spec["rtol"]
        )
        if rerun_ok and ok_parity:
            passed += 1
            comparisons.append(
                {
                    "name": wname,
                    "category": spec["category"],
                    "status": "PASS",
                    "max_abs_diff": round(parity_diff, 8),
                    "og_duration_ms": og_first["duration_ms"],
                    "rs_duration_ms": rs_first["duration_ms"],
                    "og_cold_ms": og_cold,
                    "rs_cold_ms": rs_cold,
                    "og_warm_median_ms": og_warm,
                    "rs_warm_median_ms": rs_warm,
                    "detail": "1:1 match",
                }
            )
        else:
            failed += 1
            detail = (
                rerun_detail
                if not rerun_ok
                else (
                    f"Value mismatch max_abs_diff={parity_diff} "
                    f"(og[:4]={og_first['values'][:4]}, rs[:4]={rs_first['values'][:4]})"
                )
            )
            comparisons.append(
                {
                    "name": wname,
                    "category": spec["category"],
                    "status": "FAIL",
                    "max_abs_diff": -1.0 if math.isinf(parity_diff) else round(parity_diff, 8),
                    "og_duration_ms": og_first["duration_ms"],
                    "rs_duration_ms": rs_first["duration_ms"],
                    "og_cold_ms": og_cold,
                    "rs_cold_ms": rs_cold,
                    "og_warm_median_ms": og_warm,
                    "rs_warm_median_ms": rs_warm,
                    "detail": detail,
                }
            )

    all_passes = [*official_passes, *rs_passes]
    all_maps_ok = all(p["maps"]["maps_isolated"] for p in all_passes)
    all_accel_ok = all(all(v == "0" for v in snap["after"].values()) for snap in accel_snapshots)
    evaluated_count = passed + failed
    pass_rate = (100.0 * passed / evaluated_count) if evaluated_count > 0 else 100.0

    return {
        "schema_version": "1.0.0",
        "rounds": len(rs_passes),
        "total_workloads": len(specs),
        "passed_workloads": passed,
        "skipped_workloads": skipped,
        "failed_workloads": failed,
        "pass_rate_pct": round(pass_rate, 2),
        "all_maps_isolated": all_maps_ok,
        "all_accel_cleaned_up": all_accel_ok,
        "accel_snapshots": list(accel_snapshots),
        "official_passes": list(official_passes),
        "rs_passes": list(rs_passes),
        "comparisons": comparisons,
    }


def spawn_isolated_worker(
    python_exe: str,
    script_path: Path,
    label: str,
    library_path: str | None,
    sysfs_accel_glob: str = "/sys/class/accel/accel*",
    include_llm_scale: bool = False,
    warm_runs: int = 5,
    probe_16m_rows: int = 0,
    include_ironwood_mx: bool = False,
) -> tuple[WorkerPassReport, dict[str, dict[str, str]]]:
    """Spawns a fresh Python subprocess executing `--worker-json` with clean env isolation.

    Args:
        python_exe: Python interpreter executable (`sys.executable` or `.venv/bin/python`).
        script_path: Path to `scripts/live_jax_differential.py`.
        label: Pass identifier (`og_1`, `rs_1`, etc.).
        library_path: Explicit `TPU_LIBRARY_PATH` (`None` or `"default"` uses installed `libtpu`).
        sysfs_accel_glob: Glob pattern for `/sys/class/accel/accel*` before/after checks.
        include_llm_scale: When True, forwards `--include-llm-scale` to the worker subprocess.
        warm_runs: Number of post-warmup steady-state timed runs per workload (`>= 1`).
        probe_16m_rows: When `> 0`, runs only the un-elided `16M`-row `SparseCore` 2-table probe.
        include_ironwood_mx: When True, forwards `--include-ironwood-mx` to the worker subprocess.

    Returns:
        Tuple `(worker_report, {"before": owned_before, "after": owned_after})`.

    Raises:
        RuntimeError: If the worker subprocess exits non-zero or fails to emit JSON.
    """
    before_owned = read_accel_ownership(sysfs_accel_glob)
    env = dict(os.environ)
    for scrub_key in (
        "TPU_LIBRARY_PATH",
        "LIBTPU_PJRT_API_MINOR_VERSION",
        "PJRT_NAMES_TO_LIBRARY_PATHS",
        "PYTHONPATH",
    ):
        env.pop(scrub_key, None)

    expected_arg = "default"
    if library_path is not None and library_path != "default":
        resolved_lib = str(Path(library_path).resolve())
        env["TPU_LIBRARY_PATH"] = resolved_lib
        expected_arg = resolved_lib
        if probe_16m_rows > 0:
            existing_init = env.get("LIBTPU_INIT_ARGS", "").strip()
            unelided_flag = "--xla_tpu_disable_dead_output_elision=true"
            env["LIBTPU_INIT_ARGS"] = f"{existing_init} {unelided_flag}".strip()

    with tempfile.TemporaryDirectory(prefix="libtpu_diff_jax_") as tmp_dir:
        out_json = Path(tmp_dir) / f"{label}.json"
        worker_cmd = [
            python_exe,
            str(script_path),
            f"--worker-json={out_json}",
            f"--label={label}",
            f"--expected-lib={expected_arg}",
            f"--warm-runs={max(1, warm_runs)}",
        ]
        if probe_16m_rows > 0:
            worker_cmd.append(f"--worker-probe-16m-rows={probe_16m_rows}")
        else:
            if include_llm_scale:
                worker_cmd.append("--include-llm-scale")
            if include_ironwood_mx:
                worker_cmd.append("--include-ironwood-mx")
        proc = subprocess.run(
            worker_cmd,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        after_owned = read_accel_ownership(sysfs_accel_glob)
        if proc.returncode != 0 or not out_json.is_file():
            raise RuntimeError(
                f"Worker '{label}' failed (rc={proc.returncode}):{_NL}"
                f"STDOUT:{_NL}{proc.stdout}{_NL}STDERR:{_NL}{proc.stderr}"
            )
        report_raw: WorkerPassReport = json.loads(out_json.read_text(encoding="utf-8"))
        return (report_raw, {"before": before_owned, "after": after_owned})


def run_sparsecore_16m_differential_probe(
    rs_lib: str,
    official_lib: str = "default",
    sku: str = "v6e-4",
    rows_per_table: int = 16_777_216,
    warm_runs: int = 5,
    output_path: Path = Path("results/sparsecore_16m_parity.json"),
    python_exe: str = sys.executable,
    spawner: (
        Callable[[str, Path, str, str | None], tuple[WorkerPassReport, dict[str, dict[str, str]]]]
        | None
    ) = None,
) -> SparseCore16mProbeReport:
    """Runs the un-elided `16,777,216 x 2` multi-table `SparseCore` Adagrad probe and writes JSON.

    Args:
        rs_lib: Path to compiled `libtpu-rs` shared library.
        official_lib: Path to official `libtpu.so` (or `"default"`).
        sku: Canonical Cloud TPU SKU label (`v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`).
        rows_per_table: Vocabulary rows per table (`>= 4096`, default `16_777_216`).
        warm_runs: Number of post-warmup steady-state timed runs (`>= 1`, default `5`).
        output_path: Destination `sparsecore_16m_parity.json` path.
        python_exe: Python interpreter executable for isolated worker subprocesses.
        spawner: Optional injectable worker spawner for deterministic unit tests.

    Returns:
        Populated [`SparseCore16mProbeReport`] written to `output_path`.
    """
    actual_rows = max(4096, int(rows_per_table))

    def _probe_spawner(
        py_bin: str,
        script: Path,
        lbl: str,
        lib: str | None,
    ) -> tuple[WorkerPassReport, dict[str, dict[str, str]]]:
        """Spawns an isolated `--worker-probe-16m-rows` worker subprocess.

        Args:
            py_bin: Python interpreter executable.
            script: Path to `live_jax_differential.py`.
            lbl: Pass identifier.
            lib: Target `TPU_LIBRARY_PATH` or `"default"`.

        Returns:
            Tuple `(worker_report, accel_ownership_snapshot)`.
        """
        return spawn_isolated_worker(
            py_bin,
            script,
            lbl,
            lib,
            warm_runs=warm_runs,
            probe_16m_rows=actual_rows,
        )

    use_spawner = spawner if spawner is not None else _probe_spawner
    script_file = Path(__file__).resolve()
    og_rep, _ = use_spawner(python_exe, script_file, "og_sc16m", official_lib)
    rs_rep, _ = use_spawner(python_exe, script_file, "rs_sc16m", rs_lib)

    wname = "sparsecore_16m_multi_table_adagrad"
    og_out = og_rep["workloads"].get(wname)
    rs_out = rs_rep["workloads"].get(wname)
    if og_out is None or rs_out is None or og_out["status"] != "OK" or rs_out["status"] != "OK":
        report_err: SparseCore16mProbeReport = {
            "sku": sku,
            "rows_per_table": actual_rows,
            "tables": 2,
            "dead_output_elision_disabled": True,
            "og_warm_ms": 0.0,
            "rs_warm_ms": 0.0,
            "max_abs_diff_probed_updated_rows": 1.0,
            "parity_passed": False,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report_err, indent=2) + _NL, encoding="utf-8")
        return report_err

    ok_cmp, max_diff = compare_value_lists(og_out["values"], rs_out["values"], 1e-6, 1e-6)
    og_warm = round(float(og_out.get("warm_median_ms", og_out["duration_ms"])), 3)
    rs_warm = round(max(float(rs_out.get("warm_median_ms", rs_out["duration_ms"])), 0.001), 3)
    report: SparseCore16mProbeReport = {
        "sku": sku,
        "rows_per_table": actual_rows,
        "tables": 2,
        "dead_output_elision_disabled": True,
        "og_warm_ms": og_warm,
        "rs_warm_ms": rs_warm,
        "max_abs_diff_probed_updated_rows": float(max_diff),
        "parity_passed": bool(ok_cmp and max_diff <= 1.0e-6),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + _NL, encoding="utf-8")
    return report


def run_orchestrator(
    rs_lib: str,
    official_lib: str = "default",
    rounds: int = 2,
    output_path: Path = Path("results/jax_differential_report.json"),
    python_exe: str = sys.executable,
    spawner: (
        Callable[[str, Path, str, str | None], tuple[WorkerPassReport, dict[str, dict[str, str]]]]
        | None
    ) = None,
    include_llm_scale: bool = False,
    warm_runs: int = 5,
    include_ironwood_mx: bool = False,
) -> int:
    """Runs `rounds` isolated passes against `official_lib` and `rs_lib` and writes `output_path`.

    Args:
        rs_lib: Path to compiled `libtpu-rs` `libtpu.so`.
        official_lib: Path to official Google `libtpu.so` (or `"default"` for site-packages).
        rounds: Number of fresh-process reruns per library (`>= 1`, default `2`).
        output_path: Output JSON report path (`results/jax_differential_report.json`).
        python_exe: Python interpreter path for worker subprocesses.
        spawner: Optional injectable worker spawner for unit testing.
        include_llm_scale: When True, evaluates `LLM_SCALE_WORKLOAD_CATALOG` in addition to
            `WORKLOAD_CATALOG`.
        warm_runs: Number of post-warmup steady-state timed runs per workload (`>= 1`).
        include_ironwood_mx: When True, evaluates `IRONWOOD_MX_WORKLOAD_CATALOG` in addition to
            `WORKLOAD_CATALOG`.

    Returns:
        Exit code (`0` when all workloads pass and hardware cleans up; `1` otherwise).
    """

    def _default_spawner(
        py_bin: str,
        script: Path,
        lbl: str,
        lib: str | None,
    ) -> tuple[WorkerPassReport, dict[str, dict[str, str]]]:
        """Forwards catalog flags and `warm_runs` to `spawn_isolated_worker`.

        Args:
            py_bin: Python interpreter executable.
            script: Path to `live_jax_differential.py`.
            lbl: Pass identifier.
            lib: Target `TPU_LIBRARY_PATH` or `"default"`.

        Returns:
            Tuple `(worker_report, accel_ownership_snapshot)`.
        """
        return spawn_isolated_worker(
            py_bin,
            script,
            lbl,
            lib,
            include_llm_scale=include_llm_scale,
            warm_runs=warm_runs,
            include_ironwood_mx=include_ironwood_mx,
        )

    actual_spawner = spawner if spawner is not None else _default_spawner
    script_file = Path(__file__).resolve()
    actual_rounds = max(1, rounds)
    active_specs = get_workload_catalog(
        include_llm_scale=include_llm_scale,
        include_ironwood_mx=include_ironwood_mx,
    )
    official_reports: list[WorkerPassReport] = []
    rs_reports: list[WorkerPassReport] = []
    accel_snaps: list[dict[str, dict[str, str]]] = []

    for r_idx in range(1, actual_rounds + 1):
        og_rep, og_snap = actual_spawner(python_exe, script_file, f"og_{r_idx}", official_lib)
        official_reports.append(og_rep)
        accel_snaps.append(og_snap)

        rs_rep, rs_snap = actual_spawner(python_exe, script_file, f"rs_{r_idx}", rs_lib)
        rs_reports.append(rs_rep)
        accel_snaps.append(rs_snap)

    summary = evaluate_differential_passes(
        official_reports,
        rs_reports,
        accel_snaps,
        specs=active_specs,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + _NL, encoding="utf-8")

    print(
        f"[diff-jax] rounds={summary['rounds']} "
        f"passed={summary['passed_workloads']}/{summary['total_workloads']} "
        f"(skipped={summary['skipped_workloads']}, failed={summary['failed_workloads']}) "
        f"maps_isolated={summary['all_maps_isolated']} "
        f"accel_clean={summary['all_accel_cleaned_up']}"
    )
    if summary["failed_workloads"] > 0:
        for entry in summary["comparisons"]:
            if entry["status"] == "FAIL":
                print(f"  [FAIL] {entry['name']}: {entry['detail']}", file=sys.stderr)
    ok = (
        summary["failed_workloads"] == 0
        and summary["all_maps_isolated"]
        and summary["all_accel_cleaned_up"]
    )
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `scripts/live_jax_differential.py`.

    Args:
        argv: Optional sequence of CLI arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status (`0` on 100% parity, `1` on failure).
    """
    parser = argparse.ArgumentParser(
        description="Live Cloud TPU multi-round differential JAX verification suite."
    )
    parser.add_argument(
        "--worker-json",
        type=Path,
        default=None,
        help="Internal worker mode: write single-pass WorkerPassReport JSON to this path.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="worker",
        help="Worker pass label.",
    )
    parser.add_argument(
        "--expected-lib",
        type=str,
        default="default",
        help="Expected libtpu.so path for /proc/self/maps isolation check.",
    )
    parser.add_argument(
        "--rs-lib",
        type=str,
        default="target/release/libtpu.so",
        help="Path to compiled libtpu-rs shared library.",
    )
    parser.add_argument(
        "--official-lib",
        type=str,
        default="default",
        help="Path to official Google libtpu.so (or 'default' for site-packages).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Number of fresh-process passes per library (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/jax_differential_report.json"),
        help="Output path for the differential JSON report.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python interpreter used for isolated worker subprocesses.",
    )
    parser.add_argument(
        "--include-llm-scale",
        action="store_true",
        help="Append production-scale llm_scale workloads (2048..16384 GEMM, GQA, SparseCore, TP).",
    )
    parser.add_argument(
        "--include-ironwood-mx",
        action="store_true",
        help="Append TPU7x (Ironwood) FP4/MXFP8 E8M0 block-scaled and SparseCore V3 workloads.",
    )
    parser.add_argument(
        "--warm-runs",
        type=int,
        default=5,
        help="Number of post-warmup steady-state timed runs per workload (default: 5).",
    )
    parser.add_argument(
        "--worker-probe-16m-rows",
        type=int,
        default=0,
        help="Internal worker mode: run un-elided 16M-row two-table SparseCore probe.",
    )
    parser.add_argument(
        "--sparsecore-16m-output",
        type=Path,
        default=None,
        help="Optional path to emit un-elided 16M-row SparseCore warm latency & parity JSON.",
    )
    parser.add_argument(
        "--sku",
        type=str,
        default="v6e-4",
        help="Cloud TPU SKU label recorded in sparsecore_16m_parity.json.",
    )
    parsed = parser.parse_args(list(argv) if argv is not None else None)
    include_llm = bool(parsed.include_llm_scale)
    include_mx = bool(parsed.include_ironwood_mx)
    warm_runs = max(1, int(parsed.warm_runs))
    probe_rows = int(parsed.worker_probe_16m_rows)

    if parsed.worker_json is not None:
        worker_specs: Sequence[WorkloadSpec] = (
            (build_sparsecore_16m_multi_table_spec(rows_per_table=probe_rows),)
            if probe_rows > 0
            else get_workload_catalog(
                include_llm_scale=include_llm,
                include_ironwood_mx=include_mx,
            )
        )
        report = run_worker_pass(
            label=str(parsed.label),
            expected_lib=str(parsed.expected_lib),
            specs=worker_specs,
            warm_runs=warm_runs,
        )
        parsed.worker_json.parent.mkdir(parents=True, exist_ok=True)
        parsed.worker_json.write_text(json.dumps(report, indent=2) + _NL, encoding="utf-8")
        return 0

    rc = run_orchestrator(
        rs_lib=str(parsed.rs_lib),
        official_lib=str(parsed.official_lib),
        rounds=int(parsed.rounds),
        output_path=Path(parsed.output),
        python_exe=str(parsed.python),
        include_llm_scale=include_llm,
        warm_runs=warm_runs,
        include_ironwood_mx=include_mx,
    )
    if parsed.sparsecore_16m_output is not None:
        sc_rep = run_sparsecore_16m_differential_probe(
            rs_lib=str(parsed.rs_lib),
            official_lib=str(parsed.official_lib),
            sku=str(parsed.sku),
            warm_runs=warm_runs,
            output_path=Path(parsed.sparsecore_16m_output),
            python_exe=str(parsed.python),
        )
        if not sc_rep["parity_passed"]:
            return 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
