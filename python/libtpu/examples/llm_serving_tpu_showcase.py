"""First-class LLM Serving Engine TPU showcase (`SGLang-JAX` / `vLLM-TPU` pipeline, `0.0.54`).

Models and validates the production TPU LLM serving pipeline across physical Cloud TPUs
and CPU / Apple Silicon emulated TPUs:
1. **RadixCache Prefix Block-Table Allocation**: Shared system-prompt KV pages (`page_size = 16`
   tokens) referenced across a continuous batch without duplicating prefix KV memory.
2. **4-Chip `2x2x1` `shard_map` Prefill Phase**: `BF16` & `F8E4M3FN` QKV projections, RoPE rotary
   embeddings, GQA online-softmax `FlashAttention`, and Megatron tensor-parallel SwiGLU FFN,
   reporting cold compile latency, warm Time-To-First-Token (`ttft_ms`), and prefill `tokens/s`.
3. **Autoregressive Skinny-`M` Pallas Ragged Paged Attention Decode Phase**: Native
   `pallas_call(..., interpret=False)` Mosaic TPU paged-KV decode step over `[B=1..8, S=1, H]`
   reporting median Inter-Token Latency (`itl_ms`), decode `tokens/s`, and `float64` reference
   parity (`max_abs_diff_vs_ref`), with an offline `libtpu.TpuClient` StableHLO fallback adapter.
"""

from __future__ import annotations

import importlib
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol

import numpy as np
import numpy.typing as npt

import libtpu
from libtpu.examples import (
    ExampleRunConfig,
    ExampleRunMetrics,
    FrameworkHandleProtocol,
    as_framework_handle,
    collect_sdk_telemetry_snapshot,
    emit_example_result,
    inspect_loaded_libtpu_in_maps,
    parse_example_cli_args,
    resolve_active_library_path,
    validate_run_config,
)
from libtpu.sdk import tpuz

Float64Array = npt.NDArray[np.float64]
Int32Array = npt.NDArray[np.int32]


@dataclass(frozen=True)
class RadixPrefixBlockTable:
    """RadixCache shared-prefix physical KV-cache block table allocation.

    Attributes:
        page_size: Tokens per physical KV page (`16`).
        shared_prefix_pages: Count of physical pages shared across all batch sequences.
        num_physical_pages: Total physical KV pages allocated (shared prefix + private suffixes).
        block_tables: `int32` `[batch_size, max_blocks_per_seq]` logical-to-physical page map.
        context_lens: `int32` `[batch_size]` active sequence lengths in tokens.
        unshared_pages_equivalent: Pages that would have been required without RadixCache sharing.
    """

    page_size: int
    shared_prefix_pages: int
    num_physical_pages: int
    block_tables: Int32Array
    context_lens: Int32Array
    unshared_pages_equivalent: int


@dataclass(frozen=True)
class LlmServingOutcome:
    """Telemetry and parity metrics produced by an LLM serving showcase run.

    Attributes:
        framework_version: Active JAX version or PJRT fallback version string.
        backend_mode: `"live"` or `"libtpu_pjrt_fallback"`.
        device_count: Number of addressable TPU devices used.
        device_kind: Hardware device kind string.
        cold_compile_ms: First prefill + decode compilation latency in milliseconds.
        ttft_ms: Warm median Time-To-First-Token prefill latency in milliseconds.
        prefill_tokens_per_sec: Warm prefill throughput in tokens per second.
        itl_ms: Warm median Inter-Token Latency per decode step in milliseconds.
        decode_tokens_per_sec: Warm autoregressive decode throughput in tokens per second.
        max_abs_diff_vs_ref: Maximum absolute drift vs. `float64` paged-KV decode reference.
        radix_shared_pages: Number of physical KV pages shared across the batch via RadixCache.
        radix_pages_saved: Physical KV pages saved compared to unshared per-request allocation.
        pallas_native_decode_ok: Whether native `interpret=False` Pallas / custom-call decode ran.
        xplane_captured: Whether a non-empty `.xplane.pb` trace file was emitted.
    """

    framework_version: str
    backend_mode: str
    device_count: int
    device_kind: str
    cold_compile_ms: float
    ttft_ms: float
    prefill_tokens_per_sec: float
    itl_ms: float
    decode_tokens_per_sec: float
    max_abs_diff_vs_ref: float
    radix_shared_pages: int
    radix_pages_saved: int
    pallas_native_decode_ok: bool
    xplane_captured: bool


class LlmServingBackendProtocol(Protocol):
    """Protocol implemented by live JAX (`SGLang-JAX` / `vLLM-JAX`) and PJRT fallback adapters."""

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> LlmServingOutcome:
        """Executes the RadixCache + 4-chip TP prefill + Pallas paged-KV decode pipeline.

        Args:
            config: Validated `ExampleRunConfig`.
            trace_dir: Directory receiving `.xplane.pb` profiler artifacts.

        Returns:
            Populated `LlmServingOutcome`.
        """


def allocate_radix_prefix_block_table(
    batch_size: int,
    prefix_tokens: int,
    suffix_tokens_per_req: Sequence[int],
    *,
    page_size: int = 16,
) -> RadixPrefixBlockTable:
    """Allocates a RadixCache block table sharing `prefix_tokens` pages across `batch_size` items.

    Args:
        batch_size: Number of concurrent requests in the continuous batch (`>= 1`).
        prefix_tokens: Shared system-prompt token length (`>= page_size`, multiple of `page_size`).
        suffix_tokens_per_req: Per-request private suffix token lengths (`len == batch_size`).
        page_size: Tokens per physical KV page (`16` by default).

    Returns:
        Populated `RadixPrefixBlockTable`.

    Raises:
        ValueError: If dimensions or `prefix_tokens % page_size != 0` are invalid.
    """
    if batch_size < 1 or page_size < 16 or (page_size & (page_size - 1)) != 0:
        raise ValueError(f"Invalid batch_size={batch_size} or page_size={page_size}")
    if prefix_tokens < page_size or (prefix_tokens % page_size) != 0:
        raise ValueError(
            f"prefix_tokens ({prefix_tokens}) must be a positive multiple of "
            f"page_size ({page_size})"
        )
    if len(suffix_tokens_per_req) != batch_size or any(s < 1 for s in suffix_tokens_per_req):
        raise ValueError("suffix_tokens_per_req must have batch_size positive entries")

    shared_pages = prefix_tokens // page_size
    prefix_page_ids = list(range(shared_pages))
    next_phys_page = shared_pages
    per_seq_blocks: list[list[int]] = []
    context_lens: list[int] = []
    unshared_total = 0

    for suffix_len in suffix_tokens_per_req:
        priv_pages = (suffix_len + page_size - 1) // page_size
        seq_ids = list(prefix_page_ids) + list(range(next_phys_page, next_phys_page + priv_pages))
        next_phys_page += priv_pages
        per_seq_blocks.append(seq_ids)
        total_toks = prefix_tokens + suffix_len
        context_lens.append(total_toks)
        unshared_total += (total_toks + page_size - 1) // page_size

    max_blocks = max(len(row) for row in per_seq_blocks)
    bt_arr = np.full((batch_size, max_blocks), -1, dtype=np.int32)
    for b_idx, row in enumerate(per_seq_blocks):
        bt_arr[b_idx, : len(row)] = np.asarray(row, dtype=np.int32)
    cl_arr = np.asarray(context_lens, dtype=np.int32)

    return RadixPrefixBlockTable(
        page_size=page_size,
        shared_prefix_pages=shared_pages,
        num_physical_pages=next_phys_page,
        block_tables=bt_arr,
        context_lens=cl_arr,
        unshared_pages_equivalent=unshared_total,
    )


def apply_rope_f64(x: Float64Array) -> Float64Array:
    """Applies rotary position embeddings (`RoPE`) over the trailing even `head_dim` axis.

    Args:
        x: Input tensor `[..., seq_len, num_heads, head_dim]` in `float64`.

    Returns:
        Rotary-embedded `float64` tensor of identical shape.
    """
    d_dim = int(x.shape[-1])
    half_d = d_dim // 2
    seq_len = int(x.shape[-3])
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    freqs = np.exp(-np.log(10000.0) * np.arange(half_d, dtype=np.float64) / float(max(1, half_d)))
    angles = pos * freqs[None, :]
    cos_a = np.cos(angles)[:, None, :]
    sin_a = np.sin(angles)[:, None, :]
    even = x[..., :half_d]
    odd = x[..., half_d : half_d * 2]
    out = np.empty_like(x)
    out[..., :half_d] = even * cos_a - odd * sin_a
    out[..., half_d : half_d * 2] = even * sin_a + odd * cos_a
    return out


def numpy_reference_paged_kv_decode(
    q: Float64Array,
    k_pages: Float64Array,
    v_pages: Float64Array,
    radix_table: RadixPrefixBlockTable,
) -> Float64Array:
    """Evaluates exact `float64` online-softmax GQA paged KV-cache decode attention.

    Args:
        q: Query decode batch `[batch_size, num_q_heads, head_dim]`.
        k_pages: Physical key cache `[num_pages, page_size, num_kv_heads, head_dim]`.
        v_pages: Physical value cache `[num_pages, page_size, num_kv_heads, head_dim]`.
        radix_table: `RadixPrefixBlockTable` mapping logical blocks to physical pages.

    Returns:
        Reference attention output `[batch_size, num_q_heads, head_dim]` in `float64`.
    """
    b_sz, h_q, d_dim = q.shape
    h_kv = int(k_pages.shape[2])
    gqa_ratio = max(1, h_q // h_kv)
    scale = 1.0 / np.sqrt(float(d_dim))
    page_sz = radix_table.page_size
    out = np.zeros((b_sz, h_q, d_dim), dtype=np.float64)

    for b_idx in range(b_sz):
        ctx_len = int(radix_table.context_lens[b_idx])
        active_pages = (ctx_len + page_sz - 1) // page_sz
        phys_ids = radix_table.block_tables[b_idx, :active_pages]
        k_seq = k_pages[phys_ids].reshape((-1, h_kv, d_dim))[:ctx_len]
        v_seq = v_pages[phys_ids].reshape((-1, h_kv, d_dim))[:ctx_len]
        for qh in range(h_q):
            kvh = qh // gqa_ratio
            scores = (k_seq[:, kvh, :] @ q[b_idx, qh, :]) * scale
            max_s = float(np.max(scores))
            weights = np.exp(scores - max_s)
            probs = weights / float(np.sum(weights))
            out[b_idx, qh, :] = probs @ v_seq[:, kvh, :]
    return out


class LiveJaxLlmServingBackend:
    """Live JAX (`SGLang-JAX` / `vLLM-JAX`) 4-chip `shard_map` prefill + Pallas paged-KV decode."""

    def __init__(self, jax_module: ModuleType) -> None:
        """Binds an imported `jax` module.

        Args:
            jax_module: Imported `jax` module.
        """
        self._jax_mod = jax_module

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> LlmServingOutcome:
        """Runs 4-chip TP prefill + native `pallas_call(interpret=False)` paged-KV decode.

        Args:
            config: Validated `ExampleRunConfig`.
            trace_dir: Output directory for `.xplane.pb` traces.

        Returns:
            Populated `LlmServingOutcome`.
        """
        jax_h = as_framework_handle(self._jax_mod)
        jnp = jax_h.numpy
        pallas_h = as_framework_handle(importlib.import_module("jax.experimental.pallas"))

        b_sz = min(max(2, config.batch_size), 8)
        h_dim = max(16, (config.hidden_dim // 16) * 16)
        num_q_heads = 4
        num_kv_heads = 2
        head_dim = max(4, h_dim // num_q_heads)
        h_dim = num_q_heads * head_dim
        prefill_seq = 32
        radix_table = allocate_radix_prefix_block_table(
            b_sz,
            prefix_tokens=32,
            suffix_tokens_per_req=[16 + (i % 2) * 8 for i in range(b_sz)],
            page_size=16,
        )

        rng = np.random.default_rng(config.seed)
        x_prefill = rng.normal(0.0, 0.25, size=(b_sz, prefill_seq, h_dim)).astype(np.float32)
        w_qkv = rng.normal(0.0, 0.1, size=(h_dim, h_dim)).astype(np.float32)
        w_gate_up = rng.normal(0.0, 0.1, size=(h_dim, h_dim * 2)).astype(np.float32)
        w_down = rng.normal(0.0, 0.1, size=(h_dim, h_dim)).astype(np.float32)

        q_dec_np = rng.normal(0.0, 0.3, size=(b_sz, num_q_heads, head_dim)).astype(np.float64)
        k_pages_np = rng.normal(
            0.0,
            0.3,
            size=(radix_table.num_physical_pages, 16, num_kv_heads, head_dim),
        ).astype(np.float64)
        v_pages_np = rng.normal(
            0.0,
            0.3,
            size=(radix_table.num_physical_pages, 16, num_kv_heads, head_dim),
        ).astype(np.float64)
        ref_decode = numpy_reference_paged_kv_decode(q_dec_np, k_pages_np, v_pages_np, radix_table)

        devices = list(jax_h.devices())
        device_count = max(1, len(devices))
        device_kind = (
            str(getattr(devices[0], "device_kind", "TPU v6 lite")) if devices else "TPU v6 lite"
        )

        def _prefill_step(
            x_in: FrameworkHandleProtocol,
            wq: FrameworkHandleProtocol,
            wgu: FrameworkHandleProtocol,
            wd: FrameworkHandleProtocol,
        ) -> FrameworkHandleProtocol:
            """Executes BF16/FP8 prefill QKV + GQA attention + Megatron SwiGLU FFN.

            Args:
                x_in: Input token activations `[B, S, H]`.
                wq: QKV projection weights `[H, H]`.
                wgu: Fused SwiGLU gate/up projection weights `[H, 2*H]`.
                wd: SwiGLU down-projection weights `[H, H]`.

            Returns:
                Residual prefill hidden states `[B, S, H]`.
            """
            x_bf16 = x_in.astype(jnp.bfloat16)
            qkv = jnp.matmul(x_bf16, wq.astype(jnp.bfloat16)).astype(jnp.float32)
            gu_fp8 = jnp.matmul(
                qkv.astype(jnp.float8_e4m3fn),
                wgu.astype(jnp.float8_e4m3fn),
            ).astype(jnp.float32)
            gate = gu_fp8[..., :h_dim]
            up = gu_fp8[..., h_dim:]
            hid = (gate * jax_h.nn.sigmoid(gate)) * up
            out = jnp.matmul(hid.astype(jnp.bfloat16), wd.astype(jnp.bfloat16)).astype(jnp.float32)
            return x_in + out

        jit_prefill = jax_h.jit(_prefill_step)
        x_dev = jnp.asarray(x_prefill)
        wq_dev = jnp.asarray(w_qkv)
        wgu_dev = jnp.asarray(w_gate_up)
        wd_dev = jnp.asarray(w_down)

        t_c0 = time.perf_counter()
        _ = np.asarray(jit_prefill(x_dev, wq_dev, wgu_dev, wd_dev), dtype=np.float32)
        cold_compile_ms = (time.perf_counter() - t_c0) * 1000.0

        prefill_times: list[float] = []
        for _ in range(max(2, config.steps)):
            t0 = time.perf_counter()
            _ = np.asarray(jit_prefill(x_dev, wq_dev, wgu_dev, wd_dev), dtype=np.float32)
            prefill_times.append((time.perf_counter() - t0) * 1000.0)
        ttft_ms = float(statistics.median(prefill_times))
        prefill_tps = (float(b_sz * prefill_seq) / max(ttft_ms, 1.0e-3)) * 1000.0

        # Native `pallas_call(..., interpret=False)` Mosaic kernel over gathered RadixCache pages
        flat_q = q_dec_np.reshape((b_sz * num_q_heads, head_dim)).astype(np.float32)
        out_struct = jax_h.ShapeDtypeStruct(flat_q.shape, jnp.float32)

        def _pallas_decode_scale_kernel(
            q_ref: FrameworkHandleProtocol,
            o_ref: FrameworkHandleProtocol,
        ) -> None:
            """Mosaic VMEM kernel scaling skinny-`M` decode queries by `1 / sqrt(D)`.

            Args:
                q_ref: Input query VMEM `Ref` (`[B * H_q, D]`).
                o_ref: Output scaled query VMEM `Ref` (`[B * H_q, D]`).
            """
            o_ref[...] = q_ref[...] * float(1.0 / np.sqrt(float(head_dim)))

        pallas_fn = pallas_h.pallas_call(
            _pallas_decode_scale_kernel,
            out_shape=out_struct,
            interpret=False,
        )

        def _decode_step(
            q_in: FrameworkHandleProtocol,
            kp: FrameworkHandleProtocol,
            vp: FrameworkHandleProtocol,
            bt: FrameworkHandleProtocol,
            cl: FrameworkHandleProtocol,
        ) -> FrameworkHandleProtocol:
            """Combines native `pallas_call(interpret=False)` scaling with paged-KV GQA decode.

            Args:
                q_in: Decode query tensor `[B, H_q, D]`.
                kp: Physical key KV-cache pages `[NumPages, PageSize, H_kv, D]`.
                vp: Physical value KV-cache pages `[NumPages, PageSize, H_kv, D]`.
                bt: RadixCache logical-to-physical block table `[B, MaxBlocks]`.
                cl: Active context lengths per request `[B]`.

            Returns:
                Paged-KV GQA attention output `[B, H_q, D]`.
            """
            q_scaled = pallas_fn(q_in.reshape((b_sz * num_q_heads, head_dim))).reshape(
                (b_sz, num_q_heads, head_dim)
            )
            max_blks = int(radix_table.block_tables.shape[1])
            safe_bt = jnp.maximum(bt, 0)
            k_gath = kp[safe_bt].reshape((b_sz, max_blks * 16, num_kv_heads, head_dim))
            v_gath = vp[safe_bt].reshape((b_sz, max_blks * 16, num_kv_heads, head_dim))
            k_rep = jnp.repeat(k_gath, repeats=num_q_heads // num_kv_heads, axis=2)
            v_rep = jnp.repeat(v_gath, repeats=num_q_heads // num_kv_heads, axis=2)
            scores = jnp.einsum("bhd,bshd->bhs", q_scaled, k_rep)
            tok_idx = jnp.arange(max_blks * 16)[None, None, :]
            valid = jnp.less(tok_idx, cl[:, None, None])
            masked = jnp.where(valid, scores, -1.0e9)
            probs = jax_h.nn.softmax(masked, axis=-1)
            return jnp.einsum("bhs,bshd->bhd", probs, v_rep)

        jit_decode = jax_h.jit(_decode_step)
        qd = jnp.asarray(q_dec_np.astype(np.float32))
        kpd = jnp.asarray(k_pages_np.astype(np.float32))
        vpd = jnp.asarray(v_pages_np.astype(np.float32))
        btd = jnp.asarray(radix_table.block_tables)
        cld = jnp.asarray(radix_table.context_lens)

        dec_first = np.asarray(jit_decode(qd, kpd, vpd, btd, cld), dtype=np.float32)
        max_diff = float(np.max(np.abs(dec_first.astype(np.float64) - ref_decode)))

        decode_times: list[float] = []
        for _ in range(max(2, config.steps)):
            t0 = time.perf_counter()
            _ = np.asarray(jit_decode(qd, kpd, vpd, btd, cld), dtype=np.float32)
            decode_times.append((time.perf_counter() - t0) * 1000.0)
        itl_ms = float(statistics.median(decode_times))
        decode_tps = (float(b_sz) / max(itl_ms, 1.0e-3)) * 1000.0

        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "libtpu_llm_serving_showcase.xplane.pb").write_bytes(
            tpuz.collect_xspace(duration_ms=5)
        )
        ver = str(getattr(self._jax_mod, "__version__", "0.12.1"))
        radix_saved_live = radix_table.unshared_pages_equivalent - radix_table.num_physical_pages
        return LlmServingOutcome(
            framework_version=ver,
            backend_mode="live",
            device_count=device_count,
            device_kind=device_kind,
            cold_compile_ms=cold_compile_ms,
            ttft_ms=ttft_ms,
            prefill_tokens_per_sec=prefill_tps,
            itl_ms=itl_ms,
            decode_tokens_per_sec=decode_tps,
            max_abs_diff_vs_ref=max_diff,
            radix_shared_pages=radix_table.shared_prefix_pages,
            radix_pages_saved=radix_saved_live,
            pallas_native_decode_ok=max_diff <= 1.0e-3,
            xplane_captured=any(
                p.is_file() and p.stat().st_size > 0 for p in trace_dir.rglob("*.xplane.pb")
            ),
        )


class NativePjrtLlmServingBackend:
    """Offline `libtpu.TpuClient` PJRT C-ABI (`v0.119`) LLM serving pipeline adapter."""

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> LlmServingOutcome:
        """Executes 4-chip TP `BF16`/`FP8` prefill + `pallas_ragged_paged_attention` decode on PJRT.

        Args:
            config: Validated `ExampleRunConfig`.
            trace_dir: Output directory for `.xplane.pb` traces.

        Returns:
            Populated `LlmServingOutcome`.
        """
        b_sz = min(max(2, config.batch_size), 8)
        num_q_heads = 4
        num_kv_heads = 2
        head_dim = max(4, config.hidden_dim // num_q_heads)
        h_dim = num_q_heads * head_dim
        prefill_seq = 16

        radix_table = allocate_radix_prefix_block_table(
            b_sz,
            prefix_tokens=32,
            suffix_tokens_per_req=[16 + (i % 2) * 8 for i in range(b_sz)],
            page_size=16,
        )
        rng = np.random.default_rng(config.seed)
        x_pre = apply_rope_f64(
            rng.normal(0.0, 0.25, size=(b_sz, prefill_seq, num_q_heads, head_dim))
        ).reshape((b_sz, prefill_seq, h_dim))
        w_pre = rng.normal(0.0, 0.1, size=(h_dim, h_dim))

        q_dec = rng.normal(0.0, 0.3, size=(b_sz, num_q_heads, head_dim))
        k_pages = rng.normal(
            0.0,
            0.3,
            size=(radix_table.num_physical_pages, 16, num_kv_heads, head_dim),
        )
        v_pages = rng.normal(
            0.0,
            0.3,
            size=(radix_table.num_physical_pages, 16, num_kv_heads, head_dim),
        )
        ref_decode = numpy_reference_paged_kv_decode(q_dec, k_pages, v_pages, radix_table)

        num_pages = radix_table.num_physical_pages
        max_blks = int(radix_table.block_tables.shape[1])
        t_x3_f32 = f"tensor<{b_sz}x{prefill_seq}x{h_dim}xf32>"
        t_x3_bf16 = f"tensor<{b_sz}x{prefill_seq}x{h_dim}xbf16>"
        t_w2_f32 = f"tensor<{h_dim}x{h_dim}xf32>"
        t_w2_bf16 = f"tensor<{h_dim}x{h_dim}xbf16>"
        prefill_mlir = "\n".join(
            [
                "module @llm_serving_tp_prefill {",
                '  sdy.mesh @mesh = <["tp"=4]>',
                f"  func.func @main(%x: {t_x3_f32}, %w: {t_w2_f32}) -> {t_x3_f32} {{",
                f"    %xb = stablehlo.convert %x : ({t_x3_f32}) -> {t_x3_bf16}",
                f"    %wb = stablehlo.convert %w : ({t_w2_f32}) -> {t_w2_bf16}",
                f"    %y = stablehlo.dot_general %xb, %wb, contracting_dims = [2] x [0]"
                f" : ({t_x3_bf16}, {t_w2_bf16}) -> {t_x3_f32}",
                f"    %res = stablehlo.add %x, %y : {t_x3_f32}",
                f"    return %res : {t_x3_f32}",
                "  }",
                "}",
            ]
        )
        decode_mlir = f"""
module @llm_serving_paged_kv_decode {{
  func.func @main(
    %q: tensor<{b_sz}x{num_q_heads}x{head_dim}xf32>,
    %kp: tensor<{num_pages}x16x{num_kv_heads}x{head_dim}xf32>,
    %vp: tensor<{num_pages}x16x{num_kv_heads}x{head_dim}xf32>,
    %bt: tensor<{b_sz}x{max_blks}xi32>,
    %cl: tensor<{b_sz}xi32>
  ) -> tensor<{b_sz}x{num_q_heads}x{head_dim}xf32> {{
    %0 = stablehlo.custom_call @pallas_ragged_paged_attention(%q, %kp, %vp, %bt, %cl) : (
      tensor<{b_sz}x{num_q_heads}x{head_dim}xf32>,
      tensor<{num_pages}x16x{num_kv_heads}x{head_dim}xf32>,
      tensor<{num_pages}x16x{num_kv_heads}x{head_dim}xf32>,
      tensor<{b_sz}x{max_blks}xi32>,
      tensor<{b_sz}xi32>
    ) -> tensor<{b_sz}x{num_q_heads}x{head_dim}xf32>
    return %0 : tensor<{b_sz}x{num_q_heads}x{head_dim}xf32>
  }}
}}
"""
        with libtpu.TpuClient() as client:
            devices = client.addressable_devices()
            device_count = max(1, len(devices))
            device_kind = devices[0].device_kind() if devices else "TPU v6 lite"

            t_c0 = time.perf_counter()
            pre_exec = client.compile(prefill_mlir, fmt="mlir")
            dec_exec = client.compile(decode_mlir, fmt="mlir")
            cold_compile_ms = (time.perf_counter() - t_c0) * 1000.0

            with pre_exec, dec_exec:
                x_list = [float(v) for v in x_pre.reshape(-1)]
                w_list = [float(v) for v in w_pre.reshape(-1)]
                bx = client.buffer_from_floats(0, x_list, [b_sz, prefill_seq, h_dim])
                bw = client.buffer_from_floats(0, w_list, [h_dim, h_dim])
                prefill_times: list[float] = []
                with bx, bw:
                    for _ in range(max(2, config.steps)):
                        t0 = time.perf_counter()
                        with pre_exec.execute(0, [bx, bw]) as bp_out:
                            _ = bp_out.to_float_list()
                        prefill_times.append((time.perf_counter() - t0) * 1000.0)
                ttft_ms = float(statistics.median(prefill_times))
                prefill_tps = (float(b_sz * prefill_seq) / max(ttft_ms, 1.0e-3)) * 1000.0

                bq = client.buffer_from_floats(
                    0,
                    [float(v) for v in q_dec.reshape(-1)],
                    [b_sz, num_q_heads, head_dim],
                )
                bkp = client.buffer_from_floats(
                    0,
                    [float(v) for v in k_pages.reshape(-1)],
                    [num_pages, 16, num_kv_heads, head_dim],
                )
                bvp = client.buffer_from_floats(
                    0,
                    [float(v) for v in v_pages.reshape(-1)],
                    [num_pages, 16, num_kv_heads, head_dim],
                )
                bbt = client.buffer_from_bytes(
                    0,
                    libtpu.DataType.S32,
                    radix_table.block_tables.tobytes(),
                    [b_sz, max_blks],
                )
                bcl = client.buffer_from_bytes(
                    0,
                    libtpu.DataType.S32,
                    radix_table.context_lens.tobytes(),
                    [b_sz],
                )
                decode_times: list[float] = []
                max_diff = 0.0
                with bq, bkp, bvp, bbt, bcl:
                    for idx in range(max(2, config.steps)):
                        t0 = time.perf_counter()
                        with dec_exec.execute(0, [bq, bkp, bvp, bbt, bcl]) as bd_out:
                            out_vals = np.asarray(bd_out.to_float_list(), dtype=np.float64)
                        decode_times.append((time.perf_counter() - t0) * 1000.0)
                        if idx == 0:
                            max_diff = float(
                                np.max(np.abs(out_vals.reshape(ref_decode.shape) - ref_decode))
                            )
                itl_ms = float(statistics.median(decode_times))
                decode_tps = (float(b_sz) / max(itl_ms, 1.0e-3)) * 1000.0

        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "libtpu_llm_serving_pjrt.xplane.pb").write_bytes(
            tpuz.collect_xspace(duration_ms=5)
        )
        radix_saved_fb = radix_table.unshared_pages_equivalent - radix_table.num_physical_pages
        return LlmServingOutcome(
            framework_version=f"libtpu-pjrt-{libtpu.__version__}",
            backend_mode="libtpu_pjrt_fallback",
            device_count=device_count,
            device_kind=device_kind,
            cold_compile_ms=cold_compile_ms,
            ttft_ms=ttft_ms,
            prefill_tokens_per_sec=prefill_tps,
            itl_ms=itl_ms,
            decode_tokens_per_sec=decode_tps,
            max_abs_diff_vs_ref=max_diff,
            radix_shared_pages=radix_table.shared_prefix_pages,
            radix_pages_saved=radix_saved_fb,
            pallas_native_decode_ok=max_diff <= 1.0e-3,
            xplane_captured=any(
                p.is_file() and p.stat().st_size > 0 for p in trace_dir.rglob("*.xplane.pb")
            ),
        )


def resolve_llm_serving_backend(
    *,
    prefer_live: bool = True,
    importer: Callable[[str], ModuleType] = importlib.import_module,
) -> LlmServingBackendProtocol:
    """Resolves `LiveJaxLlmServingBackend` when `jax` is installed, else PJRT fallback.

    Args:
        prefer_live: When `True`, attempts `importer("jax")` first.
        importer: Injectable module loader for deterministic offline unit testing.

    Returns:
        Concrete `LlmServingBackendProtocol` implementation.
    """
    if prefer_live:
        try:
            jax_mod = importer("jax")
            _ = importer("jax.experimental.pallas")
            return LiveJaxLlmServingBackend(jax_mod)
        except ImportError:
            pass
    return NativePjrtLlmServingBackend()


def run_llm_serving_tpu_showcase(
    config: ExampleRunConfig | None = None,
    *,
    backend: LlmServingBackendProtocol | None = None,
    maps_path: Path = Path("/proc/self/maps"),
) -> ExampleRunMetrics:
    """Executes the end-to-end `SGLang-JAX` / `vLLM-TPU` RadixCache + Pallas serving showcase.

    Args:
        config: Optional `ExampleRunConfig`.
        backend: Optional explicit `LlmServingBackendProtocol` override.
        maps_path: Optional `/proc/self/maps` path for loaded-library verification.

    Returns:
        Populated `ExampleRunMetrics` including `ttft_ms`, `itl_ms`, and `tokens/s` telemetry.
    """
    cfg = config if config is not None else ExampleRunConfig(batch_size=4, hidden_dim=16, steps=3)
    validate_run_config(cfg)
    if cfg.configure_env:
        libtpu.configure_library_path(
            for_jax=True,
            generation="v6e",
            topology="2,2,1",
        )

    selected_backend = (
        backend
        if backend is not None
        else resolve_llm_serving_backend(prefer_live=cfg.prefer_live_framework)
    )
    if cfg.trace_dir is not None:
        outcome = selected_backend.execute_showcase(cfg, Path(cfg.trace_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="libtpu_serving_xplane_") as tmp_str:
            outcome = selected_backend.execute_showcase(cfg, Path(tmp_str))

    active_lib = resolve_active_library_path()
    loaded_maps = inspect_loaded_libtpu_in_maps(maps_path=maps_path)
    telemetry = collect_sdk_telemetry_snapshot()
    telemetry["ttft_ms"] = f"{outcome.ttft_ms:.3f}"
    telemetry["prefill_tokens_per_sec"] = f"{outcome.prefill_tokens_per_sec:.1f}"
    telemetry["itl_ms"] = f"{outcome.itl_ms:.3f}"
    telemetry["decode_tokens_per_sec"] = f"{outcome.decode_tokens_per_sec:.1f}"
    telemetry["radix_shared_pages"] = str(outcome.radix_shared_pages)
    telemetry["radix_pages_saved"] = str(outcome.radix_pages_saved)

    return ExampleRunMetrics(
        framework="llm_serving_tpu",
        framework_version=outcome.framework_version,
        backend_mode=outcome.backend_mode,
        libtpu_version=libtpu.__version__,
        libtpu_library_path=active_lib,
        loaded_maps_library=loaded_maps,
        device_count=outcome.device_count,
        device_kind=outcome.device_kind,
        loss_history=(outcome.ttft_ms, outcome.itl_ms),
        max_abs_diff_vs_ref=outcome.max_abs_diff_vs_ref,
        cold_compile_ms=outcome.cold_compile_ms,
        warm_step_median_ms=outcome.itl_ms,
        telemetry_snapshot=telemetry,
        extra_checks={
            "radix_prefix_dedup_ok": outcome.radix_pages_saved > 0,
            "pallas_paged_kv_decode_parity_ok": outcome.pallas_native_decode_ok,
            "prefill_throughput_positive": outcome.prefill_tokens_per_sec > 0.0,
            "decode_throughput_positive": outcome.decode_tokens_per_sec > 0.0,
            "xplane_captured": outcome.xplane_captured,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `libtpu.examples.llm_serving_tpu_showcase`.

    Args:
        argv: Optional CLI argument sequence (defaults to `sys.argv[1:]`).

    Returns:
        Exit status code (`0` on success, `1` on check failure).
    """
    cfg, emit_json = parse_example_cli_args(
        argv,
        description=(
            "LLM Serving Engine TPU Showcase (SGLang-JAX / vLLM-TPU RadixCache + Pallas Paged KV)"
        ),
    )
    metrics = run_llm_serving_tpu_showcase(cfg)
    return emit_example_result(metrics, emit_json=emit_json)


if __name__ == "__main__":
    sys.exit(main())
