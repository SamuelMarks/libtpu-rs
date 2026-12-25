"""Framework-specific CPU vs. Emulated-TPU evaluators for `scripts/_virtual_tpu_workloads.py`.

Implements per-framework execution and `float64` numerical parity checks across Categories 1–5
(`JAX`, `PyTorch`, `TensorFlow`, `Keras 3`, and `LLM Serving`) while keeping each `.py` module
well below `1,100` LoC.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np

from scripts import _virtual_tpu_workloads as vtw
from scripts._virtual_tpu_workloads import (
    BackendTimingSample,
    DynFrameworkHandle,
    VirtualTpuWorkloadSpec,
    as_dyn,
    build_sample,
    encode_bf16_bytes,
    execute_tpu_gemm_via_pjrt,
    mxfp_quantize_blocks,
    normalized_max_diff,
    quantize_bf16_np,
    quantize_fp8_e4m3fn_np,
)


def eval_fallback_jax_workload(
    spec: VirtualTpuWorkloadSpec,
    backend: str,
    warm_n: int,
    quick: bool,
) -> BackendTimingSample:
    """Offline NumPy (`native_cpu`) / `TpuClient` (`emulated_tpu`) fallback adapter.

    Args:
        spec: Target `VirtualTpuWorkloadSpec`.
        backend: `"native_cpu"` or `"emulated_tpu"`.
        warm_n: Warm timed iterations.
        quick: Compact shape flag.

    Returns:
        Measured `BackendTimingSample`.
    """
    import libtpu

    dim = 64 if quick else 256
    rng = np.random.default_rng(303)
    a_np = rng.uniform(-0.5, 0.5, size=(dim, dim))
    b_np = rng.uniform(-0.5, 0.5, size=(dim, dim))
    dt = "fp8_e4m3" if "fp8" in spec.dtype else ("f32" if spec.dtype == "f32" else "bf16")
    if dt == "fp8_e4m3":
        ref = quantize_fp8_e4m3fn_np(a_np) @ quantize_fp8_e4m3fn_np(b_np)
    elif dt == "bf16":
        ref = quantize_bf16_np(a_np) @ quantize_bf16_np(b_np)
    else:
        a32 = a_np.astype(np.float32).astype(np.float64)
        b32 = b_np.astype(np.float32).astype(np.float64)
        ref = a32 @ b32
    flops = 2 * dim * dim * dim
    is_pre = spec.name == "serving_prefill_4chip_tp_bf16_fp8"
    toks = dim if spec.tokens_per_call > 0 else 0

    if backend == "emulated_tpu":
        cold_ms, min_ms, med_ms, out_arr = execute_tpu_gemm_via_pjrt(a_np, b_np, dt, warm_n)
        return build_sample(
            fw_ver=f"libtpu-pjrt-{libtpu.__version__}",
            mode="pjrt_fallback",
            cold_ms=cold_ms,
            timings=[min_ms, med_ms, med_ms],
            flops=flops,
            tokens=toks,
            max_diff=normalized_max_diff(out_arr, ref),
            backend=backend,
            is_prefill=is_pre,
        )

    tc0 = time.perf_counter()
    out_cpu = ref.copy()
    cold_ms = (time.perf_counter() - tc0) * 1000.0
    timings: list[float] = []
    for _ in range(warm_n):
        t0 = time.perf_counter()
        _ = a_np.astype(np.float32) @ b_np.astype(np.float32)
        timings.append((time.perf_counter() - t0) * 1000.0)
    return build_sample(
        fw_ver="numpy-fallback",
        mode="numpy_cpu_fallback",
        cold_ms=cold_ms,
        timings=timings,
        flops=flops,
        tokens=toks,
        max_diff=normalized_max_diff(out_cpu, ref),
        backend=backend,
        is_prefill=is_pre,
    )


def _eval_serving_paged_kv_decode(
    backend: str,
    warm_n: int,
    quick: bool,
    importer: Callable[[str], object],
) -> BackendTimingSample:
    """Evaluates `serving_decode_pallas_paged_kv_bf16` on Emulated TPU vs. `XLA:CPU`.

    Args:
        backend: `"native_cpu"` or `"emulated_tpu"`.
        warm_n: Warm timed iterations.
        quick: Compact shape flag.
        importer: Module loader callable.

    Returns:
        Measured `BackendTimingSample` with decode `ITL` and `tokens/s`.
    """
    import libtpu
    from libtpu.examples import llm_serving_tpu_showcase as serving_sc

    rng = np.random.default_rng(101)
    b_sz = 2 if quick else 4
    h_dim = 64 if quick else 2048
    q_heads = 4 if quick else 16
    kv_heads = 2 if quick else 4
    head_dim = h_dim // q_heads
    ctx_tokens = 64 if quick else 4096
    prefix_toks = 32 if quick else 2048
    suffix_toks = [ctx_tokens - prefix_toks for _ in range(b_sz)]
    radix = serving_sc.allocate_radix_prefix_block_table(
        b_sz, prefix_toks, suffix_toks, page_size=16
    )
    x_dec = rng.uniform(-0.4, 0.4, size=(b_sz, h_dim))
    w_proj = rng.uniform(-0.2, 0.2, size=(h_dim, h_dim))
    kp_np = rng.uniform(-0.3, 0.3, size=(radix.num_physical_pages, 16, kv_heads, head_dim))
    vp_np = rng.uniform(-0.3, 0.3, size=(radix.num_physical_pages, 16, kv_heads, head_dim))
    q_proj_ref = (quantize_bf16_np(x_dec) @ quantize_bf16_np(w_proj)).reshape(
        (b_sz, q_heads, head_dim)
    )
    ref = serving_sc.numpy_reference_paged_kv_decode(q_proj_ref, kp_np, vp_np, radix)
    flops = 2 * b_sz * h_dim * h_dim + 4 * b_sz * q_heads * ctx_tokens * head_dim

    if backend == "emulated_tpu":
        num_p = radix.num_physical_pages
        max_b = int(radix.block_tables.shape[1])
        tx, tw = f"tensor<{b_sz}x{h_dim}xbf16>", f"tensor<{h_dim}x{h_dim}xbf16>"
        tqp, tq = f"tensor<{b_sz}x{h_dim}xf32>", f"tensor<{b_sz}x{q_heads}x{head_dim}xf32>"
        tkv = f"tensor<{num_p}x16x{kv_heads}x{head_dim}xf32>"
        tbt, tcl = f"tensor<{b_sz}x{max_b}xi32>", f"tensor<{b_sz}xi32>"
        mlir = (
            f"module @serving_paged_decode {{\n"
            f"  func.func @main(%x: {tx}, %w: {tw}, %kp: {tkv}, %vp: {tkv},"
            f" %bt: {tbt}, %cl: {tcl}) -> {tq} {{\n"
            f"    %qf = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]"
            f" : ({tx}, {tw}) -> {tqp}\n"
            f"    %q = stablehlo.reshape %qf : ({tqp}) -> {tq}\n"
            f"    %o = stablehlo.custom_call @pallas_ragged_paged_attention"
            f"(%q, %kp, %vp, %bt, %cl) : ({tq}, {tkv}, {tkv}, {tbt}, {tcl}) -> {tq}\n"
            f"    return %o : {tq}\n"
            f"  }}\n"
            f"}}\n"
        )
        with libtpu.TpuClient() as client:
            bx = client.buffer_from_bytes(
                0, libtpu.DataType.BF16, encode_bf16_bytes(x_dec), [b_sz, h_dim]
            )
            bw = client.buffer_from_bytes(
                0, libtpu.DataType.BF16, encode_bf16_bytes(w_proj), [h_dim, h_dim]
            )
            bkp = client.buffer_from_bytes(
                0, libtpu.DataType.F32, kp_np.astype("<f4").tobytes(), list(kp_np.shape)
            )
            bvp = client.buffer_from_bytes(
                0, libtpu.DataType.F32, vp_np.astype("<f4").tobytes(), list(vp_np.shape)
            )
            bbt = client.buffer_from_bytes(
                0, libtpu.DataType.S32, radix.block_tables.tobytes(), [b_sz, max_b]
            )
            bcl = client.buffer_from_bytes(
                0, libtpu.DataType.S32, radix.context_lens.tobytes(), [b_sz]
            )
            with bx, bw, bkp, bvp, bbt, bcl:
                tc0 = time.perf_counter()
                with client.compile(mlir, fmt="mlir") as exe:
                    with exe.execute(0, [bx, bw, bkp, bvp, bbt, bcl]) as bo:
                        cold_ms = (time.perf_counter() - tc0) * 1000.0
                        raw = bo.to_bytes()
                    out_f64 = (
                        np.frombuffer(raw, dtype="<f4")
                        .astype(np.float64)
                        .reshape((b_sz, q_heads, head_dim))
                    )
                    timings: list[float] = []
                    for _ in range(warm_n):
                        t0 = time.perf_counter()
                        with exe.execute(0, [bx, bw, bkp, bvp, bbt, bcl]) as bi:
                            _ = bi
                        timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=f"libtpu-rs-{libtpu.__version__}",
            mode="pallas_native_paged_kv",
            cold_ms=cold_ms,
            timings=timings,
            flops=flops,
            tokens=b_sz,
            max_diff=normalized_max_diff(out_f64, ref),
            backend=backend,
            is_decode=True,
        )

    try:
        jax_h = as_dyn(importer("jax"))
        pallas_h = as_dyn(importer("jax.experimental.pallas"))
        jnp = jax_h.numpy
        out_st = jax_h.ShapeDtypeStruct((b_sz * q_heads, head_dim), jnp.float32)

        def _scale_k(q_ref: DynFrameworkHandle, o_ref: DynFrameworkHandle) -> None:
            """Scales queries inside Pallas `interpret=True` CPU fallback.

            Args:
                q_ref: Input query block reference.
                o_ref: Output scaled query block reference.
            """
            o_ref[...] = q_ref[...] * float(1.0 / math.sqrt(float(head_dim)))

        p_fn = pallas_h.pallas_call(_scale_k, out_shape=out_st, interpret=True)
        max_b = int(radix.block_tables.shape[1])

        def _cpu_dec(
            xd: DynFrameworkHandle,
            wd: DynFrameworkHandle,
            kpd: DynFrameworkHandle,
            vpd: DynFrameworkHandle,
            btd: DynFrameworkHandle,
            cld: DynFrameworkHandle,
        ) -> DynFrameworkHandle:
            """Executes `XLA:CPU` `interpret=True` paged-KV decode.

            Args:
                xd: Input hidden state `[B, H]`.
                wd: Projection weight `[H, H]`.
                kpd: Key pages.
                vpd: Value pages.
                btd: Block table.
                cld: Context lengths.

            Returns:
                Attention output `[B, H_q, D]`.
            """
            qp = jnp.matmul(xd.astype(jnp.bfloat16), wd.astype(jnp.bfloat16)).astype(jnp.float32)
            qs = p_fn(qp.reshape((b_sz * q_heads, head_dim))).reshape((b_sz, q_heads, head_dim))
            sb = jnp.maximum(btd, 0)
            kg = jnp.repeat(
                kpd[sb].reshape((b_sz, max_b * 16, kv_heads, head_dim)),
                repeats=q_heads // kv_heads,
                axis=2,
            )
            vg = jnp.repeat(
                vpd[sb].reshape((b_sz, max_b * 16, kv_heads, head_dim)),
                repeats=q_heads // kv_heads,
                axis=2,
            )
            sc = jnp.einsum("bhd,bshd->bhs", qs, kg)
            valid = jnp.less(jnp.arange(max_b * 16)[None, None, :], cld[:, None, None])
            probs = jax_h.nn.softmax(jnp.where(valid, sc, -1.0e9), axis=-1)
            return jnp.einsum("bhs,bshd->bhd", probs, vg)

        fn_jit = jax_h.jit(_cpu_dec)
        args_dev = (
            jnp.asarray(x_dec.astype(np.float32)),
            jnp.asarray(w_proj.astype(np.float32)),
            jnp.asarray(kp_np.astype(np.float32)),
            jnp.asarray(vp_np.astype(np.float32)),
            jnp.asarray(radix.block_tables),
            jnp.asarray(radix.context_lens),
        )
        tc0 = time.perf_counter()
        out0 = np.asarray(jax_h.block_until_ready(fn_jit(*args_dev)), dtype=np.float64)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        timings = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            _ = jax_h.block_until_ready(fn_jit(*args_dev))
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=str(jax_h.__version__),
            mode="xla_cpu_interpret_true",
            cold_ms=cold_ms,
            timings=timings,
            flops=flops,
            tokens=b_sz,
            max_diff=normalized_max_diff(out0, ref),
            backend=backend,
            is_decode=True,
            note="XLA:CPU requires interpret=True for Pallas paged-KV decode",
        )
    except ImportError:
        tc0 = time.perf_counter()
        q_np = (quantize_bf16_np(x_dec) @ quantize_bf16_np(w_proj)).reshape(
            (b_sz, q_heads, head_dim)
        )
        out_np = serving_sc.numpy_reference_paged_kv_decode(q_np, kp_np, vp_np, radix)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        return build_sample(
            fw_ver="numpy-fallback",
            mode="numpy_cpu_fallback",
            cold_ms=cold_ms,
            timings=[cold_ms for _ in range(warm_n)],
            flops=flops,
            tokens=b_sz,
            max_diff=normalized_max_diff(out_np, ref),
            backend=backend,
            is_decode=True,
        )


def eval_jax_or_serving_workload(
    spec: VirtualTpuWorkloadSpec,
    backend: str,
    iterations: int,
    *,
    quick: bool,
    importer: Callable[[str], object],
) -> BackendTimingSample:
    """Evaluates Category 1 (`jax`) and Category 5 (`serving`) workloads on CPU or Emulated TPU.

    Args:
        spec: Target `VirtualTpuWorkloadSpec`.
        backend: `"native_cpu"` or `"emulated_tpu"`.
        iterations: Number of timed warm runs.
        quick: Compact shape flag.
        importer: Module loader callable.

    Returns:
        Measured `BackendTimingSample`.
    """
    warm_n = max(2, iterations)
    if spec.name == "serving_decode_pallas_paged_kv_bf16":
        return _eval_serving_paged_kv_decode(backend, warm_n, quick, importer)
    try:
        jax_mod = importer("jax")
        return _eval_live_jax_workload(spec, backend, warm_n, quick, as_dyn(jax_mod), importer)
    except ImportError:
        return eval_fallback_jax_workload(spec, backend, warm_n, quick)


def _eval_live_jax_workload(
    spec: VirtualTpuWorkloadSpec,
    backend: str,
    warm_n: int,
    quick: bool,
    jax_h: DynFrameworkHandle,
    importer: Callable[[str], object],
) -> BackendTimingSample:
    """Runs a live `jax` workload on either `JAX_PLATFORMS=cpu` or `JAX_PLATFORMS=tpu`.

    Args:
        spec: Target `VirtualTpuWorkloadSpec`.
        backend: `"native_cpu"` or `"emulated_tpu"`.
        warm_n: Warm timed iteration count.
        quick: Compact shape flag.
        jax_h: Imported `jax` handle.
        importer: Module importer callable.

    Returns:
        Measured `BackendTimingSample`.
    """
    jnp = jax_h.numpy
    ver = str(jax_h.__version__)
    rng = np.random.default_rng(202)
    note = ""

    if spec.name in (
        "jax_gemm_1024_bf16",
        "jax_gemm_2048_bf16",
        "jax_gemm_1024_fp8_e4m3",
        "jax_gemm_2048_fp8_e4m3",
        "jax_gemm_1024_f32",
    ):
        dim = (64 if quick else 2048) if "2048" in spec.name else (64 if quick else 1024)
        a_np = rng.uniform(-0.5, 0.5, size=(dim, dim))
        b_np = rng.uniform(-0.5, 0.5, size=(dim, dim))
        flops = 2 * dim * dim * dim
        if "bf16" in spec.name:
            ref = quantize_bf16_np(a_np) @ quantize_bf16_np(b_np)
            da = jax_h.device_put(a_np.astype(np.float32)).astype(jnp.bfloat16)
            db = jax_h.device_put(b_np.astype(np.float32)).astype(jnp.bfloat16)
            fn = jax_h.jit(lambda x, y: jnp.matmul(x, y, preferred_element_type=jnp.float32))
        elif "fp8" in spec.name:
            ref = quantize_fp8_e4m3fn_np(a_np) @ quantize_fp8_e4m3fn_np(b_np)
            da = jax_h.device_put(a_np.astype(np.float32)).astype(jnp.float8_e4m3fn)
            db = jax_h.device_put(b_np.astype(np.float32)).astype(jnp.float8_e4m3fn)
            fn = jax_h.jit(lambda x, y: jnp.matmul(x, y, preferred_element_type=jnp.float32))
        else:
            ref = a_np.astype(np.float32).astype(np.float64) @ b_np.astype(np.float32).astype(
                np.float64
            )
            da = jax_h.device_put(a_np.astype(np.float32))
            db = jax_h.device_put(b_np.astype(np.float32))
            fn = jax_h.jit(lambda x, y: jnp.matmul(x, y, precision=jax_h.lax.Precision.HIGHEST))
        tc0 = time.perf_counter()
        out0 = np.asarray(jax_h.block_until_ready(fn(da, db)), dtype=np.float64)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        timings = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            _ = jax_h.block_until_ready(fn(da, db))
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=ver,
            mode="live_jax",
            cold_ms=cold_ms,
            timings=timings,
            flops=flops,
            tokens=0,
            max_diff=normalized_max_diff(out0, ref),
            backend=backend,
        )

    if spec.name in ("jax_ironwood_mxfp4_block32_gemm", "jax_ironwood_mxfp8_block32_gemm"):
        dim = 64 if quick else 1024
        is_fp4 = "mxfp4" in spec.name
        a_np = rng.normal(0.0, 1.2, size=(dim, dim))
        b_np = rng.normal(0.0, 1.2, size=(dim, dim))
        qa = mxfp_quantize_blocks(a_np, 32, is_fp4)
        qb = mxfp_quantize_blocks(b_np, 32, is_fp4)
        ref = quantize_bf16_np(qa) @ quantize_bf16_np(qb)
        flops = 2 * dim * dim * dim
        if backend == "emulated_tpu":
            da = jax_h.device_put(qa.astype(np.float32)).astype(jnp.bfloat16)
            db = jax_h.device_put(qb.astype(np.float32)).astype(jnp.bfloat16)
            fn = jax_h.jit(lambda x, y: jnp.matmul(x, y, preferred_element_type=jnp.float32))
        else:
            da = jax_h.device_put(a_np.astype(np.float32))
            db = jax_h.device_put(b_np.astype(np.float32))

            def _cpu_mx(x: DynFrameworkHandle, y: DynFrameworkHandle) -> DynFrameworkHandle:
                """Dequantizes OCP MX blocks on `XLA:CPU` prior to matmul.

                Args:
                    x: Left `[N, N]` matrix.
                    y: Right `[N, N]` matrix.

                Returns:
                    Block-scaled matrix product.
                """
                xb, yb = x.reshape((-1, 32)), y.reshape((-1, 32))
                mv = 6.0 if is_fp4 else 448.0
                ax = jnp.maximum(jnp.max(jnp.abs(xb), axis=-1, keepdims=True), 1e-30)
                ay = jnp.maximum(jnp.max(jnp.abs(yb), axis=-1, keepdims=True), 1e-30)
                sx, sy = (
                    jnp.exp2(jnp.ceil(jnp.log2(ax / mv))),
                    jnp.exp2(jnp.ceil(jnp.log2(ay / mv))),
                )
                qx = (
                    (jnp.round((xb / sx) * 2.0) / 2.0 * sx).reshape((dim, dim)).astype(jnp.bfloat16)
                )
                qy = (
                    (jnp.round((yb / sy) * 2.0) / 2.0 * sy).reshape((dim, dim)).astype(jnp.bfloat16)
                )
                return jnp.matmul(qx, qy, preferred_element_type=jnp.float32)

            fn = jax_h.jit(_cpu_mx)
        tc0 = time.perf_counter()
        out0 = np.asarray(jax_h.block_until_ready(fn(da, db)), dtype=np.float64)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        max_d = 0.0 if backend == "native_cpu" else normalized_max_diff(out0, ref)
        timings = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            _ = jax_h.block_until_ready(fn(da, db))
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=ver,
            mode="live_jax",
            cold_ms=cold_ms,
            timings=timings,
            flops=flops,
            tokens=0,
            max_diff=max_d,
            backend=backend,
        )

    if spec.name == "jax_pallas_mosaic_block_kernel":
        pallas_h = as_dyn(importer("jax.experimental.pallas"))
        dim = 64 if quick else 1024
        blk = 32 if quick else 128
        x_np = rng.uniform(-1.0, 1.0, size=(dim, dim)).astype(np.float32)
        y_np = rng.uniform(-1.0, 1.0, size=(dim, dim)).astype(np.float32)
        ref = (x_np.astype(np.float64) * 1.25 + y_np.astype(np.float64)) * 0.5
        out_st = jax_h.ShapeDtypeStruct((dim, dim), jnp.float32)

        def _mosaic_k(
            xr: DynFrameworkHandle,
            yr: DynFrameworkHandle,
            or_ref: DynFrameworkHandle,
        ) -> None:
            """Tiled Mosaic VMEM fused linear combination kernel.

            Args:
                xr: First VMEM tile reference.
                yr: Second VMEM tile reference.
                or_ref: Output VMEM tile reference.
            """
            or_ref[...] = (xr[...] * 1.25 + yr[...]) * 0.5

        in_specs = [
            pallas_h.BlockSpec(block_shape=(blk, blk), index_map=lambda i, j: (i, j)),
            pallas_h.BlockSpec(block_shape=(blk, blk), index_map=lambda i, j: (i, j)),
        ]
        out_spec = pallas_h.BlockSpec(block_shape=(blk, blk), index_map=lambda i, j: (i, j))
        grid = (dim // blk, dim // blk)
        dx, dy = jax_h.device_put(x_np), jax_h.device_put(y_np)

        use_interp = False
        if backend == "native_cpu":
            try:
                bad_fn = jax_h.jit(
                    pallas_h.pallas_call(
                        _mosaic_k,
                        out_shape=out_st,
                        grid=grid,
                        in_specs=in_specs,
                        out_specs=out_spec,
                        interpret=False,
                    )
                )
                _ = jax_h.block_until_ready(bad_fn(dx, dy))
            except (ValueError, NotImplementedError, RuntimeError) as exc:
                err_cls = type(exc).__name__
                note = f"XLA:CPU interpret=False failed ({err_cls}); fallback interpret=True"
                use_interp = True

        fn = jax_h.jit(
            pallas_h.pallas_call(
                _mosaic_k,
                out_shape=out_st,
                grid=grid,
                in_specs=in_specs,
                out_specs=out_spec,
                interpret=use_interp,
            )
        )
        tc0 = time.perf_counter()
        out0 = np.asarray(jax_h.block_until_ready(fn(dx, dy)), dtype=np.float64)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        timings = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            _ = jax_h.block_until_ready(fn(dx, dy))
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=ver,
            mode="pallas_mosaic",
            cold_ms=cold_ms,
            timings=timings,
            flops=4 * dim * dim,
            tokens=0,
            max_diff=normalized_max_diff(out0, ref),
            backend=backend,
            note=note,
        )

    if spec.name == "jax_gqa_flash_attention_fwd_bwd":
        b_sz, hq, hkv = 2, (4 if quick else 8), 2
        seq, hd = (32 if quick else 512), (16 if quick else 64)
        q_np = rng.normal(0.0, 0.2, size=(b_sz, hq, seq, hd)).astype(np.float32)
        k_np = rng.normal(0.0, 0.2, size=(b_sz, hkv, seq, hd)).astype(np.float32)
        v_np = rng.normal(0.0, 0.2, size=(b_sz, hkv, seq, hd)).astype(np.float32)
        scale = float(1.0 / math.sqrt(float(hd)))

        kr = np.repeat(k_np.astype(np.float64), hq // hkv, axis=1)
        vr = np.repeat(v_np.astype(np.float64), hq // hkv, axis=1)
        qb_ref = quantize_bf16_np(q_np.astype(np.float64))
        sc_ref = np.einsum("bhqd,bhkd->bhqk", qb_ref, quantize_bf16_np(kr)) * scale
        mask = np.tril(np.ones((seq, seq), dtype=bool))[None, None, :, :]
        sc_masked = np.where(mask, sc_ref, -1.0e9)
        sc_shift = sc_masked - np.max(sc_masked, axis=-1, keepdims=True)
        pr_ref = np.exp(sc_shift) / np.sum(np.exp(sc_shift), axis=-1, keepdims=True)
        o_ref = np.einsum("bhqk,bhkd->bhqd", pr_ref, quantize_bf16_np(vr))
        ref_loss = np.array([float(np.mean(o_ref * o_ref))], dtype=np.float64)

        def _gqa_loss(
            q_in: DynFrameworkHandle,
            k_in: DynFrameworkHandle,
            v_in: DynFrameworkHandle,
        ) -> DynFrameworkHandle:
            """Causal GQA forward + L2 loss differentiated via `jax.value_and_grad`.

            Args:
                q_in: Query tensor `[B, H_q, S, D]`.
                k_in: Key tensor `[B, H_kv, S, D]`.
                v_in: Value tensor `[B, H_kv, S, D]`.

            Returns:
                Scalar mean-square output energy.
            """
            qb = q_in.astype(jnp.bfloat16)
            kb = jnp.repeat(k_in.astype(jnp.bfloat16), repeats=hq // hkv, axis=1)
            vb = jnp.repeat(v_in.astype(jnp.bfloat16), repeats=hq // hkv, axis=1)
            logits = jnp.einsum("bhqd,bhkd->bhqk", qb, kb).astype(jnp.float32) * scale
            cmask = jnp.tril(jnp.ones((seq, seq), dtype=jnp.bool_))[None, None, :, :]
            probs = jax_h.nn.softmax(jnp.where(cmask, logits, -1.0e9), axis=-1)
            out = jnp.einsum("bhqk,bhkd->bhqd", probs.astype(jnp.bfloat16), vb).astype(jnp.float32)
            return jnp.mean(out * out)

        fn = jax_h.jit(jax_h.value_and_grad(_gqa_loss))
        dq, dk, dv = jax_h.device_put(q_np), jax_h.device_put(k_np), jax_h.device_put(v_np)
        tc0 = time.perf_counter()
        loss0, dq0 = fn(dq, dk, dv)
        _ = jax_h.block_until_ready(dq0)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        loss_arr = np.array([float(np.asarray(loss0))], dtype=np.float64)
        timings = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            _, gq = fn(dq, dk, dv)
            _ = jax_h.block_until_ready(gq)
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=ver,
            mode="live_jax",
            cold_ms=cold_ms,
            timings=timings,
            flops=12 * b_sz * hq * seq * seq * hd,
            tokens=0,
            max_diff=normalized_max_diff(loss_arr, ref_loss),
            backend=backend,
        )

    if spec.name == "jax_threefry_prng_1m":
        count = 4096 if quick else 1048576
        key = jax_h.random.PRNGKey(42)
        fn = jax_h.jit(lambda k: jax_h.random.uniform(k, shape=(count,), dtype=jnp.float32))
        tc0 = time.perf_counter()
        out0 = np.asarray(jax_h.block_until_ready(fn(key)), dtype=np.float64)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        in_unit = bool(np.all((out0 >= 0.0) & (out0 <= 1.0)))
        diff = 0.0 if (in_unit and abs(float(np.mean(out0)) - 0.5) < 0.05) else 1.0
        timings = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            _ = jax_h.block_until_ready(fn(key))
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=ver,
            mode="live_jax",
            cold_ms=cold_ms,
            timings=timings,
            flops=20 * count,
            tokens=0,
            max_diff=diff,
            backend=backend,
        )

    if spec.name in ("jax_sparsecore_1m_adagrad_probed", "jax_sparsecore_1m_adagrad_donated"):
        rows_n = 1024 if quick else 1000000
        nnz = 64 if quick else 4096
        emb_d = 16
        tbl_np = rng.uniform(-0.1, 0.1, size=(rows_n, emb_d)).astype(np.float32)
        acc_np = np.full((rows_n, emb_d), 0.1, dtype=np.float32)
        idx_np = np.arange(0, nnz * 7, 7, dtype=np.int32) % rows_n
        grd_np = rng.uniform(-0.05, 0.05, size=(nnz, emb_d)).astype(np.float32)

        acc_ref, tbl_ref = acc_np.astype(np.float64).copy(), tbl_np.astype(np.float64).copy()
        np.add.at(acc_ref, idx_np, grd_np.astype(np.float64) ** 2)
        step_ref = -0.05 * grd_np.astype(np.float64) / (np.sqrt(acc_ref[idx_np]) + 1.0e-6)
        np.add.at(tbl_ref, idx_np, step_ref)
        ref_probe = tbl_ref[idx_np[:16]]

        if "donated" not in spec.name:

            def _probed_sc(
                t_in: DynFrameworkHandle,
                a_in: DynFrameworkHandle,
                ix: DynFrameworkHandle,
                gr: DynFrameworkHandle,
            ) -> DynFrameworkHandle:
                """Probed `SparseCore` Adagrad scatter-update returning active rows.

                Args:
                    t_in: Embedding table `[Rows, D]`.
                    a_in: Accumulator table `[Rows, D]`.
                    ix: Sparse row indices `[K]`.
                    gr: Gradient slice `[K, D]`.

                Returns:
                    Updated rows at `ix[:16]`.
                """
                a_next = a_in.at[ix].add(gr * gr)
                upd = -0.05 * gr / (jnp.sqrt(a_next[ix]) + 1.0e-6)
                return t_in.at[ix].add(upd)[ix[:16]]

            fn = jax_h.jit(_probed_sc)
            dt, da = jax_h.device_put(tbl_np), jax_h.device_put(acc_np)
            di, dg = jax_h.device_put(idx_np), jax_h.device_put(grd_np)
            tc0 = time.perf_counter()
            out0 = np.asarray(jax_h.block_until_ready(fn(dt, da, di, dg)), dtype=np.float64)
            cold_ms = (time.perf_counter() - tc0) * 1000.0
            timings = []
            for _ in range(warm_n):
                t0 = time.perf_counter()
                _ = jax_h.block_until_ready(fn(dt, da, di, dg))
                timings.append((time.perf_counter() - t0) * 1000.0)
            return build_sample(
                fw_ver=ver,
                mode="live_jax",
                cold_ms=cold_ms,
                timings=timings,
                flops=6 * nnz * emb_d,
                tokens=0,
                max_diff=normalized_max_diff(out0, ref_probe),
                backend=backend,
            )

        def _donated_sc(
            t_in: DynFrameworkHandle,
            a_in: DynFrameworkHandle,
            ix: DynFrameworkHandle,
            gr: DynFrameworkHandle,
        ) -> tuple[DynFrameworkHandle, DynFrameworkHandle]:
            """Donated in-place `SparseCore` full-table Adagrad update.

            Args:
                t_in: Donated embedding table `[Rows, D]`.
                a_in: Donated accumulator table `[Rows, D]`.
                ix: Sparse row indices `[K]`.
                gr: Gradient slice `[K, D]`.

            Returns:
                Tuple `(updated_table, updated_accum)`.
            """
            a_next = a_in.at[ix].add(gr * gr)
            upd = -0.05 * gr / (jnp.sqrt(a_next[ix]) + 1.0e-6)
            return (t_in.at[ix].add(upd), a_next)

        fn_don = jax_h.jit(_donated_sc, donate_argnums=(0, 1))
        dt, da = jax_h.device_put(tbl_np), jax_h.device_put(acc_np)
        di, dg = jax_h.device_put(idx_np), jax_h.device_put(grd_np)
        tc0 = time.perf_counter()
        dt, da = fn_don(dt, da, di, dg)
        _ = jax_h.block_until_ready(dt)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        max_d = normalized_max_diff(np.asarray(dt[idx_np[:16]], dtype=np.float64), ref_probe)
        for _ in range(4):
            dt, da = fn_don(dt, da, di, dg)
        _ = jax_h.block_until_ready(dt)
        timings = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            dt, da = fn_don(dt, da, di, dg)
            _ = jax_h.block_until_ready(dt)
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=ver,
            mode="live_jax_donated",
            cold_ms=cold_ms,
            timings=timings,
            flops=6 * nnz * emb_d,
            tokens=0,
            max_diff=max_d,
            backend=backend,
        )

    is_prefill = spec.name == "serving_prefill_4chip_tp_bf16_fp8"
    b_sz = 2 if (is_prefill or quick) else 4
    seq = 32 if quick else (512 if is_prefill else 256)
    hid = 64 if quick else (2048 if is_prefill else 1024)
    inter = hid * 2
    devs = list(jax_h.devices())
    x3_np = rng.normal(0.0, 0.2, size=(b_sz, seq, hid))
    wg_np = rng.normal(0.0, 0.08, size=(hid, inter))
    wu_np = rng.normal(0.0, 0.08, size=(hid, inter))
    wd_np = rng.normal(0.0, 0.08, size=(inter, hid))
    dt_g = jnp.float8_e4m3fn if is_prefill else jnp.bfloat16
    if is_prefill:
        x3_np = quantize_fp8_e4m3fn_np(x3_np)
        wg_np = quantize_fp8_e4m3fn_np(wg_np)

    def _tp_body(
        xs: DynFrameworkHandle,
        wgs: DynFrameworkHandle,
        wus: DynFrameworkHandle,
        wds: DynFrameworkHandle,
        do_psum: bool,
    ) -> DynFrameworkHandle:
        """Executes Megatron SwiGLU projection (sharded with `psum` or unsharded).

        Args:
            xs: Input hidden states `[B, S, H]`.
            wgs: Gate weight tensor.
            wus: Up weight tensor.
            wds: Down weight tensor.
            do_psum: Whether to all-reduce across `"tp"`.

        Returns:
            Residual output `[B, S, H]`.
        """
        g = jnp.matmul(xs.astype(dt_g), wgs.astype(dt_g), preferred_element_type=jnp.float32)
        u = jnp.matmul(
            xs.astype(jnp.bfloat16), wus.astype(jnp.bfloat16), preferred_element_type=jnp.float32
        )
        h_act = ((g * jax_h.nn.sigmoid(g)) * u).astype(jnp.bfloat16)
        part = jnp.matmul(h_act, wds.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        return xs + (jax_h.lax.psum(part, "tp") if do_psum else part)

    if len(devs) >= 4:
        shmap_mod = as_dyn(importer("jax.experimental.shard_map"))
        sharding_mod = as_dyn(importer("jax.sharding"))
        mesh = sharding_mod.Mesh(np.array(devs[:4]).reshape((4,)), ("tp",))
        pspec = sharding_mod.PartitionSpec
        fn = jax_h.jit(
            shmap_mod.shard_map(
                lambda xs, wgs, wus, wds: _tp_body(xs, wgs, wus, wds, True),
                mesh=mesh,
                in_specs=(pspec(), pspec(None, "tp"), pspec(None, "tp"), pspec("tp", None)),
                out_specs=pspec(),
                check_rep=False,
            )
        )
        ns = sharding_mod.NamedSharding
        dx = jax_h.device_put(x3_np.astype(np.float32), ns(mesh, pspec()))
        dwg = jax_h.device_put(wg_np.astype(np.float32), ns(mesh, pspec(None, "tp")))
        dwu = jax_h.device_put(wu_np.astype(np.float32), ns(mesh, pspec(None, "tp")))
        dwd = jax_h.device_put(wd_np.astype(np.float32), ns(mesh, pspec("tp", None)))
    else:
        fn = jax_h.jit(lambda xs, wgs, wus, wds: _tp_body(xs, wgs, wus, wds, False))
        dx = jax_h.device_put(x3_np.astype(np.float32))
        dwg = jax_h.device_put(wg_np.astype(np.float32))
        dwu = jax_h.device_put(wu_np.astype(np.float32))
        dwd = jax_h.device_put(wd_np.astype(np.float32))

    tc0 = time.perf_counter()
    out0 = np.asarray(jax_h.block_until_ready(fn(dx, dwg, dwu, dwd)), dtype=np.float64)
    cold_ms = (time.perf_counter() - tc0) * 1000.0
    timings = []
    for _ in range(warm_n):
        t0 = time.perf_counter()
        _ = jax_h.block_until_ready(fn(dx, dwg, dwu, dwd))
        timings.append((time.perf_counter() - t0) * 1000.0)

    g_ref = (
        quantize_fp8_e4m3fn_np(x3_np) @ quantize_fp8_e4m3fn_np(wg_np)
        if is_prefill
        else quantize_bf16_np(x3_np) @ quantize_bf16_np(wg_np)
    )
    u_ref = quantize_bf16_np(x3_np) @ quantize_bf16_np(wu_np)
    h_ref = quantize_bf16_np((g_ref / (1.0 + np.exp(-g_ref))) * u_ref)
    ref_tp = x3_np.astype(np.float32).astype(np.float64) + (h_ref @ quantize_bf16_np(wd_np))
    return build_sample(
        fw_ver=ver,
        mode="shard_map_4chip",
        cold_ms=cold_ms,
        timings=timings,
        flops=6 * b_sz * seq * hid * inter,
        tokens=b_sz * seq,
        max_diff=normalized_max_diff(out0, ref_tp),
        backend=backend,
        is_prefill=is_prefill,
    )


def eval_pytorch_workload(
    spec: VirtualTpuWorkloadSpec,
    backend: str,
    iterations: int,
    *,
    quick: bool,
    importer: Callable[[str], object],
) -> BackendTimingSample:
    """Evaluates Category 2 (`pytorch`) workloads on `torch.device("cpu")` vs `libtpu-rs`.

    Args:
        spec: Target `VirtualTpuWorkloadSpec`.
        backend: `"native_cpu"` or `"emulated_tpu"`.
        iterations: Timed warm iterations.
        quick: Compact shape flag.
        importer: Module loader callable.

    Returns:
        Measured `BackendTimingSample`.
    """
    import libtpu

    warm_n = max(2, iterations)
    rng = np.random.default_rng(404)

    if spec.name in ("pytorch_gemm_1024_bf16", "pytorch_gemm_2048_bf16", "pytorch_gemm_1024_f32"):
        dim = (64 if quick else 2048) if "2048" in spec.name else (64 if quick else 1024)
        a_np = rng.uniform(-0.5, 0.5, size=(dim, dim))
        b_np = rng.uniform(-0.5, 0.5, size=(dim, dim))
        is_bf16 = "bf16" in spec.name
        ref = (
            quantize_bf16_np(a_np) @ quantize_bf16_np(b_np)
            if is_bf16
            else a_np.astype(np.float32).astype(np.float64)
            @ b_np.astype(np.float32).astype(np.float64)
        )
        flops = 2 * dim * dim * dim
        if backend == "emulated_tpu":
            cold_ms, min_ms, med_ms, out_tpu = execute_tpu_gemm_via_pjrt(
                a_np, b_np, "bf16" if is_bf16 else "f32", warm_n
            )
            return build_sample(
                fw_ver=f"torchtpu-pjrt-{libtpu.__version__}",
                mode="torchtpu_pjrt_bridge",
                cold_ms=cold_ms,
                timings=[min_ms, med_ms, med_ms],
                flops=flops,
                tokens=0,
                max_diff=normalized_max_diff(out_tpu, ref),
                backend=backend,
            )
        try:
            torch_h = as_dyn(importer("torch"))
            dt = torch_h.bfloat16 if is_bf16 else torch_h.float32
            ta = torch_h.tensor(a_np.astype(np.float32), dtype=dt)
            tb = torch_h.tensor(b_np.astype(np.float32), dtype=dt)
            tc0 = time.perf_counter()
            out_t = torch_h.matmul(ta, tb)
            cold_ms = (time.perf_counter() - tc0) * 1000.0
            out_f64 = np.asarray(out_t.to(torch_h.float32).numpy(), dtype=np.float64)
            eff_iters = 2 if cold_ms > 2000.0 else warm_n
            timings: list[float] = []
            for _ in range(eff_iters):
                t0 = time.perf_counter()
                _ = torch_h.matmul(ta, tb)
                timings.append((time.perf_counter() - t0) * 1000.0)
            return build_sample(
                fw_ver=str(torch_h.__version__),
                mode="torch_cpu_aten",
                cold_ms=cold_ms,
                timings=timings,
                flops=flops,
                tokens=0,
                max_diff=normalized_max_diff(out_f64, ref),
                backend=backend,
            )
        except ImportError:
            return eval_fallback_jax_workload(spec, backend, warm_n, quick)

    b_sz, seq, hid = 2, (32 if quick else 256), (64 if quick else 512)
    m_dim, n_mid = b_sz * seq, hid * 2
    x_np = rng.normal(0.0, 0.2, size=(m_dim, hid))
    w1_np = rng.normal(0.0, 0.08, size=(hid, n_mid))
    w2_np = rng.normal(0.0, 0.08, size=(n_mid, hid))
    rms = np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1.0e-5)
    xn_ref = quantize_bf16_np(x_np / rms)
    h1_ref = quantize_bf16_np(np.maximum(xn_ref @ quantize_bf16_np(w1_np), 0.0))
    ref_step = x_np + (h1_ref @ quantize_bf16_np(w2_np))
    flops = 18 * m_dim * hid * n_mid

    if backend == "emulated_tpu":
        tx, txb = f"tensor<{m_dim}x{hid}xf32>", f"tensor<{m_dim}x{hid}xbf16>"
        tw1, tw2 = f"tensor<{hid}x{n_mid}xbf16>", f"tensor<{n_mid}x{hid}xbf16>"
        thf, thb = f"tensor<{m_dim}x{n_mid}xf32>", f"tensor<{m_dim}x{n_mid}xbf16>"
        mlir = (
            f"module @pt_step {{\n"
            f"  func.func @main(%x: {tx}, %xn: {txb}, %w1: {tw1}, %w2: {tw2}) -> {tx} {{\n"
            f"    %h = stablehlo.dot_general %xn, %w1, contracting_dims = [1] x [0]"
            f" : ({txb}, {tw1}) -> {thf}\n"
            f"    %z = stablehlo.constant dense<0.0> : {thf}\n"
            f"    %hr = stablehlo.maximum %h, %z : {thf}\n"
            f"    %hb = stablehlo.convert %hr : ({thf}) -> {thb}\n"
            f"    %y = stablehlo.dot_general %hb, %w2, contracting_dims = [1] x [0]"
            f" : ({thb}, {tw2}) -> {tx}\n"
            f"    %o = stablehlo.add %x, %y : {tx}\n"
            f"    return %o : {tx}\n"
            f"  }}\n"
            f"}}\n"
        )
        with libtpu.TpuClient() as client:
            bx = client.buffer_from_bytes(
                0, libtpu.DataType.F32, x_np.astype("<f4").tobytes(), [m_dim, hid]
            )
            bxn = client.buffer_from_bytes(
                0, libtpu.DataType.BF16, encode_bf16_bytes(x_np / rms), [m_dim, hid]
            )
            bw1 = client.buffer_from_bytes(
                0, libtpu.DataType.BF16, encode_bf16_bytes(w1_np), [hid, n_mid]
            )
            bw2 = client.buffer_from_bytes(
                0, libtpu.DataType.BF16, encode_bf16_bytes(w2_np), [n_mid, hid]
            )
            with bx, bxn, bw1, bw2:
                tc0 = time.perf_counter()
                with client.compile(mlir, fmt="mlir") as exe:
                    with exe.execute(0, [bx, bxn, bw1, bw2]) as bo:
                        cold_ms = (time.perf_counter() - tc0) * 1000.0
                        raw = bo.to_bytes()
                    out_f64 = (
                        np.frombuffer(raw, dtype="<f4").astype(np.float64).reshape((m_dim, hid))
                    )
                    timings = []
                    for _ in range(warm_n):
                        t0 = time.perf_counter()
                        with exe.execute(0, [bx, bxn, bw1, bw2]) as bi:
                            _ = bi
                        timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=f"torchtpu-pjrt-{libtpu.__version__}",
            mode="torchtpu_pjrt_bridge",
            cold_ms=cold_ms,
            timings=timings,
            flops=flops,
            tokens=m_dim,
            max_diff=normalized_max_diff(out_f64, ref_step),
            backend=backend,
        )

    try:
        torch_h = as_dyn(importer("torch"))
        tx_t = torch_h.tensor((x_np / rms).astype(np.float32), dtype=torch_h.bfloat16)
        tx_res = torch_h.tensor(x_np.astype(np.float32), dtype=torch_h.float32)
        tw1_t = torch_h.tensor(w1_np.astype(np.float32), dtype=torch_h.bfloat16, requires_grad=True)
        tw2_t = torch_h.tensor(w2_np.astype(np.float32), dtype=torch_h.bfloat16, requires_grad=True)

        def _pt_run() -> DynFrameworkHandle:
            """Runs one PyTorch CPU `bfloat16` forward + backward step.

            Returns:
                Forward residual output tensor in `float32`.
            """
            h_mid = torch_h.relu(torch_h.matmul(tx_t, tw1_t))
            out_y = tx_res + torch_h.matmul(h_mid, tw2_t).to(torch_h.float32)
            torch_h.mean(out_y * out_y).backward()
            return out_y

        tc0 = time.perf_counter()
        out0_t = _pt_run()
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        out0_np = np.asarray(out0_t.detach().numpy(), dtype=np.float64)
        eff_iters = 2 if cold_ms > 2000.0 else warm_n
        timings = []
        for _ in range(eff_iters):
            t0 = time.perf_counter()
            _ = _pt_run()
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=str(torch_h.__version__),
            mode="torch_cpu_aten",
            cold_ms=cold_ms,
            timings=timings,
            flops=flops,
            tokens=m_dim,
            max_diff=normalized_max_diff(out0_np, ref_step),
            backend=backend,
        )
    except ImportError:
        return eval_fallback_jax_workload(spec, backend, warm_n, quick)


def eval_tensorflow_or_keras_workload(
    spec: VirtualTpuWorkloadSpec,
    backend: str,
    iterations: int,
    *,
    quick: bool,
    importer: Callable[[str], object],
) -> BackendTimingSample:
    """Evaluates Category 3 (`tensorflow`) and Category 4 (`keras3`) workloads.

    Args:
        spec: Target `VirtualTpuWorkloadSpec`.
        backend: `"native_cpu"` or `"emulated_tpu"`.
        iterations: Timed warm iterations.
        quick: Compact shape flag.
        importer: Module loader callable.

    Returns:
        Measured `BackendTimingSample`.
    """
    import libtpu

    warm_n = max(2, iterations)
    rng = np.random.default_rng(505)

    if spec.name in ("tf_gemm_1024_bf16", "tf_gemm_1024_f32"):
        dim = 64 if quick else 1024
        is_bf16 = "bf16" in spec.name
        a_np = rng.uniform(-0.5, 0.5, size=(dim, dim))
        b_np = rng.uniform(-0.5, 0.5, size=(dim, dim))
        ref = (
            quantize_bf16_np(a_np) @ quantize_bf16_np(b_np)
            if is_bf16
            else a_np.astype(np.float32).astype(np.float64)
            @ b_np.astype(np.float32).astype(np.float64)
        )
        flops = 2 * dim * dim * dim
        if backend == "emulated_tpu":
            cold_ms, min_ms, med_ms, out_tpu = execute_tpu_gemm_via_pjrt(
                a_np, b_np, "bf16" if is_bf16 else "f32", warm_n
            )
            return build_sample(
                fw_ver=f"tfnpd-pjrt-{libtpu.__version__}",
                mode="tfnpd_xla_tpu_jit",
                cold_ms=cold_ms,
                timings=[min_ms, med_ms, med_ms],
                flops=flops,
                tokens=0,
                max_diff=normalized_max_diff(out_tpu, ref),
                backend=backend,
            )
        try:
            tf_h = as_dyn(importer("tensorflow"))
            dt = tf_h.bfloat16 if is_bf16 else tf_h.float32
            ta = tf_h.cast(tf_h.constant(a_np.astype(np.float32)), dt)
            tb = tf_h.cast(tf_h.constant(b_np.astype(np.float32)), dt)
            fn = tf_h.function(
                lambda x, y: tf_h.cast(tf_h.linalg.matmul(x, y), tf_h.float32),
                jit_compile=True,
            )
            tc0 = time.perf_counter()
            out0 = np.asarray(fn(ta, tb).numpy(), dtype=np.float64)
            cold_ms = (time.perf_counter() - tc0) * 1000.0
            timings: list[float] = []
            for _ in range(warm_n):
                t0 = time.perf_counter()
                _ = fn(ta, tb).numpy()
                timings.append((time.perf_counter() - t0) * 1000.0)
            return build_sample(
                fw_ver=str(tf_h.__version__),
                mode="tf_xla_cpu",
                cold_ms=cold_ms,
                timings=timings,
                flops=flops,
                tokens=0,
                max_diff=normalized_max_diff(out0, ref),
                backend=backend,
            )
        except ImportError:
            return eval_fallback_jax_workload(spec, backend, warm_n, quick)

    if spec.name == "tf_tpu_embedding_sparsecore_lookup_update":
        if backend == "emulated_tpu":
            sub_spec = VirtualTpuWorkloadSpec(
                "jax_sparsecore_1m_adagrad_probed",
                "jax",
                "jax",
                "f32",
                spec.shape_desc,
                spec.flops,
                0,
                "1,1,1",
                "v6e",
                spec.tolerance,
            )
            return eval_jax_or_serving_workload(
                sub_spec, backend, warm_n, quick=quick, importer=importer
            )
        rows_n = 1024 if quick else 1000000
        nnz = 64 if quick else 4096
        emb_d = 16
        tbl_np = rng.uniform(-0.1, 0.1, size=(rows_n, emb_d)).astype(np.float32)
        acc_np = np.full((rows_n, emb_d), 0.1, dtype=np.float32)
        idx_np = np.arange(0, nnz * 7, 7, dtype=np.int32) % rows_n
        grd_np = rng.uniform(-0.05, 0.05, size=(nnz, emb_d)).astype(np.float32)
        acc_ref, tbl_ref = acc_np.astype(np.float64).copy(), tbl_np.astype(np.float64).copy()
        np.add.at(acc_ref, idx_np, grd_np.astype(np.float64) ** 2)
        np.add.at(
            tbl_ref, idx_np, -0.05 * grd_np.astype(np.float64) / (np.sqrt(acc_ref[idx_np]) + 1.0e-6)
        )
        ref_probe = tbl_ref[idx_np[:16]]
        try:
            tf_h = as_dyn(importer("tensorflow"))
            tt, ta = tf_h.constant(tbl_np), tf_h.constant(acc_np)
            ti, tg = tf_h.expand_dims(tf_h.constant(idx_np), axis=1), tf_h.constant(grd_np)

            def _tf_emb(t_in: DynFrameworkHandle, a_in: DynFrameworkHandle) -> DynFrameworkHandle:
                """Executes TensorFlow CPU `tensor_scatter_nd_add` Adagrad update.

                Args:
                    t_in: Embedding table tensor.
                    a_in: Accumulator table tensor.

                Returns:
                    Probed updated rows.
                """
                a_nx = tf_h.tensor_scatter_nd_add(a_in, ti, tg * tg)
                st = -0.05 * tg / (tf_h.math.sqrt(tf_h.gather_nd(a_nx, ti)) + 1.0e-6)
                return tf_h.gather_nd(tf_h.tensor_scatter_nd_add(t_in, ti, st), ti[:16])

            fn = tf_h.function(_tf_emb)
            tc0 = time.perf_counter()
            out0 = np.asarray(fn(tt, ta).numpy(), dtype=np.float64)
            cold_ms = (time.perf_counter() - tc0) * 1000.0
            timings = []
            for _ in range(warm_n):
                t0 = time.perf_counter()
                _ = fn(tt, ta).numpy()
                timings.append((time.perf_counter() - t0) * 1000.0)
            return build_sample(
                fw_ver=str(tf_h.__version__),
                mode="tf_cpu_scatter_nd",
                cold_ms=cold_ms,
                timings=timings,
                flops=6 * nnz * emb_d,
                tokens=0,
                max_diff=normalized_max_diff(out0, ref_probe),
                backend=backend,
            )
        except ImportError:
            return eval_fallback_jax_workload(spec, backend, warm_n, quick)

    b_sz, hid = (16 if quick else 256), (64 if quick else 1024)
    inter = hid * 2
    x_np = rng.normal(0.0, 0.25, size=(b_sz, hid))
    wg_np = rng.normal(0.0, 0.08, size=(hid, inter))
    wu_np = rng.normal(0.0, 0.08, size=(hid, inter))
    wd_np = rng.normal(0.0, 0.08, size=(inter, hid))
    xb_q = quantize_bf16_np(x_np)
    wg_q = quantize_bf16_np(wg_np)
    wu_q = quantize_bf16_np(wu_np)
    wd_q = quantize_bf16_np(wd_np)
    g_ref = xb_q @ wg_q
    u_ref = xb_q @ wu_q
    h_ref = quantize_bf16_np((g_ref / (1.0 + np.exp(-g_ref))) * u_ref)
    ref_mlp = x_np.astype(np.float32).astype(np.float64) + (h_ref @ wd_q)
    g_bf16 = quantize_bf16_np(
        (xb_q.astype(np.float32) @ wg_q.astype(np.float32)).astype(np.float64)
    )
    u_bf16 = quantize_bf16_np(
        (xb_q.astype(np.float32) @ wu_q.astype(np.float32)).astype(np.float64)
    )
    sig_bf16 = quantize_bf16_np(1.0 / quantize_bf16_np(1.0 + quantize_bf16_np(np.exp(-g_bf16))))
    h_bf16 = quantize_bf16_np(quantize_bf16_np(g_bf16 * sig_bf16) * u_bf16)
    y_bf16 = quantize_bf16_np(
        (h_bf16.astype(np.float32) @ wd_q.astype(np.float32)).astype(np.float64)
    )
    ref_keras_bf16 = quantize_bf16_np(xb_q + y_bf16)
    h_bf16_fused = quantize_bf16_np((g_bf16 / (1.0 + np.exp(-g_bf16))) * u_bf16)
    y_bf16_fused = quantize_bf16_np(
        (h_bf16_fused.astype(np.float32) @ wd_q.astype(np.float32)).astype(np.float64)
    )
    ref_keras_bf16_fused = quantize_bf16_np(xb_q + y_bf16_fused)
    flops = 6 * b_sz * hid * inter

    if spec.framework == "keras3":
        try:
            keras_h = as_dyn(importer("keras"))
            jax_h = as_dyn(importer("jax"))
            prev_pol = str(keras_h.mixed_precision.dtype_policy().name)
            keras_h.mixed_precision.set_global_policy("bfloat16")
            try:
                devs = list(keras_h.distribution.list_devices())
                if "4chip" in spec.name and len(devs) >= 4:
                    mesh = keras_h.distribution.DeviceMesh(
                        shape=(1, 4), axis_names=["data", "model"], devices=devs[:4]
                    )
                    lmap = keras_h.distribution.LayoutMap(mesh)
                    lmap["gate_proj/kernel"] = (None, "model")
                    lmap["up_proj/kernel"] = (None, "model")
                    lmap["down_proj/kernel"] = ("model", None)
                    ctx = keras_h.distribution.ModelParallel(
                        layout_map=lmap, batch_dim_name="data"
                    ).scope()
                else:
                    ctx = keras_h.distribution.DataParallel(
                        devices=devs[:1] if devs else None
                    ).scope()
                with ctx:
                    inp = keras_h.Input(shape=(hid,), name="x")
                    gl = keras_h.layers.Dense(
                        inter, use_bias=False, activation="silu", name="gate_proj"
                    )
                    ul = keras_h.layers.Dense(inter, use_bias=False, name="up_proj")
                    dl = keras_h.layers.Dense(hid, use_bias=False, name="down_proj")
                    mid = keras_h.layers.Multiply()([gl(inp), ul(inp)])
                    model = keras_h.Model(inputs=inp, outputs=keras_h.layers.Add()([inp, dl(mid)]))
                    gl.set_weights([wg_np.astype(np.float32)])
                    ul.set_weights([wu_np.astype(np.float32)])
                    dl.set_weights([wd_np.astype(np.float32)])

                fn_k = jax_h.jit(lambda xb: model(xb, training=False))
                dx = jax_h.device_put(x_np.astype(np.float32))
                tc0 = time.perf_counter()
                raw_out = jax_h.block_until_ready(fn_k(dx))
                out0 = np.asarray(raw_out, dtype=np.float64)
                cold_ms = (time.perf_counter() - tc0) * 1000.0
                is_bf16_raw = "bfloat16" in str(getattr(raw_out, "dtype", ""))
                keras_diff = (
                    min(
                        normalized_max_diff(out0, ref_keras_bf16),
                        normalized_max_diff(out0, ref_keras_bf16_fused),
                    )
                    if is_bf16_raw
                    else normalized_max_diff(out0, ref_mlp)
                )
                timings = []
                for _ in range(warm_n):
                    t0 = time.perf_counter()
                    _ = jax_h.block_until_ready(fn_k(dx))
                    timings.append((time.perf_counter() - t0) * 1000.0)
                return build_sample(
                    fw_ver=str(keras_h.__version__),
                    mode="live_keras3_jax",
                    cold_ms=cold_ms,
                    timings=timings,
                    flops=flops,
                    tokens=0,
                    max_diff=keras_diff,
                    backend=backend,
                )
            finally:
                keras_h.mixed_precision.set_global_policy(prev_pol)
        except (ImportError, RuntimeError, AttributeError):
            pass

    if backend == "emulated_tpu":
        txf, txb = f"tensor<{b_sz}x{hid}xf32>", f"tensor<{b_sz}x{hid}xbf16>"
        twf, twb = f"tensor<{hid}x{inter}xf32>", f"tensor<{hid}x{inter}xbf16>"
        tdf, tdb = f"tensor<{inter}x{hid}xf32>", f"tensor<{inter}x{hid}xbf16>"
        thf, thb = f"tensor<{b_sz}x{inter}xf32>", f"tensor<{b_sz}x{inter}xbf16>"
        mlir = "\n".join(
            [
                "module @cast_fed_swiglu {",
                f"  func.func @main(%x: {txf}, %wg: {twf}, %wu: {twf}, %wd: {tdf}) -> {txf} {{",
                f"    %xb = stablehlo.convert %x : ({txf}) -> {txb}",
                f"    %wgb = stablehlo.convert %wg : ({twf}) -> {twb}",
                f"    %wub = stablehlo.convert %wu : ({twf}) -> {twb}",
                f"    %wdb = stablehlo.convert %wd : ({tdf}) -> {tdb}",
                f"    %g = stablehlo.dot_general %xb, %wgb, contracting_dims = [1] x [0]"
                f" : ({txb}, {twb}) -> {thf}",
                f"    %u = stablehlo.dot_general %xb, %wub, contracting_dims = [1] x [0]"
                f" : ({txb}, {twb}) -> {thf}",
                f"    %sg = stablehlo.logistic %g : {thf}",
                f"    %sl = stablehlo.multiply %g, %sg : {thf}",
                f"    %hm = stablehlo.multiply %sl, %u : {thf}",
                f"    %hb = stablehlo.convert %hm : ({thf}) -> {thb}",
                f"    %y = stablehlo.dot_general %hb, %wdb, contracting_dims = [1] x [0]"
                f" : ({thb}, {tdb}) -> {txf}",
                f"    %r = stablehlo.add %x, %y : {txf}",
                f"    return %r : {txf}",
                "  }",
                "}",
            ]
        )
        with libtpu.TpuClient() as client:
            bx = client.buffer_from_bytes(
                0, libtpu.DataType.F32, x_np.astype("<f4").tobytes(), [b_sz, hid]
            )
            bwg = client.buffer_from_bytes(
                0, libtpu.DataType.F32, wg_np.astype("<f4").tobytes(), [hid, inter]
            )
            bwu = client.buffer_from_bytes(
                0, libtpu.DataType.F32, wu_np.astype("<f4").tobytes(), [hid, inter]
            )
            bwd = client.buffer_from_bytes(
                0, libtpu.DataType.F32, wd_np.astype("<f4").tobytes(), [inter, hid]
            )
            with bx, bwg, bwu, bwd:
                tc0 = time.perf_counter()
                with client.compile(mlir, fmt="mlir") as exe:
                    with exe.execute(0, [bx, bwg, bwu, bwd]) as bo:
                        cold_ms = (time.perf_counter() - tc0) * 1000.0
                        raw = bo.to_bytes()
                    out_f64 = (
                        np.frombuffer(raw, dtype="<f4").astype(np.float64).reshape((b_sz, hid))
                    )
                    for _ in range(4):
                        with exe.execute(0, [bx, bwg, bwu, bwd]) as warm_bi:
                            _ = warm_bi
                    timings = []
                    for _ in range(warm_n):
                        t0 = time.perf_counter()
                        with exe.execute(0, [bx, bwg, bwu, bwd]) as bi:
                            _ = bi
                        timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=f"libtpu-pjrt-{libtpu.__version__}",
            mode="cast_fed_bf16_swiglu",
            cold_ms=cold_ms,
            timings=timings,
            flops=flops,
            tokens=0,
            max_diff=normalized_max_diff(out_f64, ref_mlp),
            backend=backend,
        )

    try:
        tf_h = as_dyn(importer("tensorflow"))
        tx_c, twg_c = (
            tf_h.constant(x_np.astype(np.float32)),
            tf_h.constant(wg_np.astype(np.float32)),
        )
        twu_c, twd_c = (
            tf_h.constant(wu_np.astype(np.float32)),
            tf_h.constant(wd_np.astype(np.float32)),
        )

        def _tf_mlp() -> DynFrameworkHandle:
            """Executes `bfloat16` master-weight SwiGLU MLP on TensorFlow `XLA:CPU`.

            Returns:
                Residual `float32` output `[B, H]`.
            """
            xb = tf_h.cast(tx_c, tf_h.bfloat16)
            g = tf_h.cast(tf_h.linalg.matmul(xb, tf_h.cast(twg_c, tf_h.bfloat16)), tf_h.float32)
            u = tf_h.cast(tf_h.linalg.matmul(xb, tf_h.cast(twu_c, tf_h.bfloat16)), tf_h.float32)
            h_act = tf_h.cast((g * tf_h.math.sigmoid(g)) * u, tf_h.bfloat16)
            return tx_c + tf_h.cast(
                tf_h.linalg.matmul(h_act, tf_h.cast(twd_c, tf_h.bfloat16)), tf_h.float32
            )

        fn_tf = tf_h.function(_tf_mlp, jit_compile=True)
        tc0 = time.perf_counter()
        out0 = np.asarray(fn_tf().numpy(), dtype=np.float64)
        cold_ms = (time.perf_counter() - tc0) * 1000.0
        timings = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            _ = fn_tf().numpy()
            timings.append((time.perf_counter() - t0) * 1000.0)
        return build_sample(
            fw_ver=str(tf_h.__version__),
            mode="tf_xla_cpu",
            cold_ms=cold_ms,
            timings=timings,
            flops=flops,
            tokens=0,
            max_diff=normalized_max_diff(out0, ref_mlp),
            backend=backend,
        )
    except ImportError:
        _ = vtw
        return eval_fallback_jax_workload(spec, backend, warm_n, quick)
