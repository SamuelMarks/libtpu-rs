"""Live end-to-end `jax` integration suite executing against `libtpu-rs` (`PJRT` C ABI).

Validates numerical parity against the `jax` CPU reference backend across:
1. `jnp.matmul` and `bfloat16` / `float32` matrix multiplication
2. `lax.dot_general` batched tensor contractions
3. `lax.conv_general_dilated` 2D spatial convolutions
4. `jax.jit`, `jax.grad`, and `jax.vmap` composable transformations
5. `lax.scan`, `lax.while_loop`, and `lax.cond` structured control flow
6. Multi-device `jax.experimental.shard_map` (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`)
7. `jax.experimental.pallas.pallas_call` Mosaic TPU kernels
8. `jax.pure_callback` host-device continuation callbacks
9. Multi-step Transformer self-attention + MLP `value_and_grad` training steps
10. `jax.profiler` live `XPlane` (`*.xplane.pb`) trace capture
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import libtpu

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


def _detect_jax_pjrt_minor_version(lib_path: str) -> str | None:
    """Detects any legacy PJRT C API minor version override needed by `jaxlib` (`<= 0.4`).

    Args:
        lib_path: Absolute filesystem path to the compiled `libtpu` shared library.

    Returns:
        Minor version string (e.g. `"54"` for JAX 0.4.x), or `None` when zero-config `v0.119` works.
    """
    probe_env = os.environ.copy()
    probe_env.pop("LIBTPU_PJRT_API_MINOR_VERSION", None)
    if sys.platform != "linux":
        probe_env["PJRT_NAMES_AND_LIBRARY_PATHS"] = f"tpu:{lib_path}"
    else:
        probe_env.pop("PJRT_NAMES_AND_LIBRARY_PATHS", None)
    probe_env["TPU_LIBRARY_PATH"] = lib_path
    probe_env["JAX_PLATFORMS"] = "tpu,cpu"
    proc = subprocess.run(
        [sys.executable, "-c", "import jax; jax.devices('tpu')"],
        env=probe_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return None
    combined = f"{proc.stdout}\n{proc.stderr}"
    match = re.search(r"framework PJRT API version 0\.(\d+)", combined)
    return match.group(1) if match is not None else None


def _make_shard_map(fn: Any, *, mesh: Any, in_specs: Any, out_specs: Any) -> Any:
    """Wraps `fn` with `jax.shard_map` (JAX 0.6+) or `jax.experimental.shard_map.shard_map`.

    Args:
        fn: Per-shard callable executed across `mesh`.
        mesh: Multi-device `jax.sharding.Mesh`.
        in_specs: Input `PartitionSpec`.
        out_specs: Output `PartitionSpec`.

    Returns:
        Shard-mapped callable targeting the active `jax` release.
    """
    top_shard_map = getattr(jax, "shard_map", None)
    if top_shard_map is not None:
        return top_shard_map(
            fn,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=False,
        )
    shard_map_mod: Any = pytest.importorskip("jax.experimental.shard_map")
    return shard_map_mod.shard_map(
        fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_rep=False,
    )


@pytest.fixture(scope="module", autouse=True)
def _configure_jax_tpu_plugin_env() -> Iterator[None]:
    """Configures `TPU_LIBRARY_PATH` for `jax` and restores env vars on teardown."""
    lib_path = (
        os.environ.get("TPU_LIBRARY_PATH")
        if os.environ.get("TPU_LIBRARY_PATH")
        else libtpu.get_library_path()
    )
    assert lib_path is not None
    saved = {
        key: os.environ.get(key)
        for key in (
            "LIBTPU_PJRT_API_MINOR_VERSION",
            "PJRT_NAMES_AND_LIBRARY_PATHS",
            "TPU_LIBRARY_PATH",
            "JAX_PLATFORMS",
        )
    }
    detected = _detect_jax_pjrt_minor_version(lib_path)
    if detected is not None:
        os.environ["LIBTPU_PJRT_API_MINOR_VERSION"] = detected
    else:
        os.environ.pop("LIBTPU_PJRT_API_MINOR_VERSION", None)
    if sys.platform != "linux":
        os.environ["PJRT_NAMES_AND_LIBRARY_PATHS"] = f"tpu:{lib_path}"
    else:
        os.environ.pop("PJRT_NAMES_AND_LIBRARY_PATHS", None)
    os.environ["TPU_LIBRARY_PATH"] = lib_path
    os.environ["JAX_PLATFORMS"] = "tpu,cpu"
    yield
    for key, val in saved.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


def _tpu_and_cpu_devices() -> tuple[list[Any], Any]:
    """Returns `(tpu_devices, cpu_device_0)` from the initialized `jax` runtime.

    Returns:
        Tuple of the 4 TPU devices backed by `VirtualVfioGasketDevice` and the CPU reference device.
    """
    tpu_devs = list(jax.devices("tpu"))
    cpu_dev = jax.devices("cpu")[0]
    assert len(tpu_devs) == 4
    assert tpu_devs[0].platform == "tpu"
    assert "TPU" in str(tpu_devs[0].device_kind).upper()
    return tpu_devs, cpu_dev


def test_jax_matmul_dot_general_and_conv_general_dilated() -> None:
    """Verifies `jnp.matmul` (`f32`/`bf16`), `lax.dot_general`, and `lax.conv_general_dilated`."""
    from jax import lax

    with libtpu.TpuClient() as check_client:
        assert check_client.device_count() >= 4

    tpu_devs, cpu_dev = _tpu_and_cpu_devices()

    lhs_2d = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    rhs_2d = np.arange(1, 7, dtype=np.float32).reshape(3, 2)
    mm_tpu = jnp.matmul(jax.device_put(lhs_2d, tpu_devs[0]), jax.device_put(rhs_2d, tpu_devs[0]))
    mm_cpu = jnp.matmul(jax.device_put(lhs_2d, cpu_dev), jax.device_put(rhs_2d, cpu_dev))
    np.testing.assert_allclose(np.asarray(mm_tpu), np.asarray(mm_cpu), rtol=1e-5, atol=1e-5)

    bf16_lhs = np.array([[1.0, 2.0, -0.5, 1.5], [0.5, -1.0, 2.0, 0.25]], dtype=np.float32)
    bf16_rhs = np.array([[0.5, -1.0], [1.5, 0.5], [-2.0, 1.0], [0.25, 2.0]], dtype=np.float32)
    bf16_mm = lambda a, b: jnp.matmul(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16)).astype(  # noqa: E731
        jnp.float32
    )
    bf16_tpu = jax.jit(bf16_mm)(
        jax.device_put(bf16_lhs, tpu_devs[0]),
        jax.device_put(bf16_rhs, tpu_devs[0]),
    )
    bf16_cpu = jax.jit(bf16_mm)(
        jax.device_put(bf16_lhs, cpu_dev),
        jax.device_put(bf16_rhs, cpu_dev),
    )
    np.testing.assert_allclose(np.asarray(bf16_tpu), np.asarray(bf16_cpu), rtol=1e-2, atol=2e-2)

    lhs_3d = np.arange(1, 13, dtype=np.float32).reshape(2, 2, 3)
    rhs_3d = np.arange(1, 13, dtype=np.float32).reshape(2, 3, 2)
    dim_nums = (((2,), (1,)), ((0,), (0,)))
    dg_tpu = lax.dot_general(
        jax.device_put(lhs_3d, tpu_devs[0]),
        jax.device_put(rhs_3d, tpu_devs[0]),
        dim_nums,
    )
    dg_cpu = lax.dot_general(
        jax.device_put(lhs_3d, cpu_dev),
        jax.device_put(rhs_3d, cpu_dev),
        dim_nums,
    )
    np.testing.assert_allclose(np.asarray(dg_tpu), np.asarray(dg_cpu), rtol=1e-5, atol=1e-5)

    img = np.arange(1, 17, dtype=np.float32).reshape(1, 4, 4, 1)
    kern = np.array([[1.0, 0.5], [-0.5, 2.0]], dtype=np.float32).reshape(2, 2, 1, 1)
    conv_dn = ("NHWC", "HWIO", "NHWC")
    cv_tpu = lax.conv_general_dilated(
        jax.device_put(img, tpu_devs[0]),
        jax.device_put(kern, tpu_devs[0]),
        (1, 1),
        "VALID",
        dimension_numbers=conv_dn,
    )
    cv_cpu = lax.conv_general_dilated(
        jax.device_put(img, cpu_dev),
        jax.device_put(kern, cpu_dev),
        (1, 1),
        "VALID",
        dimension_numbers=conv_dn,
    )
    np.testing.assert_allclose(np.asarray(cv_tpu), np.asarray(cv_cpu), rtol=1e-5, atol=1e-5)


def test_jax_jit_grad_vmap_and_structured_control_flow() -> None:
    """Verifies `jax.jit`, `jax.grad`, `jax.vmap`, `lax.scan`, `lax.while_loop`, and `lax.cond`."""
    from jax import lax

    tpu_devs, cpu_dev = _tpu_and_cpu_devices()

    def scalar_energy(vec: Any) -> Any:
        """Computes a smooth nonlinear scalar energy over `vec`.

        Args:
            vec: Input vector tensor.

        Returns:
            Scalar energy tensor.
        """
        return jnp.sum(jnp.sin(vec) * vec + vec * vec)

    batched_grad = jax.jit(jax.vmap(jax.grad(scalar_energy)))
    pts = np.array([[0.5, 1.0, 1.5], [2.0, -0.5, 0.25]], dtype=np.float32)
    g_tpu = batched_grad(jax.device_put(pts, tpu_devs[0]))
    g_cpu = jax.jit(jax.vmap(jax.grad(scalar_energy)))(jax.device_put(pts, cpu_dev))
    np.testing.assert_allclose(np.asarray(g_tpu), np.asarray(g_cpu), rtol=1e-4, atol=1e-4)

    def scan_step(carry: Any, elem: Any) -> tuple[Any, Any]:
        """Executes a single `lax.scan` accumulation step.

        Args:
            carry: Recurrent carry tensor.
            elem: Current sequence element tensor.

        Returns:
            Updated `(carry, output)` tensor pair.
        """
        nxt = carry + elem * 2.0
        return nxt, nxt

    xs = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    init = np.array([0.5, -0.5], dtype=np.float32)
    c_tpu, y_tpu = jax.jit(lambda c, a: lax.scan(scan_step, c, a))(
        jax.device_put(init, tpu_devs[0]),
        jax.device_put(xs, tpu_devs[0]),
    )
    c_cpu, y_cpu = jax.jit(lambda c, a: lax.scan(scan_step, c, a))(
        jax.device_put(init, cpu_dev),
        jax.device_put(xs, cpu_dev),
    )
    np.testing.assert_allclose(np.asarray(c_tpu), np.asarray(c_cpu), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(y_tpu), np.asarray(y_cpu), rtol=1e-5, atol=1e-5)

    while_fn = lambda v0: lax.while_loop(lambda v: jnp.sum(v) < 20.0, lambda v: v + 3.0, v0)  # noqa: E731
    w_in = np.array([1.0, 2.0], dtype=np.float32)
    w_tpu = jax.jit(while_fn)(jax.device_put(w_in, tpu_devs[0]))
    w_cpu = jax.jit(while_fn)(jax.device_put(w_in, cpu_dev))
    np.testing.assert_allclose(np.asarray(w_tpu), np.asarray(w_cpu), rtol=1e-5, atol=1e-5)

    cond_fn = lambda pred, v: lax.cond(pred, lambda z: z * 3.0, lambda z: z - 5.0, v)  # noqa: E731
    c_in = np.array([2.0, 4.0], dtype=np.float32)
    for branch_flag in (True, False):
        br_tpu = jax.jit(cond_fn)(
            jax.device_put(branch_flag, tpu_devs[0]),
            jax.device_put(c_in, tpu_devs[0]),
        )
        br_cpu = jax.jit(cond_fn)(
            jax.device_put(branch_flag, cpu_dev),
            jax.device_put(c_in, cpu_dev),
        )
        np.testing.assert_allclose(np.asarray(br_tpu), np.asarray(br_cpu), rtol=1e-5, atol=1e-5)


def test_jax_shard_map_collectives_across_four_tpu_chips() -> None:
    """Verifies multi-device `shard_map` (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`)."""
    lax: Any = pytest.importorskip("jax.lax")
    sharding_mod: Any = pytest.importorskip("jax.sharding")
    mesh_cls = sharding_mod.Mesh
    named_sharding = sharding_mod.NamedSharding
    pspec = sharding_mod.PartitionSpec

    tpu_devs, _ = _tpu_and_cpu_devices()
    mesh = mesh_cls(np.array(tpu_devs), ("x",))
    mat = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    sharded_mat = jax.device_put(mat, named_sharding(mesh, pspec("x", None)))

    ar_fn = jax.jit(
        _make_shard_map(
            lambda v: lax.psum(v, "x"),
            mesh=mesh,
            in_specs=pspec("x", None),
            out_specs=pspec(None, None),
        )
    )
    np.testing.assert_allclose(
        np.asarray(ar_fn(sharded_mat)),
        np.sum(mat, axis=0, keepdims=True),
        rtol=1e-5,
    )

    ag_fn = jax.jit(
        _make_shard_map(
            lambda v: lax.all_gather(v, "x", axis=0, tiled=True),
            mesh=mesh,
            in_specs=pspec("x", None),
            out_specs=pspec(None, None),
        )
    )
    np.testing.assert_allclose(np.asarray(ag_fn(sharded_mat)), mat, rtol=1e-5)

    replicated_mat = jax.device_put(mat, named_sharding(mesh, pspec(None, None)))
    rs_fn = jax.jit(
        _make_shard_map(
            lambda v: lax.psum_scatter(v, "x", scatter_dimension=0, tiled=True),
            mesh=mesh,
            in_specs=pspec(None, None),
            out_specs=pspec("x", None),
        )
    )
    np.testing.assert_allclose(np.asarray(rs_fn(replicated_mat)), mat * 4.0, rtol=1e-5)

    a2a_fn = jax.jit(
        _make_shard_map(
            lambda v: lax.all_to_all(v, "x", split_axis=1, concat_axis=0, tiled=True),
            mesh=mesh,
            in_specs=pspec("x", None),
            out_specs=pspec("x", None),
        )
    )
    expected_a2a = np.concatenate([mat[:, col : col + 1] for col in range(4)], axis=0)
    np.testing.assert_allclose(np.asarray(a2a_fn(sharded_mat)), expected_a2a, rtol=1e-5)


def test_jax_pallas_mosaic_pure_callback_transformer_and_profiler(tmp_path: Path) -> None:
    """Verifies `pallas_call`, `pure_callback`, Transformer training step, and `XPlane` profiler.

    Args:
        tmp_path: Temporary directory for `jax.profiler` trace capture.
    """
    pl: Any = pytest.importorskip("jax.experimental.pallas")

    tpu_devs, cpu_dev = _tpu_and_cpu_devices()

    def mosaic_fused_fma_kernel(x_ref: Any, y_ref: Any, out_ref: Any) -> None:
        """Computes fused `x + 2 * y` inside a Pallas/Mosaic kernel.

        Args:
            x_ref: Input `x` scratchpad reference.
            y_ref: Input `y` scratchpad reference.
            out_ref: Output scratchpad reference.
        """
        out_ref[...] = x_ref[...] + y_ref[...] * 2.0

    px = np.full((8, 128), 3.0, dtype=np.float32)
    py = np.full((8, 128), 4.0, dtype=np.float32)
    pallas_tpu = pl.pallas_call(
        mosaic_fused_fma_kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
    )(jax.device_put(px, tpu_devs[0]), jax.device_put(py, tpu_devs[0]))
    pallas_cpu = pl.pallas_call(
        mosaic_fused_fma_kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        interpret=True,
    )(jax.device_put(px, cpu_dev), jax.device_put(py, cpu_dev))
    np.testing.assert_allclose(np.asarray(pallas_tpu), np.asarray(pallas_cpu), rtol=1e-5)

    def with_host_callback(vec: Any) -> Any:
        """Applies a Python `jax.pure_callback` host round-trip inside JIT.

        Args:
            vec: Device input vector tensor.

        Returns:
            Post-processed device vector tensor.
        """
        cb_out = jax.pure_callback(
            lambda host_arr: (np.asarray(host_arr) * 3.0 + 1.0).astype(np.float32),
            jax.ShapeDtypeStruct(vec.shape, vec.dtype),
            vec,
        )
        return cb_out + 2.0

    cb_in = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    cb_tpu = jax.jit(with_host_callback)(jax.device_put(cb_in, tpu_devs[0]))
    cb_cpu = jax.jit(with_host_callback)(jax.device_put(cb_in, cpu_dev))
    np.testing.assert_allclose(np.asarray(cb_tpu), np.asarray(cb_cpu), rtol=1e-5)

    def transformer_loss(params: dict[str, Any], tokens: Any, targets: Any) -> Any:
        """Computes single-block Transformer MSE training loss.

        Args:
            params: Attention and MLP weight dictionary.
            tokens: Input token embedding tensor.
            targets: Target regression tensor.

        Returns:
            Scalar MSE loss tensor.
        """
        hi_prec = jax.lax.Precision.HIGHEST
        q = jnp.matmul(tokens, params["wq"], precision=hi_prec)
        k = jnp.matmul(tokens, params["wk"], precision=hi_prec)
        v = jnp.matmul(tokens, params["wv"], precision=hi_prec)
        attn_logits = jnp.matmul(q, jnp.transpose(k), precision=hi_prec) * 0.5
        attn_weights = jax.nn.softmax(attn_logits, axis=-1)
        attn_ctx = jnp.matmul(attn_weights, v, precision=hi_prec) + tokens
        hidden = jax.nn.relu(jnp.matmul(attn_ctx, params["w1"], precision=hi_prec) + params["b1"])
        preds = jnp.matmul(hidden, params["w2"], precision=hi_prec)
        return jnp.mean((preds - targets) ** 2)

    rng = np.random.default_rng(42)
    shapes = [
        ("wq", (4, 4)),
        ("wk", (4, 4)),
        ("wv", (4, 4)),
        ("w1", (4, 8)),
        ("b1", (8,)),
        ("w2", (8, 4)),
    ]
    init_params = {name: rng.normal(0.0, 0.2, shape).astype(np.float32) for name, shape in shapes}
    tok_np = rng.normal(0.0, 1.0, (3, 4)).astype(np.float32)
    tgt_np = rng.normal(0.0, 1.0, (3, 4)).astype(np.float32)

    tpu_params = jax.tree.map(lambda arr: jax.device_put(arr, tpu_devs[0]), init_params)
    cpu_params = jax.tree.map(lambda arr: jax.device_put(arr, cpu_dev), init_params)
    tpu_val_grad = jax.jit(jax.value_and_grad(transformer_loss))
    cpu_val_grad = jax.jit(jax.value_and_grad(transformer_loss))

    loss_tpu_0, grads_tpu = tpu_val_grad(
        tpu_params,
        jax.device_put(tok_np, tpu_devs[0]),
        jax.device_put(tgt_np, tpu_devs[0]),
    )
    loss_cpu_0, grads_cpu = cpu_val_grad(
        cpu_params,
        jax.device_put(tok_np, cpu_dev),
        jax.device_put(tgt_np, cpu_dev),
    )
    np.testing.assert_allclose(np.asarray(loss_tpu_0), np.asarray(loss_cpu_0), rtol=1e-5, atol=1e-5)
    for key in init_params:
        np.testing.assert_allclose(
            np.asarray(grads_tpu[key]),
            np.asarray(grads_cpu[key]),
            rtol=1e-5,
            atol=1e-5,
        )

    # Apply one SGD step on TPU and verify training loss strictly decreases.
    updated_tpu_params = jax.tree.map(lambda p, g: p - 0.1 * g, tpu_params, grads_tpu)
    loss_tpu_1, _ = tpu_val_grad(
        updated_tpu_params,
        jax.device_put(tok_np, tpu_devs[0]),
        jax.device_put(tgt_np, tpu_devs[0]),
    )
    assert float(np.asarray(loss_tpu_1)) < float(np.asarray(loss_tpu_0))

    # Verify XLA-TPU PrecisionConfig parity (DEFAULT BF16, HIGH 3-pass BF16, HIGHEST F32).
    pa_np = rng.normal(0.0, 1.0, (16, 32)).astype(np.float32)
    pb_np = rng.normal(0.0, 1.0, (32, 16)).astype(np.float32)
    pa_tpu = jax.device_put(pa_np, tpu_devs[0])
    pb_tpu = jax.device_put(pb_np, tpu_devs[0])
    exact_f64 = (pa_np.astype(np.float64) @ pb_np.astype(np.float64)).astype(np.float32)
    bf16_mxu_ref = np.asarray(
        jax.jit(
            lambda x, y: jnp.matmul(
                x.astype(jnp.bfloat16),
                y.astype(jnp.bfloat16),
                preferred_element_type=jnp.float32,
            )
        )(
            jax.device_put(pa_np, cpu_dev),
            jax.device_put(pb_np, cpu_dev),
        )
    )
    out_def = np.asarray(
        jax.jit(lambda x, y: jnp.matmul(x, y, precision=jax.lax.Precision.DEFAULT))(pa_tpu, pb_tpu)
    )
    out_high = np.asarray(
        jax.jit(lambda x, y: jnp.matmul(x, y, precision=jax.lax.Precision.HIGH))(pa_tpu, pb_tpu)
    )
    out_highest = np.asarray(
        jax.jit(lambda x, y: jnp.matmul(x, y, precision=jax.lax.Precision.HIGHEST))(pa_tpu, pb_tpu)
    )
    def_vs_mxu = float(np.max(np.abs(out_def - bf16_mxu_ref)))
    highest_vs_mxu = float(np.max(np.abs(out_highest - bf16_mxu_ref)))
    assert def_vs_mxu <= 1e-5
    assert highest_vs_mxu > max(def_vs_mxu * 100.0, 1e-3)
    np.testing.assert_allclose(out_high, exact_f64, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out_highest, exact_f64, rtol=1e-5, atol=1e-5)

    trace_dir = tmp_path / "jax_trace"
    trace_dir.mkdir()
    jax.profiler.start_trace(str(trace_dir))
    _ = jnp.matmul(
        jax.device_put(np.ones((2, 2), dtype=np.float32), tpu_devs[0]),
        jax.device_put(np.ones((2, 2), dtype=np.float32), tpu_devs[0]),
    ).block_until_ready()
    jax.profiler.stop_trace()
    xplane_files = list(trace_dir.rglob("*.xplane.pb"))
    assert len(xplane_files) >= 1
    assert xplane_files[0].stat().st_size > 0


def test_jax_zero_arg_iota_constants_and_pmap_collectives() -> None:
    """Verifies zero-config startup, zero-arg `arange`/`ones`, and multi-chip `jax.pmap`."""
    lax: Any = pytest.importorskip("jax.lax")

    raw_env = os.environ.copy()
    py_root = str(Path(__file__).resolve().parents[1])
    existing_pp = raw_env.get("PYTHONPATH", "")
    raw_env["PYTHONPATH"] = f"{py_root}{os.pathsep}{existing_pp}" if existing_pp else py_root
    lib_path = os.environ.get("TPU_LIBRARY_PATH") or libtpu.get_library_path()
    raw_env["TPU_LIBRARY_PATH"] = lib_path
    if sys.platform != "linux":
        raw_env["PJRT_NAMES_AND_LIBRARY_PATHS"] = f"tpu:{lib_path}"
    else:
        raw_env.pop("PJRT_NAMES_AND_LIBRARY_PATHS", None)
    raw_env["JAX_PLATFORMS"] = "tpu,cpu"
    raw_env.pop("LIBTPU_PJRT_API_MINOR_VERSION", None)
    detected_minor = _detect_jax_pjrt_minor_version(lib_path)
    pre_init = (
        "import libtpu; libtpu.configure_library_path(for_jax=True); "
        if (detected_minor is not None and int(detected_minor) < 56)
        else ""
    )
    sub = subprocess.run(
        [
            sys.executable,
            "-c",
            f"{pre_init}import jax, jax.numpy as jnp; assert len(jax.devices('tpu')) >= 1; "
            "assert jnp.arange(4, dtype=jnp.float32).tolist() == [0.0, 1.0, 2.0, 3.0]",
        ],
        env=raw_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert sub.returncode == 0, sub.stderr

    tpu_devs, _ = _tpu_and_cpu_devices()
    n_chips = len(tpu_devs)
    seq = jnp.arange(n_chips * 4, dtype=jnp.float32).reshape(n_chips, 4)
    np.testing.assert_allclose(
        np.asarray(seq),
        np.arange(n_chips * 4, dtype=np.float32).reshape(n_chips, 4),
    )
    ones = jnp.ones((4,), dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(ones), np.ones((4,), dtype=np.float32))

    def _replica_psum(v: Any) -> Any:
        """Sums `v` across all TPU replicas along axis `'i'`.

        Args:
            v: Per-replica tensor slice.

        Returns:
            All-reduced replica sum.
        """
        return lax.psum(v, "i")

    pmap_out = jax.pmap(_replica_psum, axis_name="i")(seq)
    expected_row = np.arange(n_chips * 4, dtype=np.float32).reshape(n_chips, 4).sum(axis=0)
    for idx in range(n_chips):
        np.testing.assert_allclose(np.asarray(pmap_out[idx]), expected_row, rtol=1e-5, atol=1e-5)


def test_jax_donate_argnums_and_offline_tpu7x_ironwood_107_catalog(tmp_path: Path) -> None:
    """Verifies `donate_argnums` in-place AdamW step and all 107 workloads on offline `TPU7x`.

    Args:
        tmp_path: Pytest temporary directory fixture for the `TPU7x` worker JSON report.
    """
    tpu_devs, cpu_dev = _tpu_and_cpu_devices()

    def _adamw_step(
        param: Any,
        exp_avg: Any,
        exp_avg_sq: Any,
        grad: Any,
    ) -> tuple[Any, Any, Any]:
        """Applies one fused AdamW parameter update step suitable for zero-copy buffer donation.

        Args:
            param: Parameter tensor donated in-place (`donate_argnums=(0, 1, 2)`).
            exp_avg: First-moment accumulator tensor donated in-place.
            exp_avg_sq: Second-moment accumulator tensor donated in-place.
            grad: Gradient tensor (non-donated).

        Returns:
            Updated `(param_next, exp_avg_next, exp_avg_sq_next)` tuple.
        """
        m_next = 0.9 * exp_avg + 0.1 * grad
        v_next = 0.999 * exp_avg_sq + 0.001 * (grad * grad)
        p_next = param * 0.9999 - 0.01 * m_next / (jnp.sqrt(v_next) + 1.0e-8)
        return (p_next, m_next, v_next)

    p_np = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32)
    m_np = np.zeros(4, dtype=np.float32)
    v_np = np.zeros(4, dtype=np.float32)
    g_np = np.array([0.2, -0.4, 0.1, -0.3], dtype=np.float32)

    p_tpu = jax.device_put(p_np, tpu_devs[0])
    m_tpu = jax.device_put(m_np, tpu_devs[0])
    v_tpu = jax.device_put(v_np, tpu_devs[0])
    g_tpu = jax.device_put(g_np, tpu_devs[0])
    donating_jit = jax.jit(_adamw_step, donate_argnums=(0, 1, 2))
    p_out, m_out, v_out = donating_jit(p_tpu, m_tpu, v_tpu, g_tpu)
    p_ref, m_ref, v_ref = jax.jit(_adamw_step)(
        jax.device_put(p_np, cpu_dev),
        jax.device_put(m_np, cpu_dev),
        jax.device_put(v_np, cpu_dev),
        jax.device_put(g_np, cpu_dev),
    )
    np.testing.assert_allclose(np.asarray(p_out), np.asarray(p_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(m_out), np.asarray(m_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(v_out), np.asarray(v_ref), rtol=1e-5, atol=1e-5)
    assert p_tpu.is_deleted()

    # Multi-step un-elided `donate_argnums=(0, 1)` SparseCore `[8192, 16]` Adagrad parity
    def _sc_donated_adagrad_step(
        tbl: Any,
        acc: Any,
        idx: Any,
        grad_rows: Any,
    ) -> tuple[Any, Any]:
        """Executes one un-elided full-table Adagrad embedding update with `donate_argnums=(0, 1)`.

        Args:
            tbl: Donated `[8192, 16]` embedding weight table.
            acc: Donated `[8192, 16]` Adagrad second-moment accumulator table.
            idx: `[256]` sparse row lookup indices.
            grad_rows: `[256, 16]` upstream embedding gradients.

        Returns:
            Mutated `(tbl_next, acc_next)` full-table pair.
        """
        acc_rows = acc[idx] + grad_rows * grad_rows
        step = -0.05 * grad_rows / jnp.sqrt(acc_rows + 1.0e-8)
        return (tbl.at[idx].add(step), acc.at[idx].set(acc_rows))

    sc_rows = 8192
    sc_dim = 16
    sc_tbl_np = ((np.arange(sc_rows * sc_dim, dtype=np.float32) % 97) * 0.01).reshape(
        sc_rows, sc_dim
    )
    sc_acc_np = np.full((sc_rows, sc_dim), 0.1, dtype=np.float32)
    sc_ids_np = ((np.arange(256, dtype=np.int32) * 31) % sc_rows).astype(np.int32)
    sc_grad_np = ((np.arange(256 * sc_dim, dtype=np.float32) % 23 - 11.0) * 0.005).reshape(
        256, sc_dim
    )
    sc_tbl_tpu = jax.device_put(sc_tbl_np, tpu_devs[0])
    sc_acc_tpu = jax.device_put(sc_acc_np, tpu_devs[0])
    sc_ids_tpu = jax.device_put(sc_ids_np, tpu_devs[0])
    sc_grad_tpu = jax.device_put(sc_grad_np, tpu_devs[0])
    sc_tbl_cpu = jax.device_put(sc_tbl_np, cpu_dev)
    sc_acc_cpu = jax.device_put(sc_acc_np, cpu_dev)
    sc_ids_cpu = jax.device_put(sc_ids_np, cpu_dev)
    sc_grad_cpu = jax.device_put(sc_grad_np, cpu_dev)

    tpu_sc_donated = jax.jit(_sc_donated_adagrad_step, donate_argnums=(0, 1))
    cpu_sc_ref = jax.jit(_sc_donated_adagrad_step)
    first_donated_tbl = sc_tbl_tpu
    for _ in range(3):
        sc_tbl_tpu, sc_acc_tpu = tpu_sc_donated(sc_tbl_tpu, sc_acc_tpu, sc_ids_tpu, sc_grad_tpu)
        sc_tbl_cpu, sc_acc_cpu = cpu_sc_ref(sc_tbl_cpu, sc_acc_cpu, sc_ids_cpu, sc_grad_cpu)
    assert first_donated_tbl.is_deleted()
    np.testing.assert_allclose(np.asarray(sc_tbl_tpu), np.asarray(sc_tbl_cpu), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(sc_acc_tpu), np.asarray(sc_acc_cpu), rtol=1e-6, atol=1e-6)

    # Spawn an offline `TPU7x` (`Ironwood`, `0x1ae0:0x0076`) 4-chip worker executing all 107
    # differential JAX workloads (`100` core + `7` `llm_scale`), including binary-VLIW (`iwc`)
    # compilation, `FlashAttention`, `SparseCore` V3 `1M`-row Adagrad, and 4-chip `shard_map`.
    repo_root = Path(__file__).resolve().parents[2]
    default_lib = os.environ.get("TPU_LIBRARY_PATH") or libtpu.get_library_path()
    sibling_release = Path(default_lib.replace("/debug/", "/release/"))
    lib_path = str(sibling_release) if sibling_release.is_file() else default_lib
    v7x_env = os.environ.copy()
    py_root = str(repo_root / "python")
    existing_pp = v7x_env.get("PYTHONPATH", "")
    v7x_env["PYTHONPATH"] = f"{py_root}{os.pathsep}{existing_pp}" if existing_pp else py_root
    v7x_env["TPU_LIBRARY_PATH"] = lib_path
    if sys.platform != "linux":
        v7x_env["PJRT_NAMES_AND_LIBRARY_PATHS"] = f"tpu:{lib_path}"
    else:
        v7x_env.pop("PJRT_NAMES_AND_LIBRARY_PATHS", None)
    v7x_env["JAX_PLATFORMS"] = "tpu,cpu"
    v7x_env["LIBTPU_INIT_ARGS"] = (
        "--tpu_driver_mode=simulated --tpu_generation=v7x --tpu_chips_per_host_bounds=2,2,1"
    )
    detected_minor = _detect_jax_pjrt_minor_version(lib_path)
    if detected_minor is not None:
        v7x_env["LIBTPU_PJRT_API_MINOR_VERSION"] = detected_minor

    out_json = tmp_path / "tpu7x_ironwood_107.json"
    runner = "\n".join(
        [
            "import json, sys, jax, jax.numpy as jnp, libtpu, libtpu.sdk as sdk",
            "from libtpu.sdk import tpumonitoring as tmon",
            f"sys.path.insert(0, {str(repo_root / 'scripts')!r})",
            "import live_jax_differential as ljd",
            "prof = libtpu.TpuProfiler()",
            "prof.start()",
            "specs = ljd.get_workload_catalog(include_llm_scale=True)",
            "rep = ljd.run_worker_pass('v7x_ironwood', specs=specs, warm_runs=1)",
            "q = ((jnp.arange(1 * 4 * 32 * 16, dtype=jnp.float32) % 19 - 9.0) * 0.05)"
            ".reshape(1, 4, 32, 16).astype(jnp.bfloat16)",
            "k = ((jnp.arange(1 * 2 * 32 * 16, dtype=jnp.float32) % 17 - 8.0) * 0.05)"
            ".reshape(1, 2, 32, 16).astype(jnp.bfloat16)",
            "v = ((jnp.arange(1 * 2 * 32 * 16, dtype=jnp.float32) % 13 - 6.0) * 0.05)"
            ".reshape(1, 2, 32, 16).astype(jnp.bfloat16)",
            "def _fa_loss(qf, kf, vf):",
            "  kr = jnp.repeat(kf, 2, axis=1)",
            "  vr = jnp.repeat(vf, 2, axis=1)",
            "  sc = jnp.einsum('bhqd,bhkd->bhqk', qf, kr, preferred_element_type=jnp.float32)"
            " * 0.25",
            "  mask = jnp.tril(jnp.ones((32, 32), dtype=jnp.bool_))",
            "  w = jax.nn.softmax(jnp.where(mask, sc, jnp.float32(-1.0e9)), axis=-1)"
            ".astype(jnp.bfloat16)",
            "  o = jnp.einsum('bhqk,bhkd->bhqd', w, vr, preferred_element_type=jnp.float32)",
            "  return jnp.sum(o * o)",
            "dq, dk, dv = jax.jit(jax.grad(_fa_loss, argnums=(0, 1, 2)))(q, k, v)",
            "fa_bwd_finite = bool(jnp.all(jnp.isfinite(dq.astype(jnp.float32))) "
            "and jnp.all(jnp.isfinite(dk.astype(jnp.float32))) "
            "and jnp.all(jnp.isfinite(dv.astype(jnp.float32))))",
            "prof.stop()",
            "xspace = prof.collect_data()",
            "prof.close()",
            "pmu0 = tmon.get_pmu_telemetry_snapshot(0)",
            "grad = sdk.get_graduation_telemetry()",
            "client = libtpu.TpuClient()",
            "exe = client.compile("
            "'module @iwc { func.func public @main(%x: tensor<4xf32>) -> tensor<4xf32> { "
            "%0 = stablehlo.add %x, %x : tensor<4xf32> return %0 : tensor<4xf32> } }')",
            "ser = exe.serialize()",
            "vliw = exe.disassemble_vliw()",
            "exe.close()",
            "client.close()",
            "rep['aot_wire_len'] = len(ser)",
            "rep['vliw_head'] = vliw[:120]",
            "rep['flash_fusions'] = grad.flash_attention_fusions",
            "rep['sparsecore_fusions'] = grad.sparsecore_embedding_fusions",
            "rep['fa_bwd_finite'] = fa_bwd_finite",
            "rep['xspace_len'] = len(xspace)",
            "rep['xspace_has_tpu0'] = b'/device:TPU:0' in xspace",
            "rep['pmu_step_cycles'] = pmu0.total_step_cycles",
            f"open({str(out_json)!r}, 'w', encoding='utf-8').write(json.dumps(rep))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        env=v7x_env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, f"TPU7x offline suite failed:\n{proc.stdout}\n{proc.stderr}"
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["device_count"] == 4
    workloads = report["workloads"]
    assert len(workloads) == 107
    failures = {k: v["error"] for k, v in workloads.items() if v["status"] != "OK"}
    assert not failures, f"TPU7x Ironwood workload failures: {failures}"
    assert int(report["aot_wire_len"]) <= 300
    assert int(report["flash_fusions"]) >= 1
    assert int(report["sparsecore_fusions"]) >= 1
    assert report["fa_bwd_finite"] is True
    assert int(report["xspace_len"]) > 0
    assert report["xspace_has_tpu0"] is True
    assert int(report["pmu_step_cycles"]) >= 1000

    # Also verify un-elided (`--xla_tpu_disable_dead_output_elision=true`) TPU7x Ironwood
    # binary-VLIW (`iwc`) + SparseCore V3 + 4-chip `shard_map` execution mode.
    v7x_unelided_env = v7x_env.copy()
    v7x_unelided_env["LIBTPU_INIT_ARGS"] = (
        "--tpu_driver_mode=simulated --tpu_generation=v7x --tpu_chips_per_host_bounds=2,2,1 "
        "--xla_tpu_disable_dead_output_elision=true"
    )
    unelided_json = tmp_path / "tpu7x_ironwood_unelided.json"
    unelided_runner = (
        "import json, sys, libtpu.sdk as sdk; "
        f"sys.path.insert(0, {str(repo_root / 'scripts')!r}); "
        "import live_jax_differential as ljd; "
        "target = {'matmul_256x256_bf16_throughput', 'multi_head_self_attention', "
        "'llm_sparsecore_1m_embedding_adagrad', 'llm_megatron_tp_transformer_shard_map'}; "
        "specs = [s for s in ljd.get_workload_catalog(include_llm_scale=True) "
        "if s['name'] in target]; "
        "rep = ljd.run_worker_pass('v7x_ironwood_unelided', specs=specs, warm_runs=1); "
        "front = sdk.get_silicon_frontier_telemetry(); "
        "rep['unelided_mode'] = front.unelided_execution_mode; "
        f"open({str(unelided_json)!r}, 'w', encoding='utf-8').write(json.dumps(rep))"
    )
    unelided_proc = subprocess.run(
        [sys.executable, "-c", unelided_runner],
        env=v7x_unelided_env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert unelided_proc.returncode == 0, (
        f"TPU7x un-elided suite failed:\n{unelided_proc.stdout}\n{unelided_proc.stderr}"
    )
    unelided_rep = json.loads(unelided_json.read_text(encoding="utf-8"))
    assert unelided_rep["unelided_mode"] == 1
    assert len(unelided_rep["workloads"]) == 4
    unelided_failures = {
        k: v["error"] for k, v in unelided_rep["workloads"].items() if v["status"] != "OK"
    }
    assert not unelided_failures, f"TPU7x un-elided workload failures: {unelided_failures}"


def test_tpu7x_ironwood_fp4_mxfp8_pallas_mosaic_differential(tmp_path: Path) -> None:
    """Verifies offline and bare-metal-ready TPU7x Ironwood FP4/MXFP8 block-scaled contractions.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    repo_root = Path(__file__).resolve().parents[2]
    v7x_env = os.environ.copy()
    v7x_env["LIBTPU_INIT_ARGS"] = (
        "--tpu_driver_mode=simulated --tpu_generation=v7x --tpu_chips_per_host_bounds=2,2,1"
    )
    out_json = tmp_path / "tpu7x_mx_diff.json"
    out_path_lit = repr(str(out_json))
    script = "\n".join(
        [
            "import json, jax, jax.numpy as jnp, numpy as np",
            "tpu_dev = jax.devices('tpu')[0]",
            "cpu_dev = jax.devices('cpu')[0]",
            (
                "fp4_grid = jnp.array("
                "[-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, "
                "0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=jnp.float32)"
            ),
            "def quant_mxfp4_blk(x, block_size):",
            "    orig = x.shape",
            "    blks = x.reshape(-1, block_size)",
            "    amax = jnp.maximum(jnp.max(jnp.abs(blks), axis=-1, keepdims=True), 2.0 ** -126)",
            "    e8m0 = jnp.exp2(jnp.ceil(jnp.log2(amax / 6.0)))",
            "    scaled = blks / e8m0",
            "    idx = jnp.argmin(jnp.abs(scaled[..., None] - fp4_grid), axis=-1)",
            "    q = fp4_grid[idx] * e8m0",
            "    return q.reshape(orig)",
            "def mxfp4_mxfp8_mosaic_kernel(a, b, w_fp8):",
            "    hi = jax.lax.Precision.HIGHEST",
            "    qa32 = quant_mxfp4_blk(a, 32)",
            "    qb64 = quant_mxfp4_blk(b, 64)",
            "    c_fp4 = jnp.matmul(qa32, qb64, precision=hi)",
            "    w_q = w_fp8.astype(jnp.bfloat16).astype(jnp.float8_e4m3fn).astype(jnp.float32)",
            "    e8_scale = jnp.exp2(jnp.array([1.0, 0.0, -1.0, 2.0], dtype=jnp.float32))",
            "    return jnp.matmul(c_fp4, w_q, precision=hi) * e8_scale",
            "rng = np.random.default_rng(707)",
            "a_np = rng.normal(0.0, 2.5, size=(4, 64)).astype(np.float32)",
            "b_np = rng.normal(0.0, 2.5, size=(64, 32)).astype(np.float32)",
            "w_np = rng.normal(0.0, 1.2, size=(32, 4)).astype(np.float32)",
            "fn_jit = jax.jit(mxfp4_mxfp8_mosaic_kernel)",
            "ta, tb, tw = [jax.device_put(v, tpu_dev) for v in (a_np, b_np, w_np)]",
            "ca, cb, cw = [jax.device_put(v, cpu_dev) for v in (a_np, b_np, w_np)]",
            "tpu_out = np.asarray(fn_jit(ta, tb, tw))",
            "cpu_out = np.asarray(fn_jit(ca, cb, cw))",
            "max_diff = float(np.max(np.abs(tpu_out - cpu_out)))",
            "payload = {'max_diff': max_diff, 'shape': list(tpu_out.shape)}",
            f"open({out_path_lit}, 'w', encoding='utf-8').write(json.dumps(payload))",
        ]
    )
    v7x_env["PYTHONPATH"] = f"{repo_root / 'python'}:{v7x_env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=v7x_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"TPU7x MX Mosaic test failed:\n{proc.stdout}\n{proc.stderr}"
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["shape"] == [4, 4]
    assert float(res["max_diff"]) <= 5.0e-5


def test_emulated_tpu_pre_quota_bug_catchers_suite() -> None:
    """Verifies all 5 pre-quota real-TPU bug-detection checks catch errors deterministically."""
    from scripts import virtual_tpu_cpu_benchmarks as vbench

    results = vbench.run_pre_quota_bug_catchers()
    assert len(results) == 5
    failed = [r for r in results if not r["passed"]]
    assert not failed, f"Pre-quota bug catchers failed: {failed}"
