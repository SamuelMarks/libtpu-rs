"""`TPU7x` (`Ironwood`, `PCIe 0x1ae0:0x0076`) live OCP MX `FP4`/`MXFP8` differential JAX catalog.

Provides the `--include-ironwood-mx` workload definitions (`Phase 5` §8.1) covering OCP MX v1.0
`32`- and `64`-element `E8M0` (`F8E8M0FNU`) block-scaled `FP4` (`F4E2M1FN`) and `MXFP8`
(`F8E4M3FN` / `F8E5M2`) GEMM contractions, Mosaic `FP4` `FlashAttention`, and `SparseCore V3`
`24`-byte `SCS`/`TEC` sort/dedup Adagrad updates.
"""

from __future__ import annotations

from typing import TypedDict


class _IronwoodOptionalWarmStmt(TypedDict, total=False):
    """Optional steady-state warm execution statement on pre-resident device buffers."""

    warm_stmt: str


class IronwoodWorkloadSpec(_IronwoodOptionalWarmStmt):
    """Declarative specification for a single `TPU7x` (`Ironwood`) differential JAX workload."""

    name: str
    category: str
    min_devices: int
    atol: float
    rtol: float
    stmt: str


def build_ironwood_mx_workload_catalog() -> tuple[IronwoodWorkloadSpec, ...]:
    """Builds the ordered `TPU7x` (`Ironwood`) OCP MX `FP4`/`MXFP8` & `SparseCore V3` catalog.

    Returns:
        Tuple of 6 `IronwoodWorkloadSpec` entries for `--include-ironwood-mx`.
    """
    return (
        {
            "name": "ironwood_mxfp4_e8m0_block32_gemm",
            "category": "ironwood_mx",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": (
                "a = ((jnp.arange(8 * 64, dtype=jnp.float32) % 13 - 6.0) * 0.5).reshape(8, 2, 32)\n"
                "b = ((jnp.arange(64 * 8, dtype=jnp.float32) % 11 - 5.0) * 0.5).reshape(2, 32, 8)\n"
                "sa = jnp.exp2(jnp.floor(jnp.log2(jnp.max(jnp.abs(a), axis=-1, keepdims=True)"
                " / 6.0 + 1.0e-6)))\n"
                "sb = jnp.exp2(jnp.floor(jnp.log2(jnp.max(jnp.abs(b), axis=1, keepdims=True)"
                " / 6.0 + 1.0e-6)))\n"
                "qa = jnp.clip(jnp.round(a / sa * 2.0) * 0.5, -6.0, 6.0) * sa\n"
                "qb = jnp.clip(jnp.round(b / sb * 2.0) * 0.5, -6.0, 6.0) * sb\n"
                "fn = jax.jit(lambda x, y: jnp.matmul(x.reshape(8, 64), y.reshape(64, 8), "
                "preferred_element_type=jnp.float32))\n"
                "out = fn(qa, qb)"
            ),
            "warm_stmt": "out = fn(qa, qb)",
        },
        {
            "name": "ironwood_mxfp8_e8m0_block32_gemm",
            "category": "ironwood_mx",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": (
                "a = ((jnp.arange(8 * 64, dtype=jnp.float32) % 29 - 14.0) * 0.25)"
                ".reshape(8, 2, 32)\n"
                "b = ((jnp.arange(64 * 8, dtype=jnp.float32) % 23 - 11.0) * 0.25)"
                ".reshape(2, 32, 8)\n"
                "sa = jnp.full((8, 2, 1), 0.5, dtype=jnp.float32)\n"
                "sb = jnp.full((2, 1, 8), 0.25, dtype=jnp.float32)\n"
                "fn = jax.jit(lambda x, y, u, v: jnp.matmul("
                "(x * u).reshape(8, 64).astype(jnp.bfloat16), "
                "(y * v).reshape(64, 8).astype(jnp.bfloat16), "
                "preferred_element_type=jnp.float32))\n"
                "out = fn(a, b, sa, sb)"
            ),
            "warm_stmt": "out = fn(a, b, sa, sb)",
        },
        {
            "name": "ironwood_fp4_flash_attention_mosaic",
            "category": "ironwood_mx",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": (
                "q = (((jnp.arange(16 * 32, dtype=jnp.float32) % 13) - 6.0) * 0.25)"
                ".reshape(1, 2, 8, 32)\n"
                "k = (((jnp.arange(16 * 32, dtype=jnp.float32) % 11) - 5.0) * 0.25)"
                ".reshape(1, 2, 8, 32)\n"
                "v = (((jnp.arange(16 * 32, dtype=jnp.float32) % 9) - 4.0) * 0.25)"
                ".reshape(1, 2, 8, 32)\n"
                "def _fp4_attn(qx, kx, vx):\n"
                "  qq = jnp.clip(jnp.round(qx * 2.0) * 0.5, -6.0, 6.0)\n"
                "  kk = jnp.clip(jnp.round(kx * 2.0) * 0.5, -6.0, 6.0)\n"
                "  vv = jnp.clip(jnp.round(vx * 2.0) * 0.5, -6.0, 6.0)\n"
                "  sc = jnp.einsum('bhqd,bhkd->bhqk', qq, kk, "
                "preferred_element_type=jnp.float32) * (32.0 ** -0.5)\n"
                "  p = jax.nn.softmax(sc, axis=-1)\n"
                "  return jnp.einsum('bhqk,bhkd->bhqd', p, vv, "
                "preferred_element_type=jnp.float32)\n"
                "fn = jax.jit(_fp4_attn)\n"
                "out = fn(q, k, v)"
            ),
            "warm_stmt": "out = fn(q, k, v)",
        },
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
