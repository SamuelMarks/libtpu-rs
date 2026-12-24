"""Host SIMD ISA & emulated-TPU capability introspection (`libtpu.sdk._simd_diagnostics`)."""

from __future__ import annotations

import ctypes
import os
import platform
from typing import Final, TypedDict

import libtpu

SIMD_ISA_LEVEL_NAMES: Final[dict[int, str]] = {
    0: "scalar_portable",
    1: "aarch64_neon",
    2: "aarch64_neon_bf16",
    3: "x86_avx2_fma",
    4: "x86_avx512_fma",
    5: "x86_avx512_bf16",
    6: "x86_avx512_fp16_fp8",
    7: "x86_amx_bf16",
}

GENERATION_DEFAULT_HBM_BYTES: Final[dict[str, int]] = {
    "v2": 8 * 1024**3,
    "v3": 16 * 1024**3,
    "v4": 32 * 1024**3,
    "v4lite": 16 * 1024**3,
    "v5e": 16 * 1024**3,
    "v5litepod": 16 * 1024**3,
    "v5p": 95 * 1024**3,
    "v6e": 32 * 1024**3,
    "v7x": 192 * 1024**3,
}


class HostSimdCapabilitiesDict(TypedDict):
    """Host SIMD and emulated-TPU capability snapshot returned by `get_host_simd_capabilities`."""

    simd_isa_level: int
    simd_isa_name: str
    physical_simd_isa_level: int
    physical_simd_isa_name: str
    active_gemm_workers: int
    virtual_chip_count: int
    subteam_threads_per_chip: int
    packed_panel_cache_entries: int
    packed_panel_cache_hits: int
    packed_panel_cache_misses: int
    emulated_hbm_quota_bytes: int
    emulated_hbm_peak_bytes: int
    execution_backend: str
    uses_fused_bf16_pair_gemm: bool


class _CLibTpuCStatus(ctypes.Structure):
    """C ABI structure matching `LibTpuCStatus` (`16` bytes on 64-bit targets)."""

    _fields_ = [
        ("code", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("message", ctypes.c_void_p),
    ]


class _CHostSimdCapabilities(ctypes.Structure):
    """C ABI structure matching `LibTpuHostSimdCapabilities` (`64` bytes)."""

    _fields_ = [
        ("simd_isa_level", ctypes.c_uint32),
        ("physical_simd_isa_level", ctypes.c_uint32),
        ("active_gemm_workers", ctypes.c_uint32),
        ("virtual_chip_count", ctypes.c_uint32),
        ("subteam_threads_per_chip", ctypes.c_uint32),
        ("packed_panel_cache_entries", ctypes.c_uint32),
        ("packed_panel_cache_hits", ctypes.c_uint64),
        ("packed_panel_cache_misses", ctypes.c_uint64),
        ("emulated_hbm_quota_bytes", ctypes.c_uint64),
        ("emulated_hbm_peak_bytes", ctypes.c_uint64),
        ("execution_backend_code", ctypes.c_uint32),
        ("uses_fused_bf16_pair_gemm", ctypes.c_uint32),
    ]


def infer_fallback_simd_isa_level(
    machine: str | None = None,
    init_args: str | None = None,
) -> tuple[int, int]:
    """Infers `(active_isa_level, physical_isa_level)` when C FFI symbol is unavailable.

    Args:
        machine: Optional `platform.machine()` architecture override.
        init_args: Optional `LIBTPU_INIT_ARGS` flag string override.

    Returns:
        Tuple of `(active_isa_discriminant, physical_isa_discriminant)`.
    """
    arch = (machine if machine is not None else platform.machine()).lower()
    if arch in ("arm64", "aarch64"):
        phys = 2
    elif arch in ("x86_64", "amd64"):
        phys = 3
    else:
        phys = 0

    raw_flags = init_args if init_args is not None else os.environ.get("LIBTPU_INIT_ARGS", "")
    name_to_code = {name: code for code, name in SIMD_ISA_LEVEL_NAMES.items()}
    active = phys
    for token in raw_flags.split():
        if token.startswith("--xla_tpu_host_isa="):
            req = token.split("=", 1)[1].strip()
            if req in name_to_code:
                active = name_to_code[req]
    return (active, phys)


def parse_init_args_topology_and_quota(
    init_args: str | None = None,
) -> tuple[str, tuple[int, int, int], int]:
    """Parses `(generation, (x, y, z), hbm_quota_bytes)` from `LIBTPU_INIT_ARGS`.

    Args:
        init_args: Optional `LIBTPU_INIT_ARGS` flag string override.

    Returns:
        Tuple of `(generation_name, topology_xyz, emulated_hbm_quota_bytes)`.
    """
    raw = init_args if init_args is not None else os.environ.get("LIBTPU_INIT_ARGS", "")
    gen = "v6e"
    topo = (1, 1, 1)
    explicit_mib: int | None = None
    for token in raw.split():
        if token.startswith("--tpu_generation="):
            cand = token.split("=", 1)[1].strip().lower()
            if cand in GENERATION_DEFAULT_HBM_BYTES:
                gen = cand
        elif token.startswith("--tpu_chips_per_host_bounds="):
            parts = [p.strip() for p in token.split("=", 1)[1].split(",")]
            if len(parts) == 3 and all(p.isdigit() and int(p) >= 1 for p in parts):
                topo = (int(parts[0]), int(parts[1]), int(parts[2]))
        elif token.startswith("--xla_tpu_emulated_hbm_limit_mib="):
            val_str = token.split("=", 1)[1].strip()
            if val_str.isdigit() and int(val_str) >= 1:
                explicit_mib = int(val_str)
    quota = (
        explicit_mib * 1024 * 1024
        if explicit_mib is not None
        else GENERATION_DEFAULT_HBM_BYTES.get(gen, 32 * 1024**3)
    )
    return (gen, topo, quota)


def _format_capabilities_from_c_struct(c_caps: _CHostSimdCapabilities) -> HostSimdCapabilitiesDict:
    """Converts a populated `_CHostSimdCapabilities` C struct into `HostSimdCapabilitiesDict`.

    Args:
        c_caps: Populated 64-byte `_CHostSimdCapabilities` structure.

    Returns:
        Normalized `HostSimdCapabilitiesDict` dictionary.
    """
    active_code = int(c_caps.simd_isa_level)
    phys_code = int(c_caps.physical_simd_isa_level)
    backend = (
        "PhysicalTpuSilicon" if int(c_caps.execution_backend_code) == 1 else "EmulatedTpuCpuSimd"
    )
    return {
        "simd_isa_level": active_code,
        "simd_isa_name": SIMD_ISA_LEVEL_NAMES.get(active_code, "scalar_portable"),
        "physical_simd_isa_level": phys_code,
        "physical_simd_isa_name": SIMD_ISA_LEVEL_NAMES.get(phys_code, "scalar_portable"),
        "active_gemm_workers": max(1, int(c_caps.active_gemm_workers)),
        "virtual_chip_count": max(1, int(c_caps.virtual_chip_count)),
        "subteam_threads_per_chip": max(1, int(c_caps.subteam_threads_per_chip)),
        "packed_panel_cache_entries": int(c_caps.packed_panel_cache_entries),
        "packed_panel_cache_hits": int(c_caps.packed_panel_cache_hits),
        "packed_panel_cache_misses": int(c_caps.packed_panel_cache_misses),
        "emulated_hbm_quota_bytes": int(c_caps.emulated_hbm_quota_bytes),
        "emulated_hbm_peak_bytes": int(c_caps.emulated_hbm_peak_bytes),
        "execution_backend": backend,
        "uses_fused_bf16_pair_gemm": bool(c_caps.uses_fused_bf16_pair_gemm),
    }


def get_host_simd_capabilities(*, cdll_override: object | None = None) -> HostSimdCapabilitiesDict:
    """Queries the active host SIMD ISA, worker sub-team budget, panel cache, and emulated HBM caps.

    Invokes `libtpu_rs_query_host_simd_capabilities` over the loaded C ABI when available and
    falls back deterministically to host-architecture + `LIBTPU_INIT_ARGS` introspection otherwise.

    Args:
        cdll_override: Optional `ctypes.CDLL`-compatible object for isolated unit testing.

    Returns:
        Strongly-typed `HostSimdCapabilitiesDict` snapshot.
    """
    cdll_obj: object | None = cdll_override
    if cdll_obj is None:
        try:
            lib_path = os.environ.get("TPU_LIBRARY_PATH") or libtpu.get_library_path()
            cdll_obj = ctypes.CDLL(lib_path)
        except OSError:
            cdll_obj = None

    fn = getattr(cdll_obj, "libtpu_rs_query_host_simd_capabilities", None)
    if fn is not None:
        fn.argtypes = [ctypes.POINTER(_CHostSimdCapabilities)]
        fn.restype = _CLibTpuCStatus
        c_snap = _CHostSimdCapabilities()
        st: _CLibTpuCStatus = fn(ctypes.byref(c_snap))
        if int(st.code) == 0:
            return _format_capabilities_from_c_struct(c_snap)

    active_code, phys_code = infer_fallback_simd_isa_level()
    _gen, topo, quota_bytes = parse_init_args_topology_and_quota()
    cores = max(1, os.cpu_count() or 1)
    chips = max(1, topo[0] * topo[1] * topo[2])
    subteam = max(1, cores // chips)
    return {
        "simd_isa_level": active_code,
        "simd_isa_name": SIMD_ISA_LEVEL_NAMES.get(active_code, "scalar_portable"),
        "physical_simd_isa_level": phys_code,
        "physical_simd_isa_name": SIMD_ISA_LEVEL_NAMES.get(phys_code, "scalar_portable"),
        "active_gemm_workers": min(cores, 32),
        "virtual_chip_count": chips,
        "subteam_threads_per_chip": subteam,
        "packed_panel_cache_entries": 0,
        "packed_panel_cache_hits": 0,
        "packed_panel_cache_misses": 0,
        "emulated_hbm_quota_bytes": quota_bytes,
        "emulated_hbm_peak_bytes": 0,
        "execution_backend": "EmulatedTpuCpuSimd",
        "uses_fused_bf16_pair_gemm": active_code in (2, 3, 4, 5, 6, 7),
    }


__all__ = [
    "GENERATION_DEFAULT_HBM_BYTES",
    "HostSimdCapabilitiesDict",
    "SIMD_ISA_LEVEL_NAMES",
    "get_host_simd_capabilities",
    "infer_fallback_simd_isa_level",
    "parse_init_args_topology_and_quota",
]
