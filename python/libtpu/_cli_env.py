"""Zero-code drop-in CLI environment bootstrap & introspection (`python -m libtpu`)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shlex
import subprocess
import sys
from collections.abc import Callable, MutableMapping, Sequence
from typing import Final, TypedDict

from libtpu.sdk._simd_diagnostics import (
    GENERATION_DEFAULT_HBM_BYTES,
    SIMD_ISA_LEVEL_NAMES,
    HostSimdCapabilitiesDict,
    get_host_simd_capabilities,
    parse_init_args_topology_and_quota,
)

SUPPORTED_FRAMEWORKS: Final[tuple[str, ...]] = (
    "auto",
    "jax",
    "sglang-jax",
    "sglang-torchtpu",
    "vllm-jax",
    "vllm-torchtpu",
    "maxtext",
    "tunix",
    "tokamax",
    "pytorch",
    "torchtpu",
    "tensorflow",
    "keras",
)

SUPPORTED_SHELLS: Final[tuple[str, ...]] = (
    "sh",
    "fish",
    "powershell",
    "cmd",
    "json",
)

VALID_HOST_ISAS: Final[frozenset[str]] = frozenset({"auto", *SIMD_ISA_LEVEL_NAMES.values()})


class LibTpuRuntimeInfoDict(TypedDict):
    """Structured runtime and host SIMD report emitted by `python -m libtpu --info-json`."""

    library_path: str
    version: str
    pjrt_api_version: str
    execution_backend: str
    pci_attachment: str
    compute_provenance: str
    active_simd_isa: str
    physical_simd_isa: str
    host_os_arch: str
    host_logical_cores: int
    active_gemm_workers: int
    tpu_generation: str
    virtual_topology: str
    virtual_chip_count: int
    subteam_threads_per_chip: int
    emulated_hbm_quota_bytes: int
    emulated_hbm_quota_mib: int
    uses_fused_bf16_pair_gemm: bool


def validate_topology_string(topology: str) -> tuple[int, int, int]:
    """Validates an `"X,Y,Z"` 3D torus chip-bounds string.

    Args:
        topology: Comma-separated 3D chip bounds (e.g., `"2,2,1"` or `"2,2,2"`).

    Returns:
        Validated `(x, y, z)` positive integer tuple.

    Raises:
        ValueError: If `topology` is not three comma-separated positive integers.
    """
    parts = [part.strip() for part in topology.split(",")]
    if len(parts) != 3 or not all(part.isdigit() and int(part) >= 1 for part in parts):
        raise ValueError(
            f"topology must be three positive comma-separated integers 'X,Y,Z', got {topology!r}"
        )
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def merge_libtpu_init_flags(
    existing_init_args: str,
    *,
    generation: str | None = None,
    topology: str | None = None,
    emulated_hbm_limit_mib: int | None = None,
    virtual_chip_threads: str | None = None,
    host_isa: str | None = None,
) -> str:
    """Merges structured TPU emulation flags into an existing `LIBTPU_INIT_ARGS` string.

    Args:
        existing_init_args: Current `LIBTPU_INIT_ARGS` whitespace-separated flag string.
        generation: Optional TPU generation (`"v2"`..`"v7x"`).
        topology: Optional `"X,Y,Z"` virtual chip bounds per host.
        emulated_hbm_limit_mib: Optional per-chip emulated HBM cap in MiB (`>= 1`).
        virtual_chip_threads: Optional `"auto"` or positive integer thread budget per chip.
        host_isa: Optional `--xla_tpu_host_isa` override (`"auto"`, `"scalar_portable"`, etc.).

    Returns:
        Updated whitespace-joined `LIBTPU_INIT_ARGS` string.

    Raises:
        ValueError: If any supplied flag value fails domain validation.
    """
    overrides: dict[str, str] = {}
    if generation is not None:
        norm_gen = generation.strip().lower()
        if norm_gen not in GENERATION_DEFAULT_HBM_BYTES:
            raise ValueError(
                f"Unsupported TPU generation {generation!r}; expected one of "
                f"{sorted(GENERATION_DEFAULT_HBM_BYTES)}"
            )
        overrides["--tpu_generation"] = norm_gen
    if topology is not None:
        tx, ty, tz = validate_topology_string(topology)
        overrides["--tpu_chips_per_host_bounds"] = f"{tx},{ty},{tz}"
    if emulated_hbm_limit_mib is not None:
        if emulated_hbm_limit_mib < 1:
            raise ValueError(f"emulated_hbm_limit_mib must be >= 1, got {emulated_hbm_limit_mib}")
        overrides["--xla_tpu_emulated_hbm_limit_mib"] = str(emulated_hbm_limit_mib)
    if virtual_chip_threads is not None:
        vct = virtual_chip_threads.strip()
        if vct != "auto" and (not vct.isdigit() or not (1 <= int(vct) <= 64)):
            raise ValueError(
                "virtual_chip_threads must be 'auto' or an integer in 1..=64, "
                f"got {virtual_chip_threads!r}"
            )
        overrides["--xla_tpu_virtual_chip_threads"] = vct
    if host_isa is not None:
        norm_isa = host_isa.strip().lower()
        if norm_isa not in VALID_HOST_ISAS:
            raise ValueError(
                f"Unsupported host_isa {host_isa!r}; expected one of {sorted(VALID_HOST_ISAS)}"
            )
        overrides["--xla_tpu_host_isa"] = norm_isa

    kept: list[str] = []
    for token in existing_init_args.split():
        prefix = token.split("=", 1)[0]
        if prefix not in overrides:
            kept.append(token)
    for flag_key, flag_val in overrides.items():
        kept.append(f"{flag_key}={flag_val}")
    return " ".join(kept)


def negotiate_jaxlib_pjrt_minor_in_env(env: MutableMapping[str, str]) -> None:
    """Sets `LIBTPU_PJRT_API_MINOR_VERSION=54` in `env` when legacy `jaxlib <= 0.4` is installed.

    Args:
        env: Target environment mapping to inspect and update.
    """
    if "LIBTPU_PJRT_API_MINOR_VERSION" in env:
        return
    try:
        raw_ver = importlib.metadata.version("jaxlib")
    except importlib.metadata.PackageNotFoundError:
        return
    nums = [int(part) for part in raw_ver.split(".")[:2] if part.isdigit()]
    if len(nums) >= 2 and (nums[0], nums[1]) <= (0, 4):
        env["LIBTPU_PJRT_API_MINOR_VERSION"] = "54"


def apply_library_env_configuration(
    env: MutableMapping[str, str],
    resolve_library_path: Callable[[], str],
    *,
    for_jax: bool = False,
    for_torchtpu: bool = False,
    for_tensorflow: bool = False,
    for_keras: bool = False,
    generation: str | None = None,
    topology: str | None = None,
    emulated_hbm_limit_mib: int | None = None,
    virtual_chip_threads: str | None = None,
    host_isa: str | None = None,
    set_jax_platforms: bool = False,
) -> str:
    """Populates `env` with `libtpu-rs` drop-in plugin paths and optional `LIBTPU_INIT_ARGS`.

    Args:
        env: Mutable environment dictionary (typically `os.environ`).
        resolve_library_path: Zero-argument callable returning the bundled `libtpu` binary path.
        for_jax: Enables JAX / Pallas / MaxText / SGLang-JAX / vLLM-JAX environment setup.
        for_torchtpu: Enables PyTorch + `torch_tpu` environment setup.
        for_tensorflow: Enables TensorFlow `TFNPD_InitPlugin` environment setup.
        for_keras: Enables Keras 3 (`KERAS_BACKEND=jax` + JAX TPU) environment setup.
        generation: Optional `--tpu_generation` override (`"v5e"`, `"v6e"`, `"v7x"`, etc.).
        topology: Optional `--tpu_chips_per_host_bounds` `"X,Y,Z"` override (e.g. `"2,2,1"`).
        emulated_hbm_limit_mib: Optional `--xla_tpu_emulated_hbm_limit_mib` cap in MiB.
        virtual_chip_threads: Optional `--xla_tpu_virtual_chip_threads` budget
            (`"auto"` or `"1"`..`"64"`).
        host_isa: Optional `--xla_tpu_host_isa` SIMD micro-kernel override.
        set_jax_platforms: When `True` and `for_jax or for_keras`, sets `JAX_PLATFORMS=tpu`.

    Returns:
        Active `TPU_LIBRARY_PATH` filesystem path string.
    """
    existing = env.get("TPU_LIBRARY_PATH")
    path = existing if existing else resolve_library_path()
    if not existing:
        env["TPU_LIBRARY_PATH"] = path
    env.setdefault("PJRT_NAMES_AND_LIBRARY_PATHS", f"tpu:{path}")
    eff_jax = for_jax or for_keras
    if eff_jax or for_torchtpu or for_tensorflow:
        env.pop("PJRT_TPU_LIBRARY_PATH", None)
    if for_keras:
        env.setdefault("KERAS_BACKEND", "jax")
    if eff_jax:
        negotiate_jaxlib_pjrt_minor_in_env(env)
        if set_jax_platforms:
            env["JAX_PLATFORMS"] = "tpu"
    if for_tensorflow:
        env.setdefault("TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH", path)

    if any(
        opt is not None
        for opt in (
            generation,
            topology,
            emulated_hbm_limit_mib,
            virtual_chip_threads,
            host_isa,
        )
    ):
        env["LIBTPU_INIT_ARGS"] = merge_libtpu_init_flags(
            env.get("LIBTPU_INIT_ARGS", ""),
            generation=generation,
            topology=topology,
            emulated_hbm_limit_mib=emulated_hbm_limit_mib,
            virtual_chip_threads=virtual_chip_threads,
            host_isa=host_isa,
        )
    return path


def build_framework_env_exports(
    resolve_library_path: Callable[[], str],
    *,
    framework: str = "auto",
    generation: str | None = None,
    topology: str | None = None,
    emulated_hbm_limit_mib: int | None = None,
    virtual_chip_threads: str | None = None,
    host_isa: str | None = None,
    base_env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Computes the environment variable dictionary to launch `framework` on `libtpu-rs`.

    Args:
        resolve_library_path: Callable returning the compiled `libtpu` shared library path.
        framework: Target stack name from `SUPPORTED_FRAMEWORKS`.
        generation: Optional TPU generation (`"v5e"`, `"v6e"`, `"v7x"`, etc.).
        topology: Optional `"X,Y,Z"` virtual chip bounds.
        emulated_hbm_limit_mib: Optional per-chip emulated HBM cap in MiB.
        virtual_chip_threads: Optional virtual chip thread budget (`"auto"` or `"1"`..`"64"`).
        host_isa: Optional SIMD ISA level override.
        base_env: Optional baseline environment mapping (defaults to a copy of `os.environ`).

    Returns:
        Ordered dictionary of environment variable names to values to export.

    Raises:
        ValueError: If `framework` is not in `SUPPORTED_FRAMEWORKS`.
    """
    fw = framework.strip().lower()
    if fw not in SUPPORTED_FRAMEWORKS:
        raise ValueError(f"Unsupported --for={framework!r}; expected one of {SUPPORTED_FRAMEWORKS}")
    is_jax = fw in (
        "auto",
        "jax",
        "sglang-jax",
        "vllm-jax",
        "maxtext",
        "tunix",
        "tokamax",
    )
    is_torchtpu = fw in ("auto", "pytorch", "torchtpu", "sglang-torchtpu", "vllm-torchtpu")
    is_tf = fw in ("auto", "tensorflow")
    is_keras = fw == "keras"

    working_env: dict[str, str] = dict(base_env if base_env is not None else os.environ)
    working_env.pop("TPU_LIBRARY_PATH", None)
    working_env.pop("PJRT_NAMES_AND_LIBRARY_PATHS", None)
    working_env.pop("TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH", None)

    path = apply_library_env_configuration(
        working_env,
        resolve_library_path,
        for_jax=is_jax,
        for_torchtpu=is_torchtpu,
        for_tensorflow=is_tf,
        for_keras=is_keras,
        generation=generation,
        topology=topology,
        emulated_hbm_limit_mib=emulated_hbm_limit_mib,
        virtual_chip_threads=virtual_chip_threads,
        host_isa=host_isa,
        set_jax_platforms=(is_jax or is_keras) and fw != "auto",
    )

    exports: dict[str, str] = {
        "TPU_LIBRARY_PATH": path,
        "PJRT_NAMES_AND_LIBRARY_PATHS": working_env["PJRT_NAMES_AND_LIBRARY_PATHS"],
    }
    if "TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH" in working_env:
        exports["TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH"] = working_env[
            "TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH"
        ]
    if "KERAS_BACKEND" in working_env and is_keras:
        exports["KERAS_BACKEND"] = working_env["KERAS_BACKEND"]
    if "JAX_PLATFORMS" in working_env and (is_jax or is_keras) and fw != "auto":
        exports["JAX_PLATFORMS"] = working_env["JAX_PLATFORMS"]
    if "LIBTPU_PJRT_API_MINOR_VERSION" in working_env:
        exports["LIBTPU_PJRT_API_MINOR_VERSION"] = working_env["LIBTPU_PJRT_API_MINOR_VERSION"]
    if working_env.get("LIBTPU_INIT_ARGS", "").strip():
        exports["LIBTPU_INIT_ARGS"] = working_env["LIBTPU_INIT_ARGS"]
    return exports


def format_env_exports(exports: dict[str, str], shell: str = "sh") -> str:
    """Formats `exports` in the requested shell syntax (`sh`, `fish`, `powershell`, `cmd`, `json`).

    Args:
        exports: Ordered mapping of environment variable names to values.
        shell: Target export syntax from `SUPPORTED_SHELLS`.

    Returns:
        Ready-to-evaluate multi-line shell snippet or JSON object string.

    Raises:
        ValueError: If `shell` is not in `SUPPORTED_SHELLS`.
    """
    syntax = shell.strip().lower()
    if syntax not in SUPPORTED_SHELLS:
        raise ValueError(f"Unsupported --shell={shell!r}; expected one of {SUPPORTED_SHELLS}")
    if syntax == "json":
        return json.dumps(exports, indent=2, sort_keys=True)
    lines: list[str] = []
    for key, val in exports.items():
        if syntax == "sh":
            lines.append(f"export {key}={shlex.quote(val)}")
        elif syntax == "fish":
            escaped = val.replace("\\", "\\\\").replace("'", "\\'")
            lines.append(f"set -gx {key} '{escaped}';")
        elif syntax == "powershell":
            ps_escaped = val.replace("'", "''")
            lines.append(f"$Env:{key} = '{ps_escaped}'")
        else:
            lines.append(f'set "{key}={val}"')
    return "\n".join(lines)


def collect_runtime_info(
    resolve_library_path: Callable[[], str],
    version: str,
    *,
    caps_override: HostSimdCapabilitiesDict | None = None,
) -> LibTpuRuntimeInfoDict:
    """Builds a structured `LibTpuRuntimeInfoDict` describing active `libtpu-rs` and SIMD state.

    Args:
        resolve_library_path: Callable returning the active `libtpu` binary path.
        version: Active `libtpu.__version__` string.
        caps_override: Optional pre-queried `HostSimdCapabilitiesDict` for unit testing.

    Returns:
        Populated `LibTpuRuntimeInfoDict`.
    """
    lib_path = os.environ.get("TPU_LIBRARY_PATH") or resolve_library_path()
    caps = caps_override if caps_override is not None else get_host_simd_capabilities()
    gen, topo, quota_bytes = parse_init_args_topology_and_quota()
    eff_quota = int(caps["emulated_hbm_quota_bytes"]) or quota_bytes
    from libtpu import TpuError
    from libtpu.sdk.diagnostics import query_execution_backend

    try:
        prov_rep = query_execution_backend()
        pci_att = prov_rep["pci_attachment"]
        comp_prov = prov_rep["compute_provenance"]
    except TpuError:
        pci_att = "OfflineUnattached"
        comp_prov = "HostCpuSimdRuntime"
    return {
        "library_path": lib_path,
        "version": version,
        "pjrt_api_version": "0.120",
        "execution_backend": caps["execution_backend"],
        "pci_attachment": pci_att,
        "compute_provenance": comp_prov,
        "active_simd_isa": caps["simd_isa_name"],
        "physical_simd_isa": caps["physical_simd_isa_name"],
        "host_os_arch": f"{platform.system()} {platform.machine()}",
        "host_logical_cores": max(1, os.cpu_count() or 1),
        "active_gemm_workers": int(caps["active_gemm_workers"]),
        "tpu_generation": gen,
        "virtual_topology": f"{topo[0]},{topo[1]},{topo[2]}",
        "virtual_chip_count": int(caps["virtual_chip_count"]),
        "subteam_threads_per_chip": int(caps["subteam_threads_per_chip"]),
        "emulated_hbm_quota_bytes": eff_quota,
        "emulated_hbm_quota_mib": eff_quota // (1024 * 1024),
        "uses_fused_bf16_pair_gemm": bool(caps["uses_fused_bf16_pair_gemm"]),
    }


def build_cli_parser() -> argparse.ArgumentParser:
    """Constructs the `python -m libtpu` CLI `ArgumentParser`.

    Returns:
        Configured `argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="python -m libtpu",
        description=(
            "Zero-code environment bootstrap, host SIMD introspection, and child-process "
            "launcher for libtpu-rs across physical Cloud TPUs and CPU/Apple-Silicon emulation."
        ),
    )
    parser.add_argument(
        "--print-env",
        action="store_true",
        help="Emit shell/JSON environment variable exports for drop-in framework activation.",
    )
    parser.add_argument(
        "--shell",
        default="sh",
        choices=SUPPORTED_SHELLS,
        help="Export syntax for --print-env (sh, fish, powershell, cmd, json).",
    )
    parser.add_argument(
        "--for",
        dest="framework",
        default="auto",
        choices=SUPPORTED_FRAMEWORKS,
        help="Target framework or serving engine preset.",
    )
    parser.add_argument(
        "--generation",
        default=None,
        help="Target Cloud TPU generation (v2, v3, v4, v5e, v5p, v6e, v7x).",
    )
    parser.add_argument(
        "--topology",
        default=None,
        help="Virtual or per-host 3D chip bounds 'X,Y,Z' (e.g. '2,2,1').",
    )
    parser.add_argument(
        "--emulated-hbm-limit-mib",
        type=int,
        default=None,
        help="Optional per-chip emulated HBM cap in MiB for pre-quota OOM catching.",
    )
    parser.add_argument(
        "--virtual-chip-threads",
        default=None,
        help="Per-virtual-chip worker thread budget ('auto' or 1..64).",
    )
    parser.add_argument(
        "--host-isa",
        default=None,
        help=(
            "Optional host SIMD ISA override "
            "('auto', 'scalar_portable', 'aarch64_neon_bf16', etc.)."
        ),
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Print human-readable active library, backend, topology, and SIMD capabilities.",
    )
    parser.add_argument(
        "--info-json",
        action="store_true",
        help=(
            "Print machine-readable JSON active library, backend, topology, and SIMD capabilities."
        ),
    )
    parser.add_argument(
        "--exec",
        action="store_true",
        dest="exec_mode",
        help="Launch child command with all libtpu-rs environment variables pre-injected.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    resolve_library_path: Callable[[], str] | None = None,
    version: str = "0.0.55",
) -> int:
    """Executes the `python -m libtpu` CLI entrypoint.

    Args:
        argv: Optional CLI argument sequence (defaults to `sys.argv[1:]`).
        resolve_library_path: Optional library-path resolver override.
        version: Package version string (`"0.0.55"`).

    Returns:
        Process exit status code (`0` on success).
    """
    if resolve_library_path is None:
        import libtpu

        resolver: Callable[[], str] = libtpu.get_library_path
        pkg_ver = libtpu.__version__
    else:
        resolver = resolve_library_path
        pkg_ver = version

    raw_args = list(argv) if argv is not None else list(sys.argv[1:])
    exec_tokens: list[str] | None = None
    if "--exec" in raw_args:
        split_idx = raw_args.index("--exec")
        exec_tokens = raw_args[split_idx + 1 :]
        raw_args = raw_args[:split_idx]

    parser = build_cli_parser()
    ns = parser.parse_args(raw_args)

    exports = build_framework_env_exports(
        resolver,
        framework=str(ns.framework),
        generation=ns.generation,
        topology=ns.topology,
        emulated_hbm_limit_mib=ns.emulated_hbm_limit_mib,
        virtual_chip_threads=ns.virtual_chip_threads,
        host_isa=ns.host_isa,
    )

    if exec_tokens is not None:
        cmd_tokens = exec_tokens[1:] if (exec_tokens and exec_tokens[0] == "--") else exec_tokens
        if not cmd_tokens:
            print("error: --exec requires a command to execute", file=sys.stderr)
            return 2
        child_env = dict(os.environ)
        child_env.update(exports)
        completed = subprocess.run(cmd_tokens, env=child_env, check=False)
        return int(completed.returncode)

    if ns.print_env:
        print(format_env_exports(exports, shell=str(ns.shell)))
        return 0

    prev_init = os.environ.get("LIBTPU_INIT_ARGS")
    if "LIBTPU_INIT_ARGS" in exports:
        os.environ["LIBTPU_INIT_ARGS"] = exports["LIBTPU_INIT_ARGS"]
    try:
        info = collect_runtime_info(resolver, pkg_ver)
    finally:
        if prev_init is None:
            os.environ.pop("LIBTPU_INIT_ARGS", None)
        else:
            os.environ["LIBTPU_INIT_ARGS"] = prev_init

    if ns.info_json:
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    fused_pair = info["uses_fused_bf16_pair_gemm"]
    print(
        f"libtpu-rs v{info['version']} (PJRT_Api v{info['pjrt_api_version']})\n"
        f"  library_path           : {info['library_path']}\n"
        f"  pci_attachment         : {info['pci_attachment']}\n"
        f"  compute_provenance     : {info['compute_provenance']}\n"
        f"  execution_backend      : {info['execution_backend']}\n"
        f"  active_simd_isa        : {info['active_simd_isa']} "
        f"(physical: {info['physical_simd_isa']}, fused_bf16_pair={fused_pair})\n"
        f"  host_os_arch           : {info['host_os_arch']} "
        f"(cores={info['host_logical_cores']}, workers={info['active_gemm_workers']})\n"
        f"  virtual_tpu_topology   : {info['tpu_generation']} [{info['virtual_topology']}] "
        f"({info['virtual_chip_count']} chips, {info['subteam_threads_per_chip']} threads/chip)\n"
        f"  emulated_hbm_per_chip  : {info['emulated_hbm_quota_mib']} MiB"
    )
    return 0


__all__ = [
    "LibTpuRuntimeInfoDict",
    "SUPPORTED_FRAMEWORKS",
    "SUPPORTED_SHELLS",
    "VALID_HOST_ISAS",
    "apply_library_env_configuration",
    "build_cli_parser",
    "build_framework_env_exports",
    "collect_runtime_info",
    "format_env_exports",
    "main",
    "merge_libtpu_init_flags",
    "negotiate_jaxlib_pjrt_minor_in_env",
    "validate_topology_string",
]
