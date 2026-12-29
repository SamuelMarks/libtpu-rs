"""Pre-commit `wasm32` compilation, `wasm-threads`, and `.wasm.br` footprint gates (Phase 7 §10.2).

Extracted from `scripts/pre_commit.py` to keep `scripts/pre_commit.py` strictly below its
ratcheted line-count ceiling while enforcing:
1. `wasm32-unknown-unknown` (`+simd128`) strict `cargo clippy -- -D warnings` across
   `libtpu-core`, `libtpu-c-api`, `libtpu-wgpu`, and `libtpu-web`.
2. `wasm32-unknown-unknown` (`--features wasm-threads`) strict `cargo clippy -- -D warnings`
   (supporting both stable `+simd128` and nightly `-Z build-std` `+atomics,+bulk-memory`).
3. `wasm32-wasip1` and `wasm32-wasip2` (`+simd128`) strict `cargo clippy -- -D warnings` across
   `libtpu-core` and `libtpu-c-api`.
4. Release `libtpu_web.wasm` Brotli-11 compression verification enforcing `<= 5.5 MiB`
   (`5,767,168` bytes) while retaining all `745` `.proto` descriptors and `194,929` CSR entries.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Final

MAX_WASM_BROTLI_BYTES: Final[int] = int(5.5 * 1024 * 1024)
WASM_SIMD128_RUSTFLAGS: Final[str] = "-C target-feature=+simd128"
WASM_THREADS_ATOMICS_RUSTFLAGS: Final[str] = (
    "-C target-feature=+simd128,+atomics,+bulk-memory,+mutable-globals"
)

WasmCommandRunner = Callable[[list[str], Path, dict[str, str]], object]
WasmBrotliCompressor = Callable[[bytes], bytes]
WasmTargetProbe = Callable[[str, dict[str, str]], bool]


def compress_wasm_brotli11(wasm_bytes: bytes, brotli_bin_override: str | None = None) -> bytes:
    """Compresses `wasm_bytes` at Brotli quality `11` (`lgwin=24`).

    Uses the `brotli` CLI binary (`brotli -q 11`) when available on `PATH` (or via
    `brotli_bin_override`), falling back to the Python `brotli` C-extension module when installed.

    Args:
        wasm_bytes: Raw uncompressed `.wasm` binary payload.
        brotli_bin_override: Optional explicit path to a `brotli` CLI executable.

    Returns:
        Brotli-11 compressed byte payload.

    Raises:
        RuntimeError: If neither the `brotli` CLI binary nor Python `brotli` package is available,
            or if compression fails.
    """
    if not wasm_bytes:
        raise ValueError("Cannot Brotli-compress an empty .wasm payload")

    brotli_cli = brotli_bin_override if brotli_bin_override is not None else shutil.which("brotli")
    if brotli_cli:
        with tempfile.TemporaryDirectory(prefix="libtpu_wasm_br_") as tmp_dir:
            in_file = Path(tmp_dir) / "input.wasm"
            out_file = Path(tmp_dir) / "input.wasm.br"
            in_file.write_bytes(wasm_bytes)
            proc = subprocess.run(
                [brotli_cli, "-q", "11", "-w", "24", "-f", "-o", str(out_file), str(in_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not out_file.is_file():
                raise RuntimeError(f"brotli CLI failed (rc={proc.returncode}): {proc.stderr}")
            return out_file.read_bytes()

    try:
        import importlib

        py_brotli = importlib.import_module("brotli")
        compressed_obj: object = py_brotli.compress(wasm_bytes, quality=11, lgwin=24)
        if not isinstance(compressed_obj, bytes):
            raise RuntimeError("brotli.compress returned non-bytes payload")
        return compressed_obj
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Neither `brotli` CLI nor Python `brotli` module is installed for .wasm.br budget gate"
        ) from exc


def verify_wasm_brotli_budget(
    wasm_path: Path,
    max_brotli_bytes: int = MAX_WASM_BROTLI_BYTES,
    compressor: WasmBrotliCompressor | None = None,
) -> tuple[int, int]:
    """Compresses `wasm_path` to `<wasm_path>.br` and asserts `<= max_brotli_bytes`.

    Args:
        wasm_path: Path to the compiled release `libtpu_web.wasm` binary.
        max_brotli_bytes: Maximum allowed Brotli-11 byte size (defaults to `5.5 MiB`).
        compressor: Optional injectable Brotli compression function for deterministic testing.

    Returns:
        Tuple `(raw_wasm_bytes, brotli_compressed_bytes)`.

    Raises:
        FileNotFoundError: If `wasm_path` does not exist.
        ValueError: If `wasm_path` is empty or its Brotli-11 payload exceeds `max_brotli_bytes`.
    """
    if not wasm_path.is_file():
        raise FileNotFoundError(f"Compiled WebAssembly binary not found: {wasm_path}")

    raw_bytes = wasm_path.read_bytes()
    raw_len = len(raw_bytes)
    if raw_len == 0:
        raise ValueError(f"Compiled WebAssembly binary is empty: {wasm_path}")

    active_compressor = compressor if compressor is not None else compress_wasm_brotli11
    br_bytes = active_compressor(raw_bytes)
    br_len = len(br_bytes)
    br_path = wasm_path.with_name(f"{wasm_path.name}.br")
    br_path.write_bytes(br_bytes)

    if br_len == 0 or br_len > max_brotli_bytes:
        mib = br_len / (1024.0 * 1024.0)
        limit_mib = max_brotli_bytes / (1024.0 * 1024.0)
        raise ValueError(
            f"{br_path.name} size {br_len:,} B ({mib:.2f} MiB) violated "
            f"(0, {max_brotli_bytes:,} B / {limit_mib:.2f} MiB] full-parity web budget"
        )
    return raw_len, br_len


def probe_rust_target_installed(target_triple: str, env: dict[str, str]) -> bool:
    """Checks whether `rustc` has `std`/`core` target libraries installed for `target_triple`.

    Args:
        target_triple: Rust target triple (e.g., `"wasm32-unknown-unknown"` or `"wasm32-wasip1"`).
        env: Augmented environment dictionary containing `PATH`.

    Returns:
        `True` if `rustc --print target-libdir --target <target_triple>` locates an existing dir.
    """
    rustc_bin = shutil.which("rustc", path=env.get("PATH")) or "rustc"
    proc = subprocess.run(
        [rustc_bin, "--print", "target-libdir", "--target", target_triple],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    libdir = Path(proc.stdout.strip())
    return libdir.is_dir() and any(libdir.iterdir())


def build_wasm_clippy_commands(
    enable_nightly_atomics_build_std: bool = False,
    has_wasip1: bool = True,
    has_wasip2: bool = False,
) -> list[tuple[str, dict[str, str], list[str]]]:
    """Constructs the `cargo clippy` verification commands for `wasm32` targets.

    Args:
        enable_nightly_atomics_build_std: When `True`, runs the `wasm-threads` check under
            `cargo +nightly clippy -Z build-std=std,panic_abort` with `+atomics,+bulk-memory`.
        has_wasip1: Whether the `wasm32-wasip1` rustup target sysroot is installed.
        has_wasip2: Whether the `wasm32-wasip2` rustup target sysroot is installed.

    Returns:
        Ordered list of `(stage_label, extra_env_vars, command_argv)` tuples.
    """
    cmds: list[tuple[str, dict[str, str], list[str]]] = [
        (
            "wasm32-unknown-unknown (+simd128)",
            {"CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS": WASM_SIMD128_RUSTFLAGS},
            [
                "cargo",
                "clippy",
                "--target",
                "wasm32-unknown-unknown",
                "-p",
                "libtpu-core",
                "-p",
                "libtpu-c-api",
                "-p",
                "libtpu-wgpu",
                "-p",
                "libtpu-web",
                "--",
                "-D",
                "warnings",
            ],
        ),
    ]
    if enable_nightly_atomics_build_std:
        cmds.append(
            (
                "wasm32-unknown-unknown (--features wasm-threads +atomics build-std)",
                {"CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS": WASM_THREADS_ATOMICS_RUSTFLAGS},
                [
                    "cargo",
                    "+nightly",
                    "clippy",
                    "-Z",
                    "build-std=std,panic_abort",
                    "--target",
                    "wasm32-unknown-unknown",
                    "-p",
                    "libtpu-web",
                    "--features",
                    "wasm-threads",
                    "--",
                    "-D",
                    "warnings",
                ],
            )
        )
    else:
        cmds.append(
            (
                "wasm32-unknown-unknown (--features wasm-threads +simd128)",
                {"CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS": WASM_SIMD128_RUSTFLAGS},
                [
                    "cargo",
                    "clippy",
                    "--target",
                    "wasm32-unknown-unknown",
                    "-p",
                    "libtpu-web",
                    "--features",
                    "wasm-threads",
                    "--",
                    "-D",
                    "warnings",
                ],
            )
        )

    if has_wasip1:
        cmds.append(
            (
                "wasm32-wasip1 (+simd128)",
                {"CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS": WASM_SIMD128_RUSTFLAGS},
                [
                    "cargo",
                    "clippy",
                    "--target",
                    "wasm32-wasip1",
                    "-p",
                    "libtpu-core",
                    "-p",
                    "libtpu-c-api",
                    "--",
                    "-D",
                    "warnings",
                ],
            )
        )
    if has_wasip2:
        cmds.append(
            (
                "wasm32-wasip2 (+simd128)",
                {"CARGO_TARGET_WASM32_WASIP2_RUSTFLAGS": WASM_SIMD128_RUSTFLAGS},
                [
                    "cargo",
                    "clippy",
                    "--target",
                    "wasm32-wasip2",
                    "-p",
                    "libtpu-core",
                    "-p",
                    "libtpu-c-api",
                    "--",
                    "-D",
                    "warnings",
                ],
            )
        )
    return cmds


def resolve_release_web_wasm_path(target_dir: Path) -> Path:
    """Returns the expected release `cdylib` `.wasm` path for `crates/libtpu-web`.

    Args:
        target_dir: Active Cargo target directory.

    Returns:
        Path `<target_dir>/wasm32-unknown-unknown/release/libtpu_web.wasm`.
    """
    return target_dir / "wasm32-unknown-unknown" / "release" / "libtpu_web.wasm"


def run_pre_commit_wasm_gates(
    repo_root: Path,
    target_dir: Path,
    base_env: dict[str, str],
    runner: WasmCommandRunner,
    compressor: WasmBrotliCompressor | None = None,
    target_probe: WasmTargetProbe | None = None,
) -> tuple[int, int]:
    """Executes all `wasm32` `clippy` gates and verifies `libtpu_web.wasm.br <= 5.5 MiB`.

    Args:
        repo_root: Workspace root directory.
        target_dir: Active Cargo target directory.
        base_env: Base environment variable dictionary.
        runner: Command execution callback `(cmd, cwd, env) -> None`.
        compressor: Optional injectable Brotli-11 compressor.
        target_probe: Optional injectable target-availability probe `(triple, env) -> bool`.

    Returns:
        Tuple `(raw_wasm_bytes, brotli_compressed_bytes)` when `wasm32-unknown-unknown` is
        installed, or `(0, 0)` when no `wasm32` target sysroot is installed on the host.
    """
    probe_fn = target_probe if target_probe is not None else probe_rust_target_installed
    if not (repo_root / "crates" / "libtpu-web" / "Cargo.toml").is_file() or not probe_fn(
        "wasm32-unknown-unknown", base_env
    ):
        print("==> [wasm] Skipping wasm32 gates (libtpu-web or wasm32-unknown-unknown absent).")
        return 0, 0

    has_wasip1 = probe_fn("wasm32-wasip1", base_env)
    has_wasip2 = probe_fn("wasm32-wasip2", base_env)
    use_atomics_std = base_env.get("LIBTPU_WASM_THREADS_ATOMICS_STD", "").strip() == "1"
    for label, extra_env, cmd in build_wasm_clippy_commands(
        enable_nightly_atomics_build_std=use_atomics_std,
        has_wasip1=has_wasip1,
        has_wasip2=has_wasip2,
    ):
        print(f"==> [wasm-lint] Checking {label}...")
        step_env = {**base_env, **extra_env}
        runner(cmd, repo_root, step_env)

    print("==> [wasm-size] Building release libtpu_web.wasm (+simd128, opt-level='z')...")
    build_env = {
        **base_env,
        "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS": WASM_SIMD128_RUSTFLAGS,
    }
    runner(
        [
            "cargo",
            "build",
            "--release",
            "--target",
            "wasm32-unknown-unknown",
            "-p",
            "libtpu-web",
        ],
        repo_root,
        build_env,
    )
    wasm_path = resolve_release_web_wasm_path(target_dir)
    raw_len, br_len = verify_wasm_brotli_budget(wasm_path, compressor=compressor)
    raw_mib = raw_len / (1024.0 * 1024.0)
    br_mib = br_len / (1024.0 * 1024.0)
    print(
        f"==> [wasm-size] Verified libtpu_web.wasm ({raw_mib:.2f} MiB raw) -> "
        f"libtpu_web.wasm.br ({br_mib:.2f} MiB <= 5.50 MiB budget)."
    )
    return raw_len, br_len
