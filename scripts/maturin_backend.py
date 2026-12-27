"""PEP 517 `maturin` build backend bundling `libtpu._C`, `libtpu/libtpu.so`, and `libtpu/sdk.so`.

Wraps upstream `maturin` PEP 517 hooks so `pip install .` builds the native `PyO3` (`abi3`)
extension (`libtpu._C`) and guarantees that `libtpu/libtpu.so` (`GetPjrtApi`) and `libtpu/sdk.so`
(`PyInit_sdk`) are present at the exact paths expected by `jax`, `jaxlib`, and `torch_xla`, with
recomputed PEP 427 `.dist-info/RECORD` SHA-256 digests.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import subprocess
import sysconfig
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Union

import maturin

ConfigSettingValue = Union[str, list[str]]
ConfigSettings = Mapping[str, ConfigSettingValue]

MAX_RELEASE_WHEEL_BYTES: Final[int] = int(16.0 * 1024 * 1024)
MAX_RELEASE_SHARED_LIB_BYTES: Final[int] = int(17.5 * 1024 * 1024)


def _is_free_threaded_python() -> bool:
    """Returns `True` when the active CPython interpreter is free-threaded (`Py_GIL_DISABLED == 1`).

    Returns:
        `True` for PEP 703 free-threaded CPython builds (`cp314t`, `cp315t`), `False` otherwise.
    """
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def _is_pyodide_emscripten_target(config_settings: ConfigSettings | None = None) -> bool:
    """Detects `wasm32-unknown-emscripten` / `Pyodide` cross-compilation targets.

    Args:
        config_settings: Optional PEP 517 configuration dictionary supplied by the frontend.

    Returns:
        `True` when targeting `wasm32-unknown-emscripten` or `PYODIDE_PACKAGE_ABI`.
    """
    if os.environ.get("PYODIDE_PACKAGE_ABI", "").strip():
        return True
    cargo_target = os.environ.get("CARGO_BUILD_TARGET", "").strip()
    host_plat = os.environ.get("_PYTHON_HOST_PLATFORM", "").strip()
    if "wasm32-unknown-emscripten" in cargo_target or "emscripten" in host_plat:
        return True
    if config_settings is not None:
        raw_args = config_settings.get("build-args")
        joined = raw_args if isinstance(raw_args, str) else " ".join(raw_args or [])
        if "wasm32-unknown-emscripten" in joined:
            return True
    return False


def _is_emscripten_wheel_path(wheel_path: Path) -> bool:
    """Returns `True` when `wheel_path` names a Pyodide `emscripten_*_wasm32.whl` archive.

    Args:
        wheel_path: Path to the built `.whl` archive.

    Returns:
        `True` for Emscripten/Pyodide wheels, `False` for native OS wheels.
    """
    name = wheel_path.name
    return "emscripten_" in name and "_wasm32" in name


def _effective_config_settings(
    config_settings: ConfigSettings | None,
) -> dict[str, ConfigSettingValue] | None:
    """Injects free-threaded, Pyodide (`wasm32-unknown-emscripten`), and compatibility flags.

    Standard native GIL builds (`>=3.9`) without `LIBTPU_WHEEL_COMPATIBILITY` return
    `config_settings` unchanged so `abi3-py39` remains active. Pyodide Emscripten builds
    automatically switch from `abi3-py39` to `--no-default-features --features=extension-module`.

    Args:
        config_settings: Optional PEP 517 configuration dictionary supplied by the frontend.

    Returns:
        Normalized configuration settings dictionary or `None`.
    """
    compat_tag = os.environ.get("LIBTPU_WHEEL_COMPATIBILITY", "").strip()
    free_threaded = _is_free_threaded_python()
    pyodide_target = _is_pyodide_emscripten_target(config_settings)
    if not free_threaded and not compat_tag and not pyodide_target:
        return dict(config_settings) if config_settings is not None else None
    extra_flags: list[str] = []
    if compat_tag:
        extra_flags.extend(["--compatibility", compat_tag])
    if free_threaded:
        extra_flags.extend(["--no-default-features", "--features=extension-module,freethreaded"])
    elif pyodide_target:
        extra_flags.extend(["--no-default-features", "--features=extension-module"])
    merged: dict[str, ConfigSettingValue] = (
        dict(config_settings) if config_settings is not None else {}
    )
    existing = merged.get("build-args")
    if isinstance(existing, str):
        merged["build-args"] = f"{existing} {' '.join(extra_flags)}".strip()
    elif isinstance(existing, Sequence):
        merged["build-args"] = [*list(existing), *extra_flags]
    else:
        merged["build-args"] = extra_flags
    return merged


def _urlsafe_sha256_digest(payload: bytes) -> str:
    """Computes a PEP 427 `RECORD` `sha256=<urlsafe-b64>` digest without `=` padding.

    Args:
        payload: Raw file bytes stored in the wheel archive.

    Returns:
        Formatted `sha256=<digest>` string.
    """
    raw_digest = hashlib.sha256(payload).digest()
    encoded = base64.urlsafe_b64encode(raw_digest).rstrip(b"=").decode("ascii")
    return f"sha256={encoded}"


def _resolve_cargo_target_dir(repo_root: Path) -> Path:
    """Resolves the active Cargo target directory honoring `CARGO_TARGET_DIR` and Cargo metadata.

    Args:
        repo_root: Repository root directory containing `Cargo.toml`.

    Returns:
        Resolved Cargo target directory `Path`.
    """
    env_dir = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and '"target_directory":' in proc.stdout:
        import json

        meta = json.loads(proc.stdout)
        target_dir_str = meta.get("target_directory")
        if isinstance(target_dir_str, str) and target_dir_str:
            return Path(target_dir_str)
    return repo_root / "target"


def _find_or_build_pjrt_cdylib(repo_root: Path) -> tuple[str, bytes]:
    """Finds an existing `libtpu-c-api` shared library or compiles one via `cargo build`.

    Args:
        repo_root: Repository root directory containing `Cargo.toml`.

    Returns:
        Tuple `(native_filename, binary_bytes)` for the compiled PJRT shared library.

    Raises:
        RuntimeError: If `cargo build -p libtpu-c-api` fails or produces no shared library.
    """
    candidate_names = ("libtpu.so", "libtpu.dylib", "tpu.dll")
    target_dir = _resolve_cargo_target_dir(repo_root)
    search_dirs = [
        repo_root / "python" / "libtpu",
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
        target_dir / "release",
        target_dir / "debug",
    ]
    for directory in search_dirs:
        for name in candidate_names:
            candidate = directory / name
            if candidate.is_file():
                return name, candidate.read_bytes()

    subprocess.run(
        ["cargo", "build", "-p", "libtpu-c-api", "--release"],
        cwd=repo_root,
        check=True,
    )
    for directory in (target_dir / "release", repo_root / "target" / "release"):
        for name in candidate_names:
            candidate = directory / name
            if candidate.is_file():
                return name, candidate.read_bytes()
    raise RuntimeError("Failed to locate compiled libtpu-c-api shared library after cargo build")


def inject_dropin_binaries_into_wheel(wheel_path: Path, repo_root: Path) -> None:
    """Bundles `libtpu/libtpu.so` and `libtpu/sdk.so` into `wheel_path` with updated `RECORD`.

    Args:
        wheel_path: Path to the `.whl` archive produced by `maturin`.
        repo_root: Repository root directory used to locate `libtpu-c-api` artifacts.

    Raises:
        RuntimeError: If the wheel contains neither a `_C` extension nor a `RECORD` manifest.
    """
    with zipfile.ZipFile(wheel_path, "r") as zin:
        entries: dict[str, bytes] = {name: zin.read(name) for name in zin.namelist()}

    record_name = next((n for n in entries if n.endswith(".dist-info/RECORD")), None)
    if record_name is None:
        raise RuntimeError(f"Wheel {wheel_path} is missing .dist-info/RECORD")

    c_ext_name = next(
        (
            n
            for n in entries
            if n.startswith("libtpu/_C") and n.endswith((".so", ".pyd", ".dylib", ".dll"))
        ),
        None,
    )
    if c_ext_name is None:
        raise RuntimeError(f"Wheel {wheel_path} is missing compiled libtpu._C native extension")

    if "libtpu/sdk.so" not in entries:
        entries["libtpu/sdk.so"] = entries[c_ext_name]

    if not _is_emscripten_wheel_path(wheel_path) and "libtpu/libtpu.so" not in entries:
        native_name, pjrt_bytes = _find_or_build_pjrt_cdylib(repo_root)
        entries["libtpu/libtpu.so"] = pjrt_bytes
        native_arc_path = f"libtpu/{native_name}"
        if native_arc_path not in entries:
            entries[native_arc_path] = pjrt_bytes

    record_buf = io.StringIO()
    writer = csv.writer(record_buf, lineterminator=chr(10))
    for arc_name in sorted(entries):
        if arc_name == record_name:
            continue
        blob = entries[arc_name]
        writer.writerow([arc_name, _urlsafe_sha256_digest(blob), str(len(blob))])
    writer.writerow([record_name, "", ""])
    entries[record_name] = record_buf.getvalue().encode("utf-8")

    tmp_wheel = wheel_path.with_suffix(".whl.tmp")
    with zipfile.ZipFile(tmp_wheel, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zout:
        for arc_name in sorted(entries):
            zout.writestr(arc_name, entries[arc_name])
    tmp_wheel.replace(wheel_path)


def verify_built_wheel_release_budgets(
    wheel_path: Path,
    *,
    max_wheel_bytes: int = MAX_RELEASE_WHEEL_BYTES,
    max_shared_lib_bytes: int = MAX_RELEASE_SHARED_LIB_BYTES,
) -> dict[str, int]:
    """Verifies wheel (`<= 18.0 MiB`), shared library (`<= 20.0 MiB`), and PEP 427 `RECORD` budgets.

    Args:
        wheel_path: Path to the built `.whl` archive to audit.
        max_wheel_bytes: Maximum permitted compressed `.whl` size in bytes (`18.0 MiB` default).
        max_shared_lib_bytes: Maximum permitted uncompressed `libtpu.so` size in bytes (`20.0 MiB`).

    Returns:
        Dictionary summarizing `wheel_bytes`, `shared_lib_bytes`, `sdk_bytes`, and `entry_count`.

    Raises:
        RuntimeError: If `wheel_path` is missing, exceeds byte budgets, omits required drop-in
            binaries, or has an inconsistent `.dist-info/RECORD` manifest.
    """
    if not wheel_path.is_file():
        raise RuntimeError(f"Wheel file does not exist: {wheel_path}")
    wheel_bytes = wheel_path.stat().st_size
    if wheel_bytes > max_wheel_bytes:
        raise RuntimeError(
            f"Wheel {wheel_path.name} ({wheel_bytes} B) exceeds budget ({max_wheel_bytes} B)"
        )
    with zipfile.ZipFile(wheel_path, "r") as zf:
        entries: dict[str, bytes] = {name: zf.read(name) for name in zf.namelist()}

    record_name = next((n for n in entries if n.endswith(".dist-info/RECORD")), None)
    if record_name is None:
        raise RuntimeError(f"Wheel {wheel_path.name} is missing .dist-info/RECORD")
    is_emscripten = _is_emscripten_wheel_path(wheel_path)
    if "libtpu/sdk.so" not in entries or (not is_emscripten and "libtpu/libtpu.so" not in entries):
        raise RuntimeError(f"Wheel {wheel_path.name} is missing libtpu/libtpu.so or libtpu/sdk.so")

    shared_lib_bytes = 0 if is_emscripten else len(entries["libtpu/libtpu.so"])
    if shared_lib_bytes > max_shared_lib_bytes:
        raise RuntimeError(
            f"Bundled libtpu/libtpu.so ({shared_lib_bytes} B) exceeds budget "
            f"({max_shared_lib_bytes} B)"
        )
    sdk_bytes = len(entries["libtpu/sdk.so"])

    record_text = entries[record_name].decode("utf-8")
    for row in csv.reader(io.StringIO(record_text)):
        if not row or row[0] == record_name:
            continue
        arc_name, expected_digest, expected_size = row[0], row[1], row[2]
        blob = entries.get(arc_name)
        if (
            blob is None
            or _urlsafe_sha256_digest(blob) != expected_digest
            or str(len(blob)) != expected_size
        ):
            raise RuntimeError(f"RECORD digest/size mismatch for entry {arc_name}")

    return {
        "wheel_bytes": wheel_bytes,
        "shared_lib_bytes": shared_lib_bytes,
        "sdk_bytes": sdk_bytes,
        "entry_count": len(entries),
    }


def get_requires_for_build_wheel(config_settings: ConfigSettings | None = None) -> list[str]:
    """Returns extra build requirements for wheel builds via `maturin`.

    Args:
        config_settings: Optional PEP 517 configuration dictionary.

    Returns:
        List of extra PEP 508 requirement strings.
    """
    return list(maturin.get_requires_for_build_wheel(config_settings))


def get_requires_for_build_sdist(config_settings: ConfigSettings | None = None) -> list[str]:
    """Returns extra build requirements for sdist builds via `maturin`.

    Args:
        config_settings: Optional PEP 517 configuration dictionary.

    Returns:
        List of extra PEP 508 requirement strings.
    """
    return list(maturin.get_requires_for_build_sdist(config_settings))


def get_requires_for_build_editable(
    config_settings: ConfigSettings | None = None,
) -> list[str]:
    """Returns extra build requirements for editable installs via `maturin`.

    Args:
        config_settings: Optional PEP 517 configuration dictionary.

    Returns:
        List of extra PEP 508 requirement strings.
    """
    return list(maturin.get_requires_for_build_editable(config_settings))


def prepare_metadata_for_build_wheel(
    metadata_directory: str,
    config_settings: ConfigSettings | None = None,
) -> str:
    """Prepares `.dist-info` metadata directory for wheel builds via `maturin`.

    Args:
        metadata_directory: Target directory where `.dist-info` is created.
        config_settings: Optional PEP 517 configuration dictionary.

    Returns:
        Basename of the created `.dist-info` directory.
    """
    eff = _effective_config_settings(config_settings)
    return str(maturin.prepare_metadata_for_build_wheel(metadata_directory, eff))


def prepare_metadata_for_build_editable(
    metadata_directory: str,
    config_settings: ConfigSettings | None = None,
) -> str:
    """Prepares `.dist-info` metadata directory for editable installs via `maturin`.

    Args:
        metadata_directory: Target directory where `.dist-info` is created.
        config_settings: Optional PEP 517 configuration dictionary.

    Returns:
        Basename of the created `.dist-info` directory.
    """
    eff = _effective_config_settings(config_settings)
    return str(maturin.prepare_metadata_for_build_editable(metadata_directory, eff))


def build_wheel(
    wheel_directory: str,
    config_settings: ConfigSettings | None = None,
    metadata_directory: str | None = None,
) -> str:
    """Builds a `libtpu` wheel bundling `libtpu._C`, `libtpu/libtpu.so`, and `libtpu/sdk.so`.

    Args:
        wheel_directory: Destination directory for the built `.whl` file.
        config_settings: Optional PEP 517 configuration dictionary.
        metadata_directory: Optional pre-generated `.dist-info` directory path.

    Returns:
        Basename of the built `.whl` archive inside `wheel_directory`.
    """
    eff = _effective_config_settings(config_settings)
    wheel_filename = str(maturin.build_wheel(wheel_directory, eff, metadata_directory))
    repo_root = Path(__file__).resolve().parent.parent
    inject_dropin_binaries_into_wheel(Path(wheel_directory) / wheel_filename, repo_root)
    return wheel_filename


def build_editable(
    wheel_directory: str,
    config_settings: ConfigSettings | None = None,
    metadata_directory: str | None = None,
) -> str:
    """Builds an editable `libtpu` wheel via `maturin`.

    Args:
        wheel_directory: Destination directory for the editable `.whl` file.
        config_settings: Optional PEP 517 configuration dictionary.
        metadata_directory: Optional pre-generated `.dist-info` directory path.

    Returns:
        Basename of the built editable `.whl` archive inside `wheel_directory`.
    """
    eff = _effective_config_settings(config_settings)
    return str(maturin.build_editable(wheel_directory, eff, metadata_directory))


def build_sdist(
    sdist_directory: str,
    config_settings: ConfigSettings | None = None,
) -> str:
    """Builds a source distribution (`.tar.gz`) archive via `maturin`.

    Args:
        sdist_directory: Destination directory for the built `.tar.gz` archive.
        config_settings: Optional PEP 517 configuration dictionary.

    Returns:
        Basename of the built `.tar.gz` archive inside `sdist_directory`.
    """
    return str(maturin.build_sdist(sdist_directory, config_settings))
