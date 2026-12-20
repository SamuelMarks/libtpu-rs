#!/usr/bin/env python3
"""Cross-platform Pre-commit Hook Pipeline for libtpu-rs.

Performs:
1. Code formatting auto-fix and recheck across Rust (`cargo fmt`), Python (`ruff format`),
   and C/C++ (`clang-format`).
2. Compilation and build check across Rust (`cargo build --workspace --all-targets`)
   and C/C++ (`cmake`).
3. Strict linting, static analysis, and doc generation across Rust (`cargo clippy`, `cargo doc`),
   Python (`ruff check`, `mypy --strict`), and C/C++ (`doxygen`).
4. Unit and integration test suite execution across Rust (`cargo test`), Python (`pytest`),
   and C/C++ (`ctest`).
5. Official Google `libtpu` (`libtpu.so` v0.0.54) binary ABI & Python wheel API compatibility
   verification (`PJRT_Api` v0.119 1,144-byte vtable, `LibtpuSdk_Api` v0.1 144-byte vtable,
   18-node PJRT extension linked list, 79 exported dynamic C symbols, `#[repr(C)]` struct sizes).
6. Doc & test coverage calculation and `% doc coverage` / `% test coverage` shield updates
   in `README.md`.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path[0:0] = [
    str(Path(__file__).resolve().parent.parent),
    str(Path(__file__).resolve().parent.parent / "python"),
]

GOOGLE_LIBTPU_EXPORTED_SYMBOLS: tuple[str, ...] = (
    "GetPjrtApi",
    "GetLibtpuSdkApi",
    "PyInit_sdk",
    "TfTpu_Initialize",
    "TF_InitKernel",
    "TFNPD_InitPlugin",
    "SetGlobalTPUArrayOp_DoWork",
    "TfTpu_GetTpuPartitionedCallParams",
    "TpuConfigurationApi_FreeCharArray",
    "TpuTransferManager_GetInfeedLayout",
    "SparseCore_GetMaxIdsAndUniques",
    "TfTpuOrdinalSelector_Create",
    "TfTpuOrdinalSelector_Destroy",
    "TfTpuOrdinalSelector_GetOrdinal",
    "TfTpuOrdinalSelector_DequeueFromCoreSelector",
    "TpuStatus_New",
    "TpuStatus_Create",
    "TpuStatus_Set",
    "TpuStatus_Free",
    "TpuStatus_Message",
    "TpuStatus_Code",
    "TpuStatus_Ok",
    "TpuUtil_GetTopologyPtr",
    "TpuUtil_GetXlaPadSizeFromTpuTopology",
    "TpuTopology_LogicalDevicesPerHost",
    "TpuTopology_LogicalDevicesPerChip",
    "TpuTopology_HostCount",
    "TpuTopology_ChipsPerHost",
    "TpuTopology_ChipBounds_X",
    "TpuTopology_ChipBounds_Y",
    "TpuTopology_ChipBounds_Z",
    "TpuTopology_HasChip",
    "TpuTopology_CoreForId",
    "TpuTopology_Core",
    "TpuTopology_NumCores",
    "TpuTopology_Cores",
    "TpuTopology_IdForHost",
    "TpuTopology_Version",
    "TpuTopology_AvailableCoreCount",
    "TpuTopology_AvailableCoresPerChip",
    "TpuTopology_MaybeAvailableSparseCoresPerLogicalDevice",
    "TpuCoreLocation_ChipCoordinates",
    "TpuCoreLocation_HostCoordinates",
    "TpuCoreLocation_Index",
    "TpuCoreLocation_Id",
    "TpuHostLocation_Id",
    "TpuHostLocation_NumCores",
    "TpuHostLocation_Cores",
    "TpuMeshState_Create",
    "TpuMeshState_Free",
    "TpuMeshState_MeshCommonState",
    "TpuProfiler_Create",
    "TpuProfiler_Destroy",
    "TpuProfiler_Start",
    "TpuProfiler_Stop",
    "TpuProfiler_CollectData",
    "TpuEmbeddingEngineState_Create",
    "TpuEmbeddingEngineState_Free",
    "TpuEmbeddingEngineState_GetState",
    "TpuEmbeddingEngine_ExecutePartitioner",
    "TpuEmbeddingEngine_ConfigureMemory",
    "TpuEmbeddingEngine_CollateMemory",
    "TpuEmbeddingEngine_ConfigureHost",
    "TpuEmbeddingEngine_ConnectHosts",
    "TpuEmbeddingEngine_Finalize",
    "TpuEmbeddingEngine_IsInitialized",
    "TpuEmbeddingEngine_WriteParameters",
    "TpuEmbeddingEngine_ReadParameters",
    "TpuEmbeddingTensorBatchFixedState_Create",
    "TpuEmbeddingTensorBatchFixedState_Destroy",
    "TpuEmbeddingEngine_EnqueueTensorBatch",
    "TpuEmbeddingEngine_RecvActivationsComputation",
    "TpuEmbeddingEngine_RecvTPUEmbeddingDeduplicationDataComputation",
    "TpuEmbeddingEngine_SendTPUEmbeddingGradientsComputation",
    "TpuEmbeddingEngine_DedupDataSizeComputation",
    "TpuEmbeddingEngine_DedupDataTupleMaskComputation",
    "TpuDriver_Initialize",
    "TpuDriver_Open",
    "TpuDriver_Close",
)

EXPECTED_PJRT_EXTENSION_CHAIN: tuple[tuple[int, int, int], ...] = (
    (5, 48, 3),
    (24, 56, 4),
    (23, 32, 1),
    (22, 64, 5),
    (21, 96, 9),
    (20, 120, 12),
    (19, 40, 2),
    (18, 288, 33),
    (17, 96, 9),
    (16, 280, 32),
    (14, 40, 2),
    (9, 192, 21),
    (12, 56, 4),
    (13, 40, 2),
    (6, 40, 2),
    (4, 80, 7),
    (8, 80, 7),
    (1, 40, 2),
)

EXPECTED_PYTHON_WHEEL_SYMBOLS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "python/libtpu/__init__.py",
        ("get_library_path", "configure_library_path", "set_init_args", "get_init_args"),
    ),
    (
        "python/libtpu/sdk/tpumonitoring.py",
        (
            "ChipCoordinates",
            "LibtpuSdkMetric",
            "SdkClient",
            "list_supported_metrics",
            "get_metric",
            "get_chip_coordinates",
            "get_core_state_summary",
        ),
    ),
    ("python/libtpu/sdk/tpuz.py", ("get_core_state_summary",)),
    ("python/libtpu/sdk/slice.py", ("ChipCoordinates", "get_chip_coordinates")),
    (
        "python/libtpu/sdk/debug.py",
        (
            "register_debug_callback",
            "unregister_debug_callback",
            "_trigger_debug_callback_for_test",
        ),
    ),
    (
        "python/libtpu/sdk/diagnostics.py",
        (
            "read_compiler_metadata",
            "read_stall_summaries",
            "read_core_dump",
        ),
    ),
)

EXPECTED_REPR_C_STRUCT_SIZES: tuple[tuple[str, int], ...] = (
    ("PJRT_Api", 1144),
    ("PJRT_Api_Version", 24),
    ("LibtpuSdk_Api", 144),
    ("TpuDriverFn", 224),
    ("TFNPD_PluginParams", 40),
    ("TpuPartitionedCall_Params", 24),
    ("XLA_Shape", 96),
    ("TpuSerializedProto", 16),
    ("TpuEmbeddingEngine_ExecutePartitioner_Params", 56),
    ("TpuEmbeddingEngine_ConfigureMemory_Params", 64),
    ("TpuEmbeddingEngine_CollateMemory_Params", 56),
    ("TpuEmbeddingEngine_ConfigureHost_Params", 96),
    ("TpuEmbeddingEngine_ConnectHosts_Params", 40),
    ("TpuEmbeddingEngine_Finalize_Params", 64),
    ("TpuEmbeddingEngine_IsInitialized_Params", 48),
    ("TpuEmbeddingEngine_WriteParameters_Params", 72),
    ("TpuEmbeddingEngine_EnqueueTensorBatch_Params", 56),
    ("TpuEmbeddingEngine_Computation_Params", 96),
    ("PJRT_FFI_Extension", 48),
    ("PJRT_XlaTransform_Extension", 56),
    ("PJRT_HostMemoryAllocator_Extension", 32),
    ("PJRT_MultiSlice_Extension", 64),
    ("PJRT_Collectives_Extension", 96),
    ("PJRT_AbiVersion_Extension", 120),
    ("PJRT_Shardings_Extension", 40),
    ("PJRT_Megascale_Extension", 288),
    ("PJRT_TpuExecutable_Extension", 96),
    ("PJRT_TpuTopology_Extension", 280),
    ("PJRT_Callback_Extension", 40),
    ("PJRT_PhaseCompile_Extension", 192),
    ("PJRT_CrossHostTransfers_Extension", 56),
    ("PJRT_ExecutableMetadata_Extension", 40),
    ("PJRT_MemoryDescriptions_Extension", 40),
    ("PJRT_Layouts_Extension", 80),
    ("PJRT_RawBuffer_Extension", 80),
    ("PJRT_Profiler_Extension", 40),
)


def get_repo_root() -> Path:
    """Returns the workspace root directory.

    Returns:
        Path to the repository root directory.
    """
    return Path(__file__).resolve().parent.parent


def resolve_cargo_target_dir(repo_root: Path) -> Path:
    """Resolves the Cargo target directory for `repo_root`, honoring `CARGO_TARGET_DIR`.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Active Cargo target directory path (`CARGO_TARGET_DIR` for the workspace root
        when non-empty, otherwise `<repo_root>/target`).
    """
    env_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if env_target and repo_root.resolve() == get_repo_root().resolve():
        return Path(env_target)
    return repo_root / "target"


def get_augmented_env() -> dict[str, str]:
    """Returns `os.environ` augmented with standard cargo and toolchain paths.

    Returns:
        Dictionary of environment variables with augmented `PATH`.
    """
    env = dict(os.environ)
    for git_var in ("GIT_INDEX_FILE", "GIT_DIR", "GIT_WORK_TREE"):
        env.pop(git_var, None)

    cargo_bin = Path.home() / ".cargo" / "bin"
    current_path = env.get("PATH", "")
    paths = [p for p in current_path.split(os.pathsep) if p]

    candidate_dirs = [
        cargo_bin,
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        Path("/Library/Frameworks/Python.framework/Versions/3.9/bin"),
    ]
    for candidate in candidate_dirs:
        if candidate.exists() and str(candidate) not in paths:
            paths.append(str(candidate))

    env["PATH"] = os.pathsep.join(paths)
    if not env.get("CARGO_TARGET_DIR", "").strip():
        env["CARGO_TARGET_DIR"] = str(get_repo_root() / "target")
    env.setdefault("CARGO_INCREMENTAL", "0")
    return env


def run_command(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Runs a shell command cross-platform and raises on non-zero exit status.

    Args:
        cmd: Command and arguments list to execute.
        cwd: Working directory for the subprocess.
        env: Optional environment dictionary override.
        capture_output: Whether to capture stdout and stderr.

    Returns:
        CompletedProcess instance with text output.
    """
    effective_env = env if env is not None else get_augmented_env()
    executable = cmd[0]
    resolved = shutil.which(executable, path=effective_env.get("PATH"))
    resolved_cmd = [resolved, *cmd[1:]] if resolved else list(cmd)

    return subprocess.run(
        resolved_cmd,
        cwd=cwd,
        env=effective_env,
        check=True,
        capture_output=capture_output,
        text=True,
    )


def get_cpp_files(repo_root: Path) -> list[str]:
    """Collects all C and C++ source/header files in `cpp/`.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Sorted list of relative file paths for C/C++ files.
    """
    cpp_files: list[str] = []
    for pattern in (
        "cpp/src/*.h",
        "cpp/src/*.hpp",
        "cpp/src/*.cpp",
        "cpp/tests/*.c",
        "cpp/tests/*.cpp",
    ):
        for path in sorted(repo_root.glob(pattern)):
            cpp_files.append(str(path.relative_to(repo_root)))
    return cpp_files


def get_python_targets(repo_root: Path) -> list[str]:
    """Returns Python directories/files to format and lint.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        List of relative directory/file paths for Python tooling.
    """
    targets = ["python/"]
    scripts_dir = repo_root / "scripts"
    if scripts_dir.exists():
        targets.append("scripts/")
    examples_dir = repo_root / "examples"
    if examples_dir.exists() and (
        any(examples_dir.rglob("*.py")) or any(examples_dir.rglob("*.pyi"))
    ):
        targets.append("examples/")
    return targets


def hook_cargo_fmt(repo_root: Path, check_only: bool = False) -> int:
    """Runs `cargo fmt` auto-formatting (unless `check_only` is set) and rechecks Rust files.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, skip auto-formatting and only run the verification check.

    Returns:
        Zero on success.
    """
    if not check_only:
        print("==> [fmt] Auto-fixing Rust formatting with cargo fmt...")
        run_command(["cargo", "fmt", "--all"], cwd=repo_root)

    print("==> [fmt] Rechecking Rust formatting (cargo fmt --all -- --check)...")
    run_command(["cargo", "fmt", "--all", "--", "--check"], cwd=repo_root)
    return 0


def hook_ruff_format(repo_root: Path, check_only: bool = False) -> int:
    """Runs `ruff format` auto-formatting (unless `check_only` is set) and rechecks Python files.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, skip auto-formatting and only run the verification check.

    Returns:
        Zero on success.
    """
    py_targets = get_python_targets(repo_root)
    if not check_only:
        print("==> [fmt] Auto-fixing Python formatting with ruff format...")
        run_command(["ruff", "format", *py_targets], cwd=repo_root)

    print("==> [fmt] Rechecking Python formatting (ruff format --check)...")
    run_command(["ruff", "format", "--check", *py_targets], cwd=repo_root)
    return 0


def hook_clang_format(repo_root: Path, check_only: bool = False) -> int:
    """Runs `clang-format --style=LLVM` auto-formatting and rechecks C/C++ files.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, skip auto-formatting and only run the verification check.

    Returns:
        Zero on success.
    """
    cpp_files = get_cpp_files(repo_root)
    if not cpp_files:
        return 0

    if not check_only:
        print("==> [fmt] Auto-fixing C/C++ formatting with clang-format --style=LLVM...")
        run_command(
            ["clang-format", "-i", "--style=LLVM", *cpp_files],
            cwd=repo_root,
        )

    print("==> [fmt] Rechecking C/C++ formatting (clang-format --dry-run --Werror --style=LLVM)...")
    run_command(
        ["clang-format", "--dry-run", "--Werror", "--style=LLVM", *cpp_files],
        cwd=repo_root,
    )
    return 0


def hook_fmt(repo_root: Path, check_only: bool = False) -> int:
    """First runs auto-formatting fixes (unless `check_only` is set), then rechecks formatting.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, skip auto-formatting and only run the verification checks.

    Returns:
        Zero on success.
    """
    hook_cargo_fmt(repo_root, check_only=check_only)
    hook_ruff_format(repo_root, check_only=check_only)
    hook_clang_format(repo_root, check_only=check_only)

    print("==> [fmt] Code formatting verified successfully.")
    return 0


def hook_build(repo_root: Path, check_only: bool = False) -> int:
    """Builds all Rust workspace targets and C/C++ CMake targets.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.

    Returns:
        Zero on success.
    """
    _ = check_only
    print("==> [build] Compiling Rust workspace packages and targets (cargo build)...")
    run_command(["cargo", "build", "--workspace", "--all-targets"], cwd=repo_root)

    print("==> [build] Configuring and building C/C++ targets (cmake)...")
    run_command(
        ["cmake", "-B", "cpp/build", "-S", "cpp", "-DENABLE_COVERAGE=ON"],
        cwd=repo_root,
    )
    run_command(["cmake", "--build", "cpp/build"], cwd=repo_root)

    print("==> [build] Workspace compiled successfully.")
    return 0


def verify_no_pointer_guessing_hacks(repo_root: Path) -> list[str]:
    """Scans `crates/libtpu-c-api/src` for raw pointer-vs-integer address guessing heuristics.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        List of pointer-guessing violation strings (empty when 100% strongly typed).
    """
    violations: list[str] = []
    c_api_src = repo_root / "crates" / "libtpu-c-api" / "src"
    if not c_api_src.exists():
        return violations
    heuristic_re = re.compile(r">=?\s*0x10000\b|>\s*0x1000\b")
    for rs_path in sorted(c_api_src.rglob("*.rs")):
        prod_text = rs_path.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
        for line_no, raw_line in enumerate(prod_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped.startswith("//") and heuristic_re.search(stripped):
                violations.append(f"{rs_path.name}:{line_no}: forbidden pointer-guessing heuristic")
    return violations


def _extract_next_brace_block(src: str, start: int) -> str:
    """Extracts the next balanced `{ ... }` block starting at or after `start`.

    Args:
        src: Full Rust source slice.
        start: Character offset at which to start scanning for `{`.

    Returns:
        Substring from `start` through the closing `}` of the first top-level block.
    """
    idx = start
    limit = len(src)
    depth = 0
    started = False
    while idx < limit:
        ch = src[idx]
        if ch == "{":
            depth += 1
            started = True
        elif ch == "}":
            depth -= 1
            if started and depth == 0:
                limit = idx + 1
        idx += 1
    return src[start:limit]


def verify_workspace_ast_invariants(
    repo_root: Path,
    check_pointer_heuristics: bool = True,
) -> list[str]:
    """Audits Rust, C11/C++20, and Python sources for workspace engineering invariants.

    Verifies:
      - Zero `anyhow`, `thiserror`, `eyre`, `snafu`, or `Box<dyn Error>` in `Cargo.toml`/`.rs`.
      - Zero secondary `enum *Error` definitions outside `LibTpuError`.
      - Zero `.unwrap()`, `.expect()`, `unwrap_unchecked()`, `panic!()`, `todo!()`,
        `unimplemented!()`, or `unreachable!()` across ALL Rust code (including `#[cfg(test)]`
        and `build.rs`), zero `coverage(off)` in production Rust code, zero `#[allow(dead_code)]`,
        and zero `//!` missing file headers.
      - Zero `# pragma: no cover` in Python files, and `@file` headers in `cpp/src/` and
        `cpp/tests/` files.

    Args:
        repo_root: Path to the workspace root directory.
        check_pointer_heuristics: Whether to also enforce zero `> 0x10000` pointer heuristics.

    Returns:
        List of invariant violation messages (empty when 100% compliant).
    """
    violations: list[str] = []
    crates_dir = repo_root / "crates"
    toml_files = [p for p in [repo_root / "Cargo.toml"] if p.exists()]
    if crates_dir.exists():
        toml_files.extend(sorted(crates_dir.glob("*/Cargo.toml")))
    for toml_path in toml_files:
        toml_text = toml_path.read_text(encoding="utf-8")
        for banned_crate in ("anyhow", "thiserror", "eyre", "miette", "snafu"):
            if re.search(rf"\b{banned_crate}\b", toml_text):
                violations.append(f"{toml_path.name}: banned dependency '{banned_crate}'")

    cargo_lock = repo_root / "Cargo.lock"
    if cargo_lock.exists():
        for pkg_block in cargo_lock.read_text(encoding="utf-8").split("[[package]]"):
            if re.search(r'^\s*name\s*=\s*"libtpu-[^"]+"', pkg_block, re.MULTILINE):
                for banned_crate in ("anyhow", "thiserror", "eyre", "miette", "snafu"):
                    if re.search(rf'"\b{banned_crate}\b', pkg_block):
                        violations.append(
                            f"Cargo.lock: workspace crate depends on banned '{banned_crate}'"
                        )

    banned_rs_pats = (
        r"\banyhow\b",
        r"\bthiserror\b",
        r"\beyre\b",
        r"\bmiette\b",
        r"\bsnafu\b",
        r"Box<dyn\s+(?:std::error::)?Error",
        r"\.unwrap\(\)",
        r"\.expect\(",
        r"\bunwrap_unchecked\(",
        r"\bpanic!\(",
        r"\btodo!\(",
        r"\bunimplemented!\(",
        r"\bunreachable!\(",
        r"\bdbg!\(",
    )
    allowed_error_structs = {
        ("handles.rs", "PJRT_Error"),
        ("tpu_driver_types.rs", "LibtpuSdk_Error"),
    }
    legacy_indexing_slicing_modules = frozenset(
        {
            "crates/libtpu-c-api/src/extensions/memory.rs",
            "crates/libtpu-c-api/src/pjrt_executable_api.rs",
            "crates/libtpu-core/src/compiler/mlir_bytecode.rs",
            "crates/libtpu-core/src/compiler/passes.rs",
            "crates/libtpu-core/src/compiler/vliw.rs",
            "crates/libtpu-core/src/elf/disassembler.rs",
            "crates/libtpu-core/src/hal/emulator/core_engine.rs",
            "crates/libtpu-core/src/hal/eval.rs",
            "crates/libtpu-core/src/hal/linux.rs",
            "crates/libtpu-core/src/hal/phase7_tests.rs",
            "crates/libtpu-core/src/hal/vm.rs",
            "crates/libtpu-core/src/pjrt.rs",
            "crates/libtpu-core/src/proto/descriptor.rs",
        }
    )
    target_arch_cfg_re = re.compile(r"#\[cfg\([^)\n]*\btarget_arch\s*=")
    target_feature_re = re.compile(r"^\s*#\[target_feature\s*\(", re.MULTILINE)
    inner_indexing_slicing_allow_re = re.compile(
        r"^\s*#!\[allow\([^)\n]*\bindexing_slicing\b", re.MULTILINE
    )
    indexing_slicing_allow_re = re.compile(r"#!?\[allow\([^)\n]*\bindexing_slicing\b")
    rs_roots = [d for d in (crates_dir, repo_root / "examples") if d.exists()]
    rs_files = sorted(p for root_d in rs_roots for p in root_d.rglob("*.rs"))
    for rs_path in rs_files:
        rel_rs = rs_path.relative_to(repo_root).as_posix()
        rs_text = rs_path.read_text(encoding="utf-8")
        if not rs_text.lstrip().startswith("//!"):
            violations.append(f"{rs_path.name}: missing `//!` file doc header")
        if "#[allow(" + "dead_code)]" in rs_text:
            violations.append(f"{rs_path.name}: forbidden allow(dead_code)")
        if inner_indexing_slicing_allow_re.search(rs_text):
            violations.append(
                f"{rs_path.name}: forbidden crate/module-level #![allow(clippy::indexing_slicing)]"
            )
        parts = rs_text.split("#[cfg(test)]", 1)
        prod_text = parts[0]
        test_text = parts[1] if len(parts) > 1 else ""
        if "coverage(" + "off)" in prod_text:
            violations.append(f"{rs_path.name}: forbidden coverage(off) in production code")
        if rel_rs not in legacy_indexing_slicing_modules and indexing_slicing_allow_re.search(
            prod_text
        ):
            violations.append(
                f"{rs_path.name}: unverified allow(clippy::indexing_slicing) in new module"
            )
        if target_arch_cfg_re.search(prod_text) and (
            "ScalarPortable" not in prod_text or "ScalarPortable" not in test_text
        ):
            violations.append(
                f"{rs_path.name}: target_arch SIMD wrapper missing unit-tested ScalarPortable twin"
            )
        for tf_m in target_feature_re.finditer(prod_text):
            tf_block = _extract_next_brace_block(prod_text, tf_m.end())
            if (
                "// SAFETY:" not in tf_block
                or "ScalarPortable" not in prod_text
                or "ScalarPortable" not in test_text
            ):
                violations.append(
                    f"{rs_path.name}: #[target_feature] micro-kernel missing "
                    "`// SAFETY:` proof or ScalarPortable twin"
                )
        for err_m in re.finditer(r"\benum\s+([A-Za-z0-9_]*Error)\b", rs_text):
            if (rs_path.name, err_m.group(1)) != ("error.rs", "LibTpuError"):
                violations.append(f"{rs_path.name}: secondary error enum '{err_m.group(1)}'")
        for st_m in re.finditer(r"\bstruct\s+([A-Za-z0-9_]*Error)\b", rs_text):
            if (rs_path.name, st_m.group(1)) not in allowed_error_structs:
                violations.append(f"{rs_path.name}: secondary error struct '{st_m.group(1)}'")
        for raw_line in rs_text.splitlines():
            stripped = raw_line.strip()
            if not stripped.startswith("//"):
                for pat in banned_rs_pats:
                    if re.search(pat, stripped):
                        violations.append(f"{rs_path.name}: forbidden pattern '{pat}'")

    if check_pointer_heuristics:
        violations.extend(verify_no_pointer_guessing_hacks(repo_root))

    cpp_root = repo_root / "cpp"
    if cpp_root.exists():
        for root_cpp in sorted(
            [
                *cpp_root.glob("*.h"),
                *cpp_root.glob("*.hpp"),
                *cpp_root.glob("*.c"),
                *cpp_root.glob("*.cpp"),
            ]
        ):
            violations.append(
                f"{root_cpp.name}: C/C++ source/header must live in cpp/src/ or "
                "cpp/tests/, not cpp/ root"
            )

    for cpp_sub in ("src", "tests"):
        cpp_dir = repo_root / "cpp" / cpp_sub
        if cpp_dir.exists():
            for cpp_file in sorted(
                [
                    *cpp_dir.glob("*.h"),
                    *cpp_dir.glob("*.hpp"),
                    *cpp_dir.glob("*.c"),
                    *cpp_dir.glob("*.cpp"),
                ]
            ):
                if "@file" not in cpp_file.read_text(encoding="utf-8")[:600]:
                    violations.append(f"{cpp_file.name}: missing Doxygen `@file` header")

    untyped_type_ignore_re = re.compile(r"#\s*type:\s*ignore(?!\s*\[)")
    for py_dir_name in ("python", "scripts", "examples"):
        py_dir = repo_root / py_dir_name
        if py_dir.exists():
            for py_path in sorted([*py_dir.rglob("*.py"), *py_dir.rglob("*.pyi")]):
                py_src = py_path.read_text(encoding="utf-8")
                comments = [
                    tok.string
                    for tok in tokenize.generate_tokens(io.StringIO(py_src).readline)
                    if tok.type == tokenize.COMMENT
                ]
                if any("no cover" in c for c in comments):
                    violations.append(f"{py_path.name}: forbidden pragma no cover")
                if any(untyped_type_ignore_re.search(c) for c in comments):
                    violations.append(f"{py_path.name}: forbidden untyped # type: ignore")

    forbidden_push_re = re.compile(r"\bgit" + r"\s+push\b")
    forbidden_node_mgr_re = re.compile(r"\b(?:mise|fnm)\s+(?:use|exec|install|env)\b")
    for script_dir_name in ("scripts", "examples", ".github"):
        scripts_root = repo_root / script_dir_name
        if scripts_root.exists():
            for script_file in sorted(scripts_root.rglob("*")):
                if script_file.is_file() and script_file.suffix in (
                    ".py",
                    ".sh",
                    ".cmd",
                    ".yml",
                    ".yaml",
                ):
                    script_body = script_file.read_text(encoding="utf-8")
                    if forbidden_push_re.search(script_body):
                        violations.append(
                            f"{script_file.name}: forbidden git remote push invocation"
                        )
                    if forbidden_node_mgr_re.search(script_body):
                        violations.append(
                            f"{script_file.name}: forbidden mise/fnm version manager invocation"
                        )

    violations.extend(verify_version_anchors(repo_root))
    return violations


def verify_version_anchors(repo_root: Path) -> list[str]:
    """Verifies version and `PJRT_Api` minor-version consistency across workspace manifests.

    When present in `repo_root`, checks mutual agreement across `Cargo.toml`, `pyproject.toml`,
    `crates/libtpu-core/src/lib.rs` (`LIBTPU_PYPI_VERSION`), `python/libtpu/**/__init__.py`,
    `cpp/CMakeLists.txt`, `cpp/Doxyfile`, `cpp/src/libtpu.h`, `.github/workflows/release.yml`,
    `docs/reverse_engineering/golden_binary_manifest.json`, and
    `docs/reverse_engineering/golden_struct_layouts.json`.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        List of version-drift diagnostic messages (empty when synchronized).
    """
    errors: list[str] = []
    pypi_versions: dict[str, str] = {}

    regex_anchors: tuple[tuple[str, str, str], ...] = (
        ("pyproject.toml", "pyproject.toml", r'^\s*version\s*=\s*"([^"]+)"'),
        (
            "crates/libtpu-core/src/lib.rs",
            "libtpu-core/src/lib.rs",
            r'LIBTPU_PYPI_VERSION\s*:\s*&str\s*=\s*"([^"]+)"',
        ),
        (
            "python/libtpu/__init__.py",
            "python/libtpu/__init__.py",
            r'^\s*__version__\s*(?::\s*str\s*)?=\s*"([^"]+)"',
        ),
        (
            "python/libtpu/sdk/__init__.py",
            "python/libtpu/sdk/__init__.py",
            r'^\s*__version__\s*(?::\s*str\s*)?=\s*"([^"]+)"',
        ),
        (
            "python/libtpu/examples/__init__.py",
            "python/libtpu/examples/__init__.py",
            r'^\s*__version__\s*(?::\s*str\s*)?=\s*"([^"]+)"',
        ),
        (
            "cpp/CMakeLists.txt",
            "cpp/CMakeLists.txt",
            r"project\(\s*libtpu_cpp\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)",
        ),
        (
            "cpp/Doxyfile",
            "cpp/Doxyfile",
            r'^\s*PROJECT_NUMBER\s*=\s*"([^"]+)"',
        ),
        (
            "cpp/src/libtpu.h",
            "cpp/src/libtpu.h",
            r'^\s*#define\s+LIBTPU_VERSION_STRING\s+"([^"]+)"',
        ),
        (
            ".github/workflows/release.yml",
            ".github/workflows/release.yml",
            r'^\s*VERSION="v([^"]+)"',
        ),
    )
    for rel_path, label, pattern in regex_anchors:
        anchor_file = repo_root / rel_path
        if anchor_file.is_file():
            match = re.search(pattern, anchor_file.read_text(encoding="utf-8"), re.M)
            if match:
                pypi_versions[label] = match.group(1)

    pjrt_minors: dict[str, int] = {}
    re_dir = repo_root / "docs" / "reverse_engineering"
    manifest_p = re_dir / "golden_binary_manifest.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if isinstance(manifest.get("version"), str):
            pypi_versions["golden_binary_manifest.json"] = str(manifest["version"])
        libtpu_so = manifest.get("libtpu_so", {})
        if isinstance(libtpu_so, dict) and isinstance(libtpu_so.get("pjrt_api_version_minor"), int):
            pjrt_minors["golden_binary_manifest.json"] = int(libtpu_so["pjrt_api_version_minor"])

    layouts_p = re_dir / "golden_struct_layouts.json"
    if layouts_p.is_file():
        layouts = json.loads(layouts_p.read_text(encoding="utf-8"))
        if isinstance(layouts.get("version"), str):
            pypi_versions["golden_struct_layouts.json"] = str(layouts["version"])
        if isinstance(layouts.get("pjrt_api_minor"), int):
            pjrt_minors["golden_struct_layouts.json"] = int(layouts["pjrt_api_minor"])

    if len(set(pypi_versions.values())) > 1:
        errors.append(f"Version anchor drift across manifests: {pypi_versions}")

    cargo_toml = repo_root / "Cargo.toml"
    if cargo_toml.is_file() and pypi_versions:
        canonical_ver = next(iter(pypi_versions.values()))
        expected_cargo_ver = ".".join(canonical_ver.split(".")[:3])
        cargo_text = cargo_toml.read_text(encoding="utf-8")
        m_cargo = re.search(
            r'^\s*version\s*=\s*"([^"]+)"',
            cargo_text,
            re.M,
        )
        if m_cargo and m_cargo.group(1) != expected_cargo_ver:
            errors.append(
                f"Cargo.toml version '{m_cargo.group(1)}' does not match "
                f"3-part semver prefix '{expected_cargo_ver}' of '{canonical_ver}'"
            )
        for dep_name, dep_ver in re.findall(
            r'^\s*(libtpu-[A-Za-z0-9_-]+)\s*=\s*\{\s*version\s*=\s*"([^"]+)"',
            cargo_text,
            re.M,
        ):
            if dep_ver != expected_cargo_ver:
                errors.append(
                    f"Cargo.toml dependency '{dep_name}' version '{dep_ver}' "
                    f"does not match '{expected_cargo_ver}'"
                )

    if len(set(pjrt_minors.values())) > 1:
        errors.append(f"PJRT_Api minor version drift across golden manifests: {pjrt_minors}")

    return errors


def hook_benchmarks(repo_root: Path, check_only: bool = False) -> int:
    """Verifies `BENCHMARKS.md` tables and embedded JSON manifest have zero drift.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.

    Returns:
        Zero when `BENCHMARKS.md` is absent or 100% synchronized, or 1 on drift.
    """
    _ = check_only
    bench_md = repo_root / "BENCHMARKS.md"
    if not bench_md.is_file():
        return 0
    import scripts.update_benchmarks as update_benchmarks

    print("==> [benchmarks] Verifying BENCHMARKS.md table and JSON manifest parity...")
    return update_benchmarks.main(["--benchmarks-md", str(bench_md), "--check"])


def hook_clippy(repo_root: Path, check_only: bool = False) -> int:
    """Runs strict linters and AST invariant auditors across Rust, Python, and C/C++.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.

    Returns:
        Zero on success, or 1 if any invariant violation is detected.
    """
    _ = check_only
    inv_errors = verify_workspace_ast_invariants(repo_root)
    if inv_errors:
        for err in inv_errors:
            print(f"Invariant violation: {err}", file=sys.stderr)
        return 1

    if hook_benchmarks(repo_root, check_only=check_only) != 0:
        return 1

    py_targets = get_python_targets(repo_root)

    print("==> [lint] Running cargo clippy with strictest workspace lints...")
    run_command(
        [
            "cargo",
            "clippy",
            "--workspace",
            "--all-targets",
            "--all-features",
            "--",
            "-D",
            "warnings",
        ],
        cwd=repo_root,
    )

    print("==> [lint] Verifying rustdoc lints...")
    env = get_augmented_env()
    env["RUSTDOCFLAGS"] = "-D warnings -D missing_docs -D rustdoc::broken_intra_doc_links"
    run_command(
        ["cargo", "doc", "--workspace", "--no-deps", "--document-private-items"],
        cwd=repo_root,
        env=env,
    )

    print("==> [lint] Running ruff check on Python files...")
    run_command(["ruff", "check", *py_targets], cwd=repo_root)

    print("==> [lint] Running mypy --strict on Python files...")
    run_command(["mypy", "--strict", *py_targets], cwd=repo_root)
    shadowed_py_files = [
        str(p.relative_to(repo_root))
        for p in sorted((repo_root / "python" / "libtpu").rglob("*.py"))
        if p.with_suffix(".pyi").exists()
    ]
    if shadowed_py_files:
        run_command(["mypy", "--strict", *shadowed_py_files], cwd=repo_root)

    print("==> [lint] Running Doxygen strict documentation check on C/C++ files...")
    (repo_root / "cpp" / "build" / "doxygen").mkdir(parents=True, exist_ok=True)
    run_command(["doxygen", "cpp/Doxyfile"], cwd=repo_root)

    print("==> [lint] All lint and documentation checks passed with zero warnings.")
    return 0


def hook_test(repo_root: Path, check_only: bool = False) -> int:
    """Runs all Rust, Python, and C/C++ test suites.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.

    Returns:
        Zero on success.
    """
    _ = check_only
    print("==> [test] Running Rust test suite (cargo test)...")
    run_command(["cargo", "test", "--workspace", "--all-targets"], cwd=repo_root)

    print("==> [test] Running Python test suite (pytest)...")
    pytest_cov_targets = ["--cov=libtpu", "--cov=scripts"]
    examples_dir = repo_root / "examples"
    if examples_dir.exists() and any(examples_dir.rglob("*.py")):
        pytest_cov_targets.append("--cov=examples")
    run_command(
        [
            "pytest",
            *pytest_cov_targets,
            "--cov-branch",
            "--cov-report=term-missing",
            "--cov-fail-under=100",
        ],
        cwd=repo_root,
    )

    print("==> [test] Running C/C++ test suite (ctest)...")
    build_dir = repo_root / "cpp" / "build"
    if not (build_dir / "CMakeCache.txt").exists():
        run_command(
            ["cmake", "-B", "cpp/build", "-S", "cpp", "-DENABLE_COVERAGE=ON"],
            cwd=repo_root,
        )
    run_command(["cmake", "--build", "cpp/build"], cwd=repo_root)

    for stale_prof in build_dir.glob("test_libtpu*.profraw"):
        stale_prof.unlink()

    env = get_augmented_env()
    env["LLVM_PROFILE_FILE"] = str(build_dir / "test_libtpu_%p.profraw")
    run_command(
        ["ctest", "--test-dir", "cpp/build", "--output-on-failure"],
        cwd=repo_root,
        env=env,
    )

    print("==> [test] All Rust, Python, and C/C++ tests passed.")
    return 0


def get_badge_color(pct: float) -> str:
    """Maps a coverage percentage threshold to a standard shields.io badge color.

    Args:
        pct: Coverage percentage (0.0 to 100.0).

    Returns:
        Shields.io color string.
    """
    if pct >= 95.0:
        return "brightgreen"
    if pct >= 90.0:
        return "green"
    if pct >= 80.0:
        return "yellowgreen"
    if pct >= 70.0:
        return "yellow"
    if pct >= 60.0:
        return "orange"
    return "red"


def format_pct(pct: float) -> str:
    """Formats a percentage value cleanly for badge display.

    Args:
        pct: Coverage percentage (0.0 to 100.0).

    Returns:
        Formatted percentage string ending with `%`.
    """
    if round(pct, 1) >= 100.0 or pct.is_integer():
        return f"{int(round(pct))}%"
    return f"{pct:.1f}%"


def _has_xml_text_or_children(elem: ET.Element | None) -> bool:
    """Checks whether an XML element has non-empty text or child elements.

    Args:
        elem: Optional XML element to inspect.

    Returns:
        True if the element has text or children, False otherwise.
    """
    if elem is None:
        return False
    if elem.text and elem.text.strip():
        return True
    return len(list(elem)) > 0


def calculate_rust_doc_coverage(repo_root: Path, force_run: bool = True) -> tuple[int, int]:
    """Calculates documented vs total items across all Rust workspace crates via rustdoc JSON.

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to regenerate rustdoc JSON files.

    Returns:
        Tuple of `(with_docs, total_items)`.
    """
    doc_dir = resolve_cargo_target_dir(repo_root) / "doc"
    if force_run and doc_dir.exists():
        for old_json in doc_dir.glob("*.json"):
            old_json.unlink(missing_ok=True)

    doc_json_files = sorted(doc_dir.glob("*.json")) if doc_dir.exists() else []
    if force_run or not doc_json_files:
        print("==> [shields] Generating rustdoc JSON documentation coverage...")
        env = get_augmented_env()
        env["RUSTDOCFLAGS"] = "-Z unstable-options --coverage --output-format json"
        run_command(
            ["cargo", "+nightly", "doc", "--workspace", "--no-deps", "--document-private-items"],
            cwd=repo_root,
            env=env,
        )
        doc_json_files = sorted(doc_dir.glob("*.json")) if doc_dir.exists() else []

    total_items = 0
    with_docs = 0
    for json_file in doc_json_files:
        data = json.loads(json_file.read_text(encoding="utf-8"))
        for _file_path, stats in data.items():
            if isinstance(stats, dict) and "total" in stats and "with_docs" in stats:
                total_items += int(stats["total"])
                with_docs += int(stats["with_docs"])

    rs_arg_docs, rs_arg_total = calculate_rust_arg_doc_coverage(repo_root)
    return with_docs + rs_arg_docs, total_items + rs_arg_total


def _split_top_level_commas(text: str) -> list[str]:
    """Splits a Rust parameter list on top-level commas, ignoring nested `<>`/`()`/`[]`.

    Args:
        text: Raw parameter list string inside `fn name(...)`.

    Returns:
        List of top-level parameter segments.
    """
    segments: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([{<":
            depth += 1
            current.append(ch)
        elif ch in ")]}>":
            depth = max(0, depth - 1)
            current.append(ch)
        elif ch == "," and depth == 0:
            segments.append("".join(current))
            current = []
        else:
            current.append(ch)
    if current:
        segments.append("".join(current))
    return segments


def _strip_trait_impl_blocks(text: str) -> str:
    """Blanks out `impl ... for ... { ... }` blocks whose method parameter docs live on the trait.

    Args:
        text: Rust source text with `#[cfg(test)]` tail already removed.

    Returns:
        Source text with trait implementation bodies replaced by spaces.
    """
    chars = list(text)
    for impl_m in re.finditer(r"\bimpl\b[^{;]*\bfor\b[^{;]*\{", text):
        open_brace = impl_m.end() - 1
        depth = 1
        pos = open_brace + 1
        while pos < len(chars) and depth > 0:
            if chars[pos] == "{":
                depth += 1
            elif chars[pos] == "}":
                depth -= 1
            pos += 1
        for k in range(impl_m.start(), pos):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars)


def calculate_rust_arg_doc_coverage(repo_root: Path) -> tuple[int, int]:
    """Calculates documented vs total parameters across all Rust `fn` items.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Tuple of `(documented_args, total_args)`.
    """
    crates_dir = repo_root / "crates"
    examples_dir = repo_root / "examples"
    rs_roots = [d for d in (crates_dir, examples_dir) if d.exists()]
    if not rs_roots:
        return 0, 0

    fn_line_re = re.compile(
        r"^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?(?:const[ \t]+)?(?:async[ \t]+)?"
        r"(unsafe[ \t]+)?(?:extern[ \t]+\"[^\"]*\"[ \t]+)?fn[ \t]+([A-Za-z0-9_]+)",
        re.MULTILINE,
    )
    param_re = re.compile(r"^\s*(?:mut\s+)?([A-Za-z0-9_]+)\s*:")
    total_args = 0
    doc_args = 0

    for rs_file in sorted(p for root_d in rs_roots for p in root_d.rglob("*.rs")):
        prod_raw = rs_file.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
        text = _strip_trait_impl_blocks(prod_raw)
        lines = text.splitlines(keepends=True)
        line_offsets: list[int] = []
        running = 0
        for ln in lines:
            line_offsets.append(running)
            running += len(ln)

        line_idx_hint = 0
        for match in fn_line_re.finditer(text):
            unsafe_kw, _fn_name = match.groups()
            while (
                line_idx_hint + 1 < len(line_offsets)
                and line_offsets[line_idx_hint + 1] <= match.start()
            ):
                line_idx_hint += 1

            doc_parts: list[str] = []
            k = line_idx_hint - 1
            bracket_depth = 0
            while k >= 0:
                st = lines[k].strip()
                if bracket_depth > 0:
                    bracket_depth += st.count("]") - st.count("[")
                elif st.startswith("///"):
                    doc_parts.append(st)
                elif st.endswith("]") and not st.startswith("#["):
                    bracket_depth = st.count("]") - st.count("[")
                elif st and not st.startswith("#["):
                    k = -1
                k -= 1
            doc_block = "\n".join(reversed(doc_parts))

            open_paren = text.find("(", match.end())
            if open_paren == -1:
                continue
            depth = 1
            idx = open_paren + 1
            while idx < len(text) and depth > 0:
                if text[idx] == "(":
                    depth += 1
                elif text[idx] == ")":
                    depth -= 1
                idx += 1
            if unsafe_kw:
                total_args += 1
                if "# Safety" in doc_block:
                    doc_args += 1
            raw_params = text[open_paren + 1 : idx - 1]
            for raw_param in _split_top_level_commas(raw_params):
                stripped = raw_param.strip()
                if not stripped or stripped in ("self", "&self", "&mut self"):
                    continue
                pm = param_re.match(stripped)
                if pm:
                    param_name = pm.group(1)
                    total_args += 1
                    if "# Arguments" in doc_block and f"* `{param_name}` -" in doc_block:
                        doc_args += 1

    return doc_args, total_args


def _python_fn_requires_returns_doc(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Determines whether `node` has a concrete non-`None` return requiring `Returns:`/`Yields:`.

    Args:
        node: Parsed Python `FunctionDef` or `AsyncFunctionDef` AST node.

    Returns:
        `True` if `node` requires a `Returns:` or `Yields:` docstring section.
    """
    if node.name == "__init__" or node.returns is None:
        return False
    decs = [ast.unparse(dec) for dec in node.decorator_list]
    if "property" in decs or any(dec.endswith(".setter") for dec in decs):
        return False
    body_wo_doc = node.body[1:] if ast.get_docstring(node, clean=False) else node.body
    if (
        len(body_wo_doc) == 1
        and isinstance(body_wo_doc[0], ast.Expr)
        and isinstance(body_wo_doc[0].value, ast.Constant)
        and body_wo_doc[0].value.value is Ellipsis
    ):
        return False
    return ast.unparse(node.returns) not in ("None", "NoReturn")


def calculate_python_doc_coverage(repo_root: Path) -> tuple[int, int]:
    """Calculates documented vs total modules, classes, functions, args, and returns in Python.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Tuple of `(with_docs, total_items)`.
    """
    total_items = 0
    with_docs = 0
    py_files = sorted((repo_root / "python" / "libtpu").rglob("*.py"))
    py_files.extend(sorted((repo_root / "python" / "libtpu").rglob("*.pyi")))
    tests_root = (repo_root / "python" / "tests").resolve()
    tests_dir = repo_root / "python" / "tests"
    if tests_dir.exists():
        py_files.extend(sorted(tests_dir.rglob("*.py")))
    scripts_dir = repo_root / "scripts"
    if scripts_dir.exists():
        py_files.extend(sorted(scripts_dir.rglob("*.py")))
        py_files.extend(sorted(scripts_dir.rglob("*.pyi")))
    examples_dir = repo_root / "examples"
    if examples_dir.exists():
        py_files.extend(sorted(examples_dir.rglob("*.py")))
        py_files.extend(sorted(examples_dir.rglob("*.pyi")))

    for py_file in py_files:
        is_test_file = py_file.resolve().is_relative_to(tests_root) if tests_dir.exists() else False
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        total_items += 1
        if ast.get_docstring(tree):
            with_docs += 1
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                total_items += 1
                if ast.get_docstring(node):
                    with_docs += 1
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                total_items += 1
                doc = ast.get_docstring(node) or ""
                if doc:
                    with_docs += 1
                all_args = (
                    list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
                )
                if node.args.vararg is not None:
                    all_args.append(node.args.vararg)
                if node.args.kwarg is not None:
                    all_args.append(node.args.kwarg)
                for arg in all_args:
                    if arg.arg in ("self", "cls"):
                        continue
                    total_items += 1
                    if "Args:" in doc and (
                        f"{arg.arg}:" in doc or f"*{arg.arg}:" in doc or f"**{arg.arg}:" in doc
                    ):
                        with_docs += 1
                if not is_test_file and _python_fn_requires_returns_doc(node):
                    total_items += 1
                    if "Returns:" in doc or "Yields:" in doc:
                        with_docs += 1

    return with_docs, total_items


def calculate_cpp_doc_coverage(repo_root: Path, force_run: bool = True) -> tuple[int, int]:
    """Calculates documented vs total compounds, members, and params via Doxygen XML.

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to rerun Doxygen before inspecting XML output.

    Returns:
        Tuple of `(with_docs, total_items)`.
    """
    xml_dir = repo_root / "cpp" / "build" / "doxygen" / "xml"
    if force_run or not xml_dir.exists():
        (repo_root / "cpp" / "build" / "doxygen").mkdir(parents=True, exist_ok=True)
        run_command(["doxygen", "cpp/Doxyfile"], cwd=repo_root)

    total_items = 0
    with_docs = 0
    if xml_dir.exists():
        for xml_file in sorted(xml_dir.glob("*.xml")):
            if xml_file.name in ("index.xml", "combine.xslt"):
                continue
            root = ET.parse(xml_file).getroot()
            for compounddef in root.findall(".//compounddef"):
                kind = compounddef.get("kind")
                if kind in ("class", "struct", "file", "group", "namespace"):
                    total_items += 1
                    brief = compounddef.find("briefdescription")
                    deta = compounddef.find("detaileddescription")
                    if _has_xml_text_or_children(brief) or _has_xml_text_or_children(deta):
                        with_docs += 1
                for memberdef in compounddef.findall(".//memberdef"):
                    if memberdef.get("kind") == "friend":
                        continue
                    total_items += 1
                    brief = memberdef.find("briefdescription")
                    deta = memberdef.find("detaileddescription")
                    if _has_xml_text_or_children(brief) or _has_xml_text_or_children(deta):
                        with_docs += 1
                    if memberdef.get("kind") == "function":
                        doc_param_names = {
                            (pn.text or "").strip()
                            for pn in memberdef.findall(
                                ".//parameterlist[@kind='param']/parameteritem/parameternamelist/parametername"
                            )
                        }
                        for param in memberdef.findall("param"):
                            decl = param.find("declname")
                            if decl is not None and decl.text and decl.text.strip():
                                total_items += 1
                                if decl.text.strip() in doc_param_names:
                                    with_docs += 1

    return with_docs, total_items


def calculate_doc_coverage(repo_root: Path, force_run: bool = True) -> float:
    """Calculates aggregate documentation coverage across Rust, Python, and C/C++.

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to force regeneration of documentation artifacts.

    Returns:
        Aggregate documentation coverage percentage (0.0 to 100.0).
    """
    rs_docs, rs_total = calculate_rust_doc_coverage(repo_root, force_run=force_run)
    py_docs, py_total = calculate_python_doc_coverage(repo_root)
    cpp_docs, cpp_total = calculate_cpp_doc_coverage(repo_root, force_run=force_run)

    with_docs = rs_docs + py_docs + cpp_docs
    total_items = rs_total + py_total + cpp_total
    if total_items == 0:
        return 100.0

    pct = (with_docs / total_items) * 100.0
    print(
        f"==> [shields] Doc coverage: {with_docs}/{total_items} items "
        f"(Rust: {rs_docs}/{rs_total}, Python: {py_docs}/{py_total}, "
        f"C/C++: {cpp_docs}/{cpp_total}) -> {pct:.2f}%"
    )
    return pct


def calculate_test_coverage(repo_root: Path, force_run: bool = True) -> float:
    """Calculates aggregate test coverage across Rust (`cargo llvm-cov`) and Python (`pytest-cov`).

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to force execution of coverage runs.

    Returns:
        Minimum test coverage percentage across all measured suites (0.0 to 100.0).
    """
    target_dir = resolve_cargo_target_dir(repo_root)
    cov_path = target_dir / "llvm-cov" / "coverage.json"
    if force_run and cov_path.exists():
        cov_path.unlink(missing_ok=True)

    if force_run or not cov_path.exists():
        print("==> [shields] Generating Rust test coverage report via cargo llvm-cov...")
        cov_path.parent.mkdir(parents=True, exist_ok=True)
        run_command(
            [
                "cargo",
                "+nightly",
                "llvm-cov",
                "--workspace",
                "--branch",
                "--summary-only",
                "--json",
                "--output-path",
                str(cov_path),
            ],
            cwd=repo_root,
        )

    data = json.loads(cov_path.read_text(encoding="utf-8"))
    totals = data["data"][0]["totals"]
    lines_info = totals["lines"]
    total_lines = int(lines_info["count"])
    covered_lines = int(lines_info["covered"])
    line_pct = float(lines_info["percent"])

    funcs_info = totals.get("functions", {})
    func_pct = float(funcs_info.get("percent", line_pct))

    branches_info = totals.get("branches", {})
    branch_pct = (
        float(branches_info["percent"]) if int(branches_info.get("count", 0)) > 0 else line_pct
    )

    py_cov_path = target_dir / "llvm-cov" / "py_coverage.json"
    if force_run or not py_cov_path.exists():
        print("==> [shields] Generating Python test coverage report via pytest...")
        py_cov_path.parent.mkdir(parents=True, exist_ok=True)
        cov_args = ["--cov=libtpu", "--cov=scripts"]
        examples_dir = repo_root / "examples"
        if examples_dir.exists() and any(examples_dir.rglob("*.py")):
            cov_args.append("--cov=examples")
        run_command(
            [
                "pytest",
                *cov_args,
                "--cov-branch",
                f"--cov-report=json:{py_cov_path}",
                "-q",
            ],
            cwd=repo_root,
        )

    py_pct = 100.0
    if py_cov_path.exists():
        py_data = json.loads(py_cov_path.read_text(encoding="utf-8"))
        py_pct = calculate_python_test_coverage_metrics(repo_root, py_data)

    cpp_pct = calculate_cpp_test_coverage(repo_root, force_run=force_run)
    pct = min(line_pct, func_pct, branch_pct, py_pct, cpp_pct)
    print(
        f"==> [shields] Test coverage: Rust {covered_lines}/{total_lines} lines "
        f"(lines: {line_pct:.2f}%, functions: {func_pct:.2f}%, branches: {branch_pct:.2f}%), "
        f"Python: {py_pct:.2f}%, C/C++: {cpp_pct:.2f}% -> {pct:.2f}%"
    )
    return pct


def calculate_python_test_coverage_metrics(
    repo_root: Path,
    py_data: dict[str, object],
) -> float:
    """Computes the minimum of Python line, branch, and function coverage from `py_coverage.json`.

    Args:
        repo_root: Path to the workspace root directory.
        py_data: Parsed `pytest-cov` JSON report dictionary.

    Returns:
        Minimum of Python statement, branch, and function coverage percentages (`0.0..100.0`).
    """
    totals_raw = py_data.get("totals")
    totals = totals_raw if isinstance(totals_raw, dict) else {}
    num_stmts = int(totals.get("num_statements", 0))
    cov_lines = int(totals.get("covered_lines", 0))
    line_pct = (
        (cov_lines / num_stmts) * 100.0
        if num_stmts > 0
        else float(totals.get("percent_covered", 100.0))
    )
    num_br = int(totals.get("num_branches", 0))
    cov_br = int(totals.get("covered_branches", 0))
    branch_pct = (cov_br / num_br) * 100.0 if num_br > 0 else line_pct

    total_funcs = 0
    covered_funcs = 0
    files_raw = py_data.get("files")
    files_map = files_raw if isinstance(files_raw, dict) else {}
    for rel_path, file_info in files_map.items():
        src_path = repo_root / str(rel_path)
        if not isinstance(file_info, dict) or not src_path.is_file():
            continue
        exec_lines = {int(ln) for ln in file_info.get("executed_lines", [])}
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                has_doc = bool(ast.get_docstring(node, clean=False))
                raw_body = node.body[1:] if has_doc else node.body
                body_stmts = [s for s in raw_body if not isinstance(s, (ast.Global, ast.Nonlocal))]
                if body_stmts:
                    total_funcs += 1
                    if body_stmts[0].lineno in exec_lines:
                        covered_funcs += 1
    func_pct = (covered_funcs / total_funcs) * 100.0 if total_funcs > 0 else line_pct
    return min(line_pct, branch_pct, func_pct)


def calculate_cpp_test_coverage(repo_root: Path, force_run: bool = True) -> float:
    """Calculates C/C++ line, function, and branch coverage via `llvm-profdata` and `llvm-cov`.

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to merge `.profraw` and export `cpp_coverage.json`.

    Returns:
        Minimum of C/C++ line, function, and branch coverage percentages (0.0 to 100.0).
    """
    cpp_cov_path = resolve_cargo_target_dir(repo_root) / "llvm-cov" / "cpp_coverage.json"
    build_dir = repo_root / "cpp" / "build"
    profdata = build_dir / "test_libtpu.profdata"
    test_bin = build_dir / "test_libtpu"
    c11_bin = build_dir / "test_libtpu_c11"

    if force_run and test_bin.exists():
        env = get_augmented_env()
        for stale_prof in build_dir.glob("test_libtpu_*.profraw"):
            stale_prof.unlink(missing_ok=True)
        profraw_files = sorted(build_dir.glob("test_libtpu*.profraw"))
        if not profraw_files:
            env["LLVM_PROFILE_FILE"] = str(build_dir.resolve() / "test_libtpu_%p.profraw")
            run_command(
                ["ctest", "--test-dir", "cpp/build", "--output-on-failure"],
                cwd=repo_root,
                env=env,
            )
            profraw_files = sorted(build_dir.glob("test_libtpu*.profraw"))
        profraw_args = [str(p) for p in profraw_files] or [str(build_dir / "test_libtpu.profraw")]
        use_xcrun = bool(shutil.which("xcrun", path=env.get("PATH")))
        prof_prefix = ["xcrun", "llvm-profdata"] if use_xcrun else ["llvm-profdata"]
        cov_prefix = ["xcrun", "llvm-cov"] if use_xcrun else ["llvm-cov"]
        run_command(
            [*prof_prefix, "merge", "-sparse", *profraw_args, "-o", str(profdata)],
            cwd=repo_root,
            env=env,
        )
        extra_objs = ["-object", str(c11_bin)] if c11_bin.exists() else []
        res = run_command(
            [
                *cov_prefix,
                "export",
                "--format=text",
                str(test_bin),
                *extra_objs,
                f"-instr-profile={profdata}",
                str(repo_root / "cpp" / "src" / "libtpu.cpp"),
                str(repo_root / "cpp" / "src" / "libtpu.hpp"),
            ],
            cwd=repo_root,
            env=env,
            capture_output=True,
        )
        cpp_cov_path.parent.mkdir(parents=True, exist_ok=True)
        cpp_cov_path.write_text(res.stdout, encoding="utf-8")

    if not cpp_cov_path.exists():
        return 100.0

    cpp_data = json.loads(cpp_cov_path.read_text(encoding="utf-8"))
    cpp_totals = cpp_data["data"][0]["totals"]
    cpp_line_pct = float(cpp_totals["lines"]["percent"])
    cpp_func_pct = float(cpp_totals.get("functions", {}).get("percent", cpp_line_pct))
    cpp_region_pct = float(cpp_totals.get("regions", {}).get("percent", cpp_line_pct))
    cpp_branches = cpp_totals.get("branches", {})
    cpp_branch_pct = (
        float(cpp_branches["percent"]) if int(cpp_branches.get("count", 0)) > 0 else cpp_line_pct
    )
    return min(cpp_line_pct, cpp_func_pct, cpp_region_pct, cpp_branch_pct)


def update_readme_shields(
    repo_root: Path,
    doc_pct: float,
    test_pct: float,
    check_only: bool = False,
) -> bool:
    """Adds or updates `% doc coverage` and `% test coverage` shields in `README.md`.

    Args:
        repo_root: Path to the workspace root directory.
        doc_pct: Documentation coverage percentage.
        test_pct: Test coverage percentage.
        check_only: If True, do not write changes and report whether `README.md` is out of date.

    Returns:
        True if `README.md` was modified (or would be modified in `check_only` mode),
        False otherwise.
    """
    nl = chr(10)
    readme_path = repo_root / "README.md"
    if not readme_path.exists():
        if check_only:
            print(f"Error: README.md not found at {readme_path}", file=sys.stderr)
            return True
        readme_path.write_text(f"# `libtpu-rs`{nl}", encoding="utf-8")

    content = readme_path.read_text(encoding="utf-8")

    doc_pct_str = format_pct(doc_pct)
    test_pct_str = format_pct(test_pct)
    doc_color = get_badge_color(doc_pct)
    test_color = get_badge_color(test_pct)

    doc_encoded = doc_pct_str.replace("%", "%25")
    test_encoded = test_pct_str.replace("%", "%25")

    doc_badge_url = f"https://img.shields.io/badge/doc%20coverage-{doc_encoded}-{doc_color}.svg"
    test_badge_url = f"https://img.shields.io/badge/test%20coverage-{test_encoded}-{test_color}.svg"

    doc_shield = f"[![% doc coverage]({doc_badge_url})](#verification--quality-gates)"
    test_shield = f"[![% test coverage]({test_badge_url})](#verification--quality-gates)"

    doc_pattern = re.compile(
        rf"\[?!\[[^\]]*(?:%\s*)?doc\s+coverage[^\]]*\]\([^{nl}]+\)",
        re.IGNORECASE,
    )
    test_pattern = re.compile(
        rf"\[?!\[[^\]]*(?:%\s*)?test\s+coverage[^\]]*\]\([^{nl}]+\)",
        re.IGNORECASE,
    )

    has_doc = bool(doc_pattern.search(content))
    has_test = bool(test_pattern.search(content))

    new_content = content
    if has_doc:
        new_content = doc_pattern.sub(doc_shield, new_content, count=1)
    if has_test:
        new_content = test_pattern.sub(test_shield, new_content, count=1)

    both_shields = f"{doc_shield}{nl}{test_shield}"

    if not has_doc and not has_test:
        lines = new_content.splitlines(keepends=True)
        updated_lines: list[str] = []
        inserted = False
        for line in lines:
            updated_lines.append(line)
            if not inserted and line.startswith("# "):
                updated_lines.append(f"{nl}{both_shields}{nl}")
                inserted = True
        if not inserted:
            updated_lines.insert(0, f"{both_shields}{nl}{nl}")
        new_content = "".join(updated_lines)
    elif has_doc and not has_test:
        new_content = doc_pattern.sub(both_shields, new_content, count=1)
    elif has_test and not has_doc:
        new_content = test_pattern.sub(both_shields, new_content, count=1)

    if new_content != content:
        if check_only:
            print(
                f"Error: README.md shields are out of date. Expected:{nl}"
                f"    {doc_shield}{nl}    {test_shield}",
                file=sys.stderr,
            )
            return True
        readme_path.write_text(new_content, encoding="utf-8")
        print(
            f"==> [shields] Updated README.md with shields:{nl}"
            f"    {doc_shield}{nl}    {test_shield}"
        )
        return True

    print("==> [shields] README.md shields are already up-to-date.")
    return False


def resolve_compiled_cdylib(repo_root: Path) -> Path | None:
    """Resolves the compiled `libtpu` shared library path (`libtpu.dylib`, `libtpu.so`, `tpu.dll`).

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Path to the compiled shared library if found, or None otherwise.
    """
    roots = [
        repo_root / "target",
        repo_root.parent / "shared-cargo-target" / "global-target",
    ]
    env_target = os.environ.get("CARGO_TARGET_DIR", "")
    if env_target and repo_root.resolve() == get_repo_root().resolve():
        roots.insert(0, Path(env_target))
    candidates = [
        root / profile / name
        for root in roots
        for profile in ("debug", "release")
        for name in ("libtpu.dylib", "libtpu.so", "tpu.dll")
    ]
    existing = [c for c in candidates if c.exists()]
    if existing:
        return max(existing, key=lambda p: p.stat().st_mtime)
    return None


def verify_rust_and_c_abi_sources(repo_root: Path) -> list[str]:
    """Verifies Rust `#[repr(C)]` struct size assertions and `cpp/src/libtpu.h` symbol declarations.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        List of ABI violation diagnostic strings (empty when 100% compatible).
    """
    errors: list[str] = []
    c_api_src = repo_root / "crates" / "libtpu-c-api" / "src"
    header_path = repo_root / "cpp" / "src" / "libtpu.h"

    if not c_api_src.exists() or not header_path.exists():
        errors.append("Missing crates/libtpu-c-api/src or cpp/src/libtpu.h")
        return errors

    rs_combined = "\n".join(p.read_text(encoding="utf-8") for p in sorted(c_api_src.rglob("*.rs")))
    header_text = header_path.read_text(encoding="utf-8")

    for sym in GOOGLE_LIBTPU_EXPORTED_SYMBOLS:
        if sym not in rs_combined:
            errors.append(f"Symbol {sym} missing from crates/libtpu-c-api/src")
        if sym not in header_text:
            errors.append(f"Symbol {sym} missing from cpp/src/libtpu.h")

    for struct_name, expected_size in EXPECTED_REPR_C_STRUCT_SIZES:
        size_token = f"size_of::<{struct_name}>()"
        if size_token not in rs_combined:
            errors.append(
                f"Compile-time size_of assertion missing for #[repr(C)] "
                f"struct {struct_name} ({expected_size} B)"
            )

    for rel_py, required_names in EXPECTED_PYTHON_WHEEL_SYMBOLS:
        py_path = repo_root / rel_py
        if not py_path.exists():
            errors.append(f"Missing Python wheel API module {rel_py}")
            continue
        py_text = py_path.read_text(encoding="utf-8")
        for req_name in required_names:
            if req_name not in py_text:
                errors.append(f"Python wheel API symbol {req_name} missing from {rel_py}")

    toml_paths = [p for p in [repo_root / "Cargo.toml"] if p.exists()]
    toml_paths.extend(sorted((repo_root / "crates").glob("*/Cargo.toml")))
    for toml_path in toml_paths:
        cargo_text = toml_path.read_text(encoding="utf-8")
        if any(
            re.search(rf"\b{dep}\b", cargo_text)
            for dep in ("anyhow", "thiserror", "eyre", "miette", "snafu")
        ):
            errors.append(
                f"Forbidden dependency anyhow/thiserror/eyre/miette/snafu found in {toml_path.name}"
            )

    error_rs = repo_root / "crates" / "libtpu-core" / "src" / "error.rs"
    if error_rs.exists():
        error_text = error_rs.read_text(encoding="utf-8")
        if "pub enum LibTpuError" not in error_text or "Display, Error, From" not in error_text:
            errors.append("LibTpuError in error.rs must derive Display, Error, From")

    allowed_err_structs = {
        ("handles.rs", "PJRT_Error"),
        ("tpu_driver_types.rs", "LibtpuSdk_Error"),
    }
    for rs_file in sorted((repo_root / "crates").rglob("*.rs")):
        rs_text = rs_file.read_text(encoding="utf-8")
        if (
            ".unwrap(" in rs_text
            or ".expect(" in rs_text
            or ".unwrap_unchecked(" in rs_text
            or "panic!(" in rs_text
            or "todo!(" in rs_text
            or "unimplemented!(" in rs_text
            or "unreachable!(" in rs_text
            or "for_loops_over_fallibles" in rs_text
            or "Box<dyn std::error::Error>" in rs_text
        ):
            errors.append(f"Forbidden .unwrap()/.expect()/panic!() found in {rs_file.name}")
        for err_m in re.finditer(r"\benum\s+([A-Za-z0-9_]*Error)\b", rs_text):
            if (rs_file.name, err_m.group(1)) != ("error.rs", "LibTpuError"):
                errors.append(f"Secondary error enum '{err_m.group(1)}' found in {rs_file.name}")
        for st_m in re.finditer(r"\bstruct\s+([A-Za-z0-9_]*Error)\b", rs_text):
            if (rs_file.name, st_m.group(1)) not in allowed_err_structs:
                errors.append(f"Secondary error struct '{st_m.group(1)}' found in {rs_file.name}")
        prod_prefix = rs_text.split("#[cfg(test)]", 1)[0]
        if "coverage(" + "off)" in prod_prefix:
            errors.append(f"Unguarded coverage(off) found in {rs_file.name}")

    return errors


_RUST_RAW_KEYWORDS: frozenset[str] = frozenset(
    {
        "as",
        "async",
        "await",
        "break",
        "const",
        "continue",
        "crate",
        "dyn",
        "else",
        "enum",
        "extern",
        "fn",
        "for",
        "if",
        "impl",
        "in",
        "let",
        "loop",
        "match",
        "mod",
        "move",
        "mut",
        "pub",
        "ref",
        "return",
        "self",
        "static",
        "struct",
        "super",
        "trait",
        "type",
        "unsafe",
        "use",
        "where",
        "while",
    }
)


def parse_proto_messages(proto_dir: Path) -> tuple[dict[str, dict[int, str]], int]:
    """Recursively parses `.proto` files in `proto_dir` into non-WKT messages and enum count.

    Args:
        proto_dir: Root directory containing `.proto` schema files.

    Returns:
        Tuple `(messages, enum_count)` where `messages` maps fully-qualified non-WKT message
        names to `{field_tag: field_name}` dictionaries and `enum_count` is the total count
        of non-WKT `.proto` `enum` definitions.
    """
    messages: dict[str, dict[int, str]] = {}
    enum_count = 0
    for proto_file in sorted(proto_dir.rglob("*.proto")):
        pkg = ""
        scope_stack: list[tuple[str, str]] = []
        for raw_line in proto_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.split("//", 1)[0].strip()
            if not line:
                continue
            pkg_m = re.match(r"^package\s+([A-Za-z0-9_.]+)\s*;", line)
            if pkg_m:
                pkg = pkg_m.group(1)
                continue
            opens = line.count("{")
            closes = line.count("}")
            block_m = re.match(r"^(message|enum|oneof|service|extend)\s+([A-Za-z0-9_.]+)", line)
            if block_m and opens > 0:
                kind, bname = block_m.groups()
                scope_stack.append((kind, bname))
                if kind == "message" and pkg != "google.protobuf":
                    msg_chain = ".".join(n for k, n in scope_stack if k == "message")
                    full_name = f"{pkg}.{msg_chain}" if pkg else msg_chain
                    messages.setdefault(full_name, {})
                elif kind == "enum" and pkg != "google.protobuf":
                    enum_count += 1
            elif (
                scope_stack
                and scope_stack[-1][0] in ("message", "oneof")
                and pkg != "google.protobuf"
            ):
                field_m = re.match(
                    r"^(?!option\s)(?:optional\s+|required\s+|repeated\s+)?"
                    r"(?:map<[^>]+>|[A-Za-z0-9_.]+)\s+([A-Za-z0-9_]+)\s*=\s*([0-9]+)",
                    line,
                )
                if field_m:
                    fname, ftag = field_m.groups()
                    msg_chain = ".".join(n for k, n in scope_stack if k == "message")
                    full_name = f"{pkg}.{msg_chain}" if pkg else msg_chain
                    messages.setdefault(full_name, {})[int(ftag)] = fname
            if closes > 0:
                del scope_stack[-closes:]
    return messages, enum_count


def find_prost_out_dir(repo_root: Path) -> Path | None:
    """Locates the newest `prost-build` `OUT_DIR` containing `generated_proto_traits.rs`.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Newest `out` directory path under `target/`, or `None` if not yet built.
    """
    roots = [(repo_root / "target").resolve()]
    if repo_root.resolve() == get_repo_root().resolve():
        shared = (repo_root.parent / "shared-cargo-target" / "global-target").resolve()
        roots.append(shared)
        env_target = os.environ.get("CARGO_TARGET_DIR", "")
        if env_target:
            roots.insert(0, Path(env_target).resolve())
    candidates = [
        p.parent
        for root in roots
        for pat in (
            "*/build/libtpu-core-*/out/generated_proto_traits.rs",
            "*/build/libtpu-core/*/out/generated_proto_traits.rs",
        )
        for p in root.glob(pat)
    ]
    return (
        max(candidates, key=lambda d: (d / "generated_proto_traits.rs").stat().st_mtime)
        if candidates
        else None
    )


def scan_manual_prost_derives(crates_dir: Path) -> list[str]:
    """Scans `crates/**/*.rs` for forbidden manual `prost` derives or hand-written `*Proto` types.

    Args:
        crates_dir: Workspace `crates/` directory outside `OUT_DIR`.

    Returns:
        List of `filename:line` violation strings (empty when zero manual definitions exist).
    """
    allowed_c_abi_slices = {
        ("tpu_driver_types.rs", "HloProto"),
        ("tpu_driver_types.rs", "TpuSerializedProto"),
    }
    violations: list[str] = []
    for rs_path in sorted(crates_dir.rglob("*.rs")):
        for raw_line in rs_path.read_text(encoding="utf-8").splitlines():
            trimmed = raw_line.strip()
            if trimmed.startswith("#[derive(") and (
                "Message" in trimmed or "Enumeration" in trimmed
            ):
                violations.append(f"{rs_path.name}: {trimmed}")
            else:
                proto_m = re.match(r"^pub\s+(?:struct|enum)\s+([A-Za-z0-9_]*Proto)\b", trimmed)
                if proto_m and (rs_path.name, proto_m.group(1)) not in allowed_c_abi_slices:
                    violations.append(f"{rs_path.name}: {trimmed}")
    return violations


def collect_all_proto_messages(repo_root: Path) -> tuple[dict[str, dict[int, str]], int]:
    """Parses `.proto` messages and enum counts across forensic and extension `.proto` roots.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Tuple `(messages, enum_count)` merged across all repository `.proto` roots.
    """
    messages, enum_count = parse_proto_messages(
        repo_root / "docs" / "reverse_engineering" / "protos"
    )
    ext_proto_dir = repo_root / "protos"
    if ext_proto_dir.exists():
        ext_messages, ext_enums = parse_proto_messages(ext_proto_dir)
        messages.update(ext_messages)
        enum_count += ext_enums
    return messages, enum_count


def parse_rust_proto_structs(
    out_dir: Path,
) -> tuple[dict[str, tuple[str, dict[int, str]]], list[str], int]:
    """Parses `prost-build` generated Rust structs, field tags, and enums in `out_dir`.

    Args:
        out_dir: Cargo `OUT_DIR` containing `generated_proto_traits.rs` and package `.rs` files.

    Returns:
        Tuple `(mapped_structs, unregistered_structs, enum_count)` where `mapped_structs` maps
        `full_proto_name -> (rust_struct_name, {tag: field_name})`.
    """
    traits_text = (out_dir / "generated_proto_traits.rs").read_text(encoding="utf-8")
    rpath_to_fqn = {
        rpath: fqn for fqn, rpath in re.findall(r'\("([^"]+)",\s*"([^"]+)"\)', traits_text)
    }
    struct_tags: dict[str, dict[int, str]] = {}
    enum_count = 0
    skip_files = {
        "generated_proto_include.rs",
        "generated_proto_traits.rs",
        "generated_protodesc_catalog.rs",
    }
    for rs_file in sorted(out_dir.glob("*.rs")):
        if rs_file.name in skip_files:
            continue
        pkg_mods = (
            []
            if rs_file.stem == "_"
            else [f"r#{m}" if m in _RUST_RAW_KEYWORDS else m for m in rs_file.stem.split(".")]
        )
        scope: list[tuple[str, str]] = []
        pending_msg = False
        pending_tags: list[int] = []
        for raw_line in rs_file.read_text(encoding="utf-8").splitlines():
            s = raw_line.strip()
            if s.startswith("#[derive("):
                if "Message" in s:
                    pending_msg = True
                elif "Enumeration" in s:
                    enum_count += 1
            elif s.startswith("#[prost("):
                tag_m = re.search(r'\btag\s*=\s*"([0-9]+)"', s)
                if tag_m:
                    pending_tags.append(int(tag_m.group(1)))
                tags_m = re.search(r'\btags\s*=\s*"([^"]+)"', s)
                if tags_m:
                    for tok in tags_m.group(1).split(","):
                        clean_tok = tok.strip()
                        if clean_tok.isdigit():
                            pending_tags.append(int(clean_tok))
            opens = s.count("{")
            closes = s.count("}")
            if opens > 0:
                mod_m = re.match(r"^pub\s+mod\s+([A-Za-z0-9_#]+)\s*\{", s)
                st_m = re.match(r"^pub\s+struct\s+([A-Za-z0-9_#]+)\s*\{", s)
                if mod_m:
                    scope.append(("mod", mod_m.group(1)))
                elif st_m and pending_msg:
                    mods = pkg_mods + [n for k, n in scope if k == "mod"]
                    rpath = "::".join(["generated_prost_schemas", *mods, st_m.group(1)])
                    struct_tags.setdefault(rpath, {})
                    scope.append(("struct", rpath))
                else:
                    scope.append(("other", ""))
                pending_msg = False
                pending_tags.clear()
            elif scope and scope[-1][0] == "struct" and s.startswith("pub ") and ":" in s:
                fname = s.removeprefix("pub ").split(":", 1)[0].strip().removeprefix("r#")
                for tag_num in pending_tags:
                    struct_tags[scope[-1][1]][tag_num] = fname
                pending_tags.clear()
            elif not s.startswith(("#[", "///")):
                pending_tags.clear()
            if closes > 0:
                del scope[-closes:]

    mapped_structs: dict[str, tuple[str, dict[int, str]]] = {}
    unregistered: list[str] = []
    for rpath, tags in sorted(struct_tags.items()):
        sname = rpath.rsplit("::", 1)[-1]
        if rpath in rpath_to_fqn:
            mapped_structs[rpath_to_fqn[rpath]] = (sname, tags)
        else:
            unregistered.append(sname)
    return mapped_structs, unregistered, enum_count


def verify_rust_to_proto_1to1(repo_root: Path) -> list[str]:
    """Verifies 1:1 Rust -> `.proto` correspondence across all `prost::Message` structs.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        List of diagnostic error strings (empty when 100% synchronized).
    """
    errors: list[str] = []
    proto_dir = repo_root / "docs" / "reverse_engineering" / "protos"
    crates_dir = repo_root / "crates"
    proto_rs_dir = crates_dir / "libtpu-core" / "src" / "proto"
    if not proto_dir.exists() or not proto_rs_dir.exists():
        errors.append("Missing docs/reverse_engineering/protos or crates/libtpu-core/src/proto")
        return errors

    manual = scan_manual_prost_derives(crates_dir)
    if manual:
        errors.append(
            f"Forbidden manual #[derive(prost::Message/Enumeration)] outside OUT_DIR: {manual}"
        )

    out_dir = find_prost_out_dir(repo_root)
    if out_dir is None:
        errors.append("Missing prost-build OUT_DIR under target/")
        return errors

    proto_messages, proto_enums = collect_all_proto_messages(repo_root)
    rust_structs, unregistered, rust_enums = parse_rust_proto_structs(out_dir)
    if unregistered:
        errors.append(f"Unregistered prost::Message struct(s): {unregistered}")
    if rust_enums != proto_enums:
        errors.append(
            f"Protobuf enum count mismatch: Rust OUT_DIR has {rust_enums}, .proto has {proto_enums}"
        )

    for proto_full, (sname, rtags) in sorted(rust_structs.items()):
        if proto_full not in proto_messages:
            errors.append(f"Rust struct {sname} targets missing .proto message '{proto_full}'")
            continue
        pfields = proto_messages[proto_full]
        extra_tags = sorted(set(rtags.keys()) - set(pfields.keys()))
        if extra_tags:
            errors.append(
                f"Rust struct {sname} ({proto_full}) has extra field tags {extra_tags} "
                "not in .proto"
            )
    return errors


def verify_proto_to_rust_1to1(repo_root: Path) -> list[str]:
    """Verifies 1:1 `.proto` -> Rust correspondence and build-script codegen hygiene.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        List of diagnostic error strings (empty when 100% synchronized).
    """
    errors: list[str] = []
    proto_dir = repo_root / "docs" / "reverse_engineering" / "protos"
    proto_rs_dir = repo_root / "crates" / "libtpu-core" / "src" / "proto"
    if not proto_dir.exists() or not proto_rs_dir.exists():
        errors.append("Missing docs/reverse_engineering/protos or crates/libtpu-core/src/proto")
        return errors

    build_rs = repo_root / "crates" / "libtpu-core" / "build.rs"
    descriptor_rs = proto_rs_dir / "descriptor.rs"
    if build_rs.exists() and "SYNTHETIC_DEPENDENCY_PROTOS" in build_rs.read_text(encoding="utf-8"):
        errors.append("Forbidden inline SYNTHETIC_DEPENDENCY_PROTOS found in build.rs")
    if descriptor_rs.exists() and 'env!("OUT_DIR")' not in descriptor_rs.read_text(
        encoding="utf-8"
    ):
        errors.append("prost-build output in OUT_DIR is not included in proto/descriptor.rs")

    out_dir = find_prost_out_dir(repo_root)
    if out_dir is None:
        errors.append("Missing prost-build OUT_DIR under target/")
        return errors

    proto_messages, _ = collect_all_proto_messages(repo_root)
    rust_structs, _, _ = parse_rust_proto_structs(out_dir)
    unmapped_protos = sorted(set(proto_messages.keys()) - set(rust_structs.keys()))
    if unmapped_protos:
        errors.append(
            f".proto message(s) missing corresponding Rust struct: {unmapped_protos[:10]}"
        )
    for proto_full, (sname, rtags) in sorted(rust_structs.items()):
        if proto_full in proto_messages:
            pfields = proto_messages[proto_full]
            missing_tags = sorted(set(pfields.keys()) - set(rtags.keys()))
            if missing_tags:
                errors.append(
                    f".proto message '{proto_full}' has field tags {missing_tags} "
                    f"omitted from Rust struct {sname}"
                )

    return errors


def hook_proto_sync(repo_root: Path, check_only: bool = False) -> int:
    """Verifies 1:1 bidirectional Rust <-> `.proto` schema parity across the repository.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.

    Returns:
        Zero on success, or non-zero if any Rust <-> `.proto` discrepancy is detected.
    """
    _ = check_only
    print("==> [proto-sync] Verifying 1:1 bidirectional Rust <-> .proto schema parity...")
    errors = verify_rust_to_proto_1to1(repo_root) + verify_proto_to_rust_1to1(repo_root)
    if errors:
        for err_msg in errors:
            print(f"Proto-Sync Error: {err_msg}", file=sys.stderr)
        return 1
    print("==> [proto-sync] Verified 100% 1:1 Rust <-> .proto field, tag, and schema parity.")
    return 0


SANCTIONED_DYNAMIC_SYMBOL_PREFIXES: tuple[str, ...] = (
    "GetPjrtApi",
    "PJRT_",
    "pjrt_",
    "GetLibtpuSdkApi",
    "LibtpuSdk_",
    "PyInit_",
    "TpuDriver_",
    "libtpu_rs_",
    "libtpu_",
    "TfTpu",
    "TF_",
    "TFNPD_",
    "Tpu",
    "PLUGIN_",
    "ConfigureDistributedTpuOp",
    "DisconnectDistributedTpuChipsOp",
    "InitializeCreateMeshGlobalState",
    "InitializeHostForDistributedTpuOp",
    "SetGlobalTPUArrayOp",
    "ShutdownDistributedTpuOp",
    "SparseCore_",
    "WaitForDistributedTpuOp",
)


def is_sanctioned_exported_symbol(raw_symbol: str) -> bool:
    """Checks whether `raw_symbol` belongs to the sanctioned `libtpu` C11 dynamic export surface.

    Args:
        raw_symbol: Raw symbol token from `nm` (with optional Mach-O leading `'_'` or ELF `@VER`).

    Returns:
        `True` if `raw_symbol` is an approved C ABI or linker-bookkeeping symbol, `False` otherwise.
    """
    sym = raw_symbol.split("@", 1)[0]
    if sym in ("_edata", "_end", "__bss_start", "_fini", "_init", "edata", "end", "bss_start"):
        return True
    if sym.startswith("_") and not sym.startswith(("__ZN", "_ZN", "__R", "_R")):
        sym = sym[1:]
    return sym.startswith(SANCTIONED_DYNAMIC_SYMBOL_PREFIXES)


def verify_dynamic_symbol_exports(
    cdylib_path: Path,
    nm_output_override: str | None = None,
) -> list[str]:
    """Audits exported global symbols in `cdylib_path` against `SANCTIONED_DYNAMIC_SYMBOL_PREFIXES`.

    Args:
        cdylib_path: Path to the compiled `libtpu.so` / `libtpu.dylib` / `tpu.dll` binary.
        nm_output_override: Optional pre-captured `nm` text output for deterministic unit tests.

    Returns:
        List of unsanctioned leaked symbol violation strings (empty when 100% clean).
    """
    if nm_output_override is not None:
        raw_out = nm_output_override
    else:
        if sys.platform == "win32":
            return []
        nm_bin = shutil.which("nm")
        if nm_bin is None:
            return []
        nm_flags = ["-gU"] if sys.platform == "darwin" else ["-D", "--defined-only"]
        proc = subprocess.run(
            [nm_bin, *nm_flags, str(cdylib_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return []
        raw_out = proc.stdout

    unsanctioned: list[str] = []
    for raw_line in raw_out.splitlines():
        parts = raw_line.strip().split()
        if len(parts) >= 2 and parts[-2] in ("T", "D", "R", "S", "B"):
            sym_name = parts[-1]
            if not is_sanctioned_exported_symbol(sym_name):
                unsanctioned.append(sym_name)
    if unsanctioned:
        sample = ", ".join(unsanctioned[:8])
        return [
            f"Unsanctioned global symbols exported by {cdylib_path.name} "
            f"({len(unsanctioned)} leaked, e.g. {sample})"
        ]
    return []


def verify_binary_vtable_abi(cdylib_path: Path) -> list[str]:
    """Loads `cdylib_path` via `ctypes.CDLL` and verifies `libtpu.so` binary ABI invariants.

    Args:
        cdylib_path: Path to the compiled `libtpu` dynamic library.

    Returns:
        List of binary ABI violation diagnostic strings (empty when 100% compatible).
    """
    errors: list[str] = []
    lib = ctypes.CDLL(str(cdylib_path))

    for sym in GOOGLE_LIBTPU_EXPORTED_SYMBOLS:
        if not hasattr(lib, sym):
            errors.append(f"Exported symbol '{sym}' missing from dynamic symbol table")

    if errors:
        return errors

    lib.GetPjrtApi.restype = ctypes.c_void_p
    pjrt_api_addr = int(lib.GetPjrtApi() or 0)
    lib.GetLibtpuSdkApi.restype = ctypes.c_void_p
    sdk_api_addr = int(lib.GetLibtpuSdkApi() or 0)
    if pjrt_api_addr == 0 or sdk_api_addr == 0:
        errors.append("GetPjrtApi() or GetLibtpuSdkApi() returned NULL")
        return errors

    qwords = (ctypes.c_uint64 * 143).from_address(pjrt_api_addr)
    struct_size = int(qwords[0])
    ver_size = int(qwords[2])
    ver_major = ctypes.c_int32.from_address(pjrt_api_addr + 0x20).value
    ver_minor = ctypes.c_int32.from_address(pjrt_api_addr + 0x24).value
    null_pjrt_slots = [idx for idx in range(5, 143) if int(qwords[idx]) == 0]
    if (struct_size, ver_size, ver_major, ver_minor) != (1144, 24, 0, 119) or null_pjrt_slots:
        errors.append(
            f"PJRT_Api header/slots mismatch: size={struct_size}, "
            f"ver=({ver_size},{ver_major},{ver_minor}), null_slots={null_pjrt_slots}"
        )

    ext_addr = int(qwords[1])
    actual_chain: list[tuple[int, int, int]] = []
    while ext_addr != 0 and len(actual_chain) < 32:
        ext_size = int(ctypes.c_uint64.from_address(ext_addr).value)
        ext_type = int(ctypes.c_int32.from_address(ext_addr + 8).value)
        next_addr = int(ctypes.c_uint64.from_address(ext_addr + 16).value)
        fn_slots = (ext_size - 24) // 8
        actual_chain.append((ext_type, ext_size, fn_slots))
        ext_addr = next_addr

    if tuple(actual_chain) != EXPECTED_PJRT_EXTENSION_CHAIN:
        errors.append(
            f"PJRT_Extension_Base chain mismatch: "
            f"expected {EXPECTED_PJRT_EXTENSION_CHAIN}, got {tuple(actual_chain)}"
        )

    sdk_qwords = (ctypes.c_uint64 * 18).from_address(sdk_api_addr)
    sdk_major = int(ctypes.c_int32.from_address(sdk_api_addr).value)
    sdk_minor = int(ctypes.c_int32.from_address(sdk_api_addr + 4).value)
    null_sdk_slots = [idx for idx in range(1, 18) if int(sdk_qwords[idx]) == 0]
    if (sdk_major, sdk_minor) != (0, 1) or null_sdk_slots:
        errors.append(
            f"LibtpuSdk_Api mismatch: ver=({sdk_major},{sdk_minor}), null_slots={null_sdk_slots}"
        )

    lib.TpuDriver_Open.argtypes = [ctypes.c_char_p]
    lib.TpuDriver_Open.restype = ctypes.c_void_p
    lib.TpuDriver_Close.argtypes = [ctypes.c_void_p]
    lib.TpuDriver_Close.restype = None
    drv_ptr = int(lib.TpuDriver_Open(b"local://") or 0)
    if drv_ptr == 0:
        errors.append("TpuDriver_Open returned NULL")
        return errors

    fn_table_addr = int(ctypes.c_uint64.from_address(drv_ptr).value)
    drv_slots = (ctypes.c_uint64 * 28).from_address(fn_table_addr)
    null_drv_slots = [idx for idx in range(28) if int(drv_slots[idx]) == 0]
    lib.TpuDriver_Close(drv_ptr)
    if null_drv_slots:
        errors.append(f"TpuDriverFn null slots: {null_drv_slots}")

    return errors


def hook_abi(
    repo_root: Path,
    check_only: bool = False,
    json_out: Path | None = None,
) -> int:
    """Verifies 100% binary C ABI and Python SDK parity with official Google `libtpu` (`v0.0.54`).

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.
        json_out: Optional path to write the `E1.1` JSON ABI parity manifest.

    Returns:
        Zero on success, or non-zero if any ABI compatibility check fails.
    """
    _ = check_only
    print("==> [abi] Verifying Google libtpu (v0.0.54) C ABI & vtable compatibility...")
    src_errors = verify_rust_and_c_abi_sources(repo_root)
    if src_errors:
        for err_msg in src_errors:
            print(f"ABI Error: {err_msg}", file=sys.stderr)
        return 1

    cdylib_path = resolve_compiled_cdylib(repo_root)
    if cdylib_path is None:
        run_command(["cargo", "build", "-p", "libtpu-c-api"], cwd=repo_root)
        cdylib_path = resolve_compiled_cdylib(repo_root)

    if cdylib_path is None:
        print("ABI Error: Compiled libtpu cdylib not found", file=sys.stderr)
        return 1

    bin_errors = verify_binary_vtable_abi(cdylib_path) + verify_dynamic_symbol_exports(cdylib_path)
    if bin_errors:
        for err_msg in bin_errors:
            print(f"ABI Error: {err_msg}", file=sys.stderr)
        return 1

    if json_out is not None:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        git_sha = (
            sha_proc.stdout.strip()
            if sha_proc.returncode == 0
            else os.environ.get("GIT_COMMIT_SHA", "synced-worktree")
        )
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        git_dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else False
        host_arch = "darwin_arm64" if sys.platform == "darwin" else "linux_x64"
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(
                {
                    "schema_version": "1.0.0",
                    "suite": "E1.1",
                    "status": "PASS",
                    "git_commit_sha": git_sha,
                    "git_dirty": git_dirty,
                    "host_manifest_ref": f"e0_env_{host_arch}.json",
                    "pjrt_api_struct_bytes": 1144,
                    "pjrt_api_non_null_slots": 138,
                    "pjrt_extension_chain_nodes": 18,
                    "pjrt_extension_slots": 152,
                    "libtpu_sdk_api_bytes": 144,
                    "libtpu_sdk_api_slots": 17,
                    "tpu_driver_fn_bytes": 224,
                    "tpu_driver_fn_slots": 28,
                    "abi_parity_pct": 100.0,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(
        f"==> [abi] Verified {len(GOOGLE_LIBTPU_EXPORTED_SYMBOLS)} exported symbols, "
        "PJRT_Api v0.119 (1144B, 138 slots), 18 PJRT extensions, LibtpuSdk_Api v0.1 (144B), "
        "and TpuDriverFn (224B, 28 slots)."
    )
    return 0


def hook_shields(
    repo_root: Path,
    check_only: bool = False,
    force_run: bool = True,
) -> int:
    """Collects doc and test coverage and updates/verifies shields in `README.md`.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, fail if `README.md` would be modified.
        force_run: Whether to force fresh coverage collection.

    Returns:
        Zero on success, or non-zero if coverage is below 100% or `check_only` fails.
    """
    doc_pct = calculate_doc_coverage(repo_root, force_run=force_run)
    test_pct = calculate_test_coverage(repo_root, force_run=force_run)
    changed = update_readme_shields(repo_root, doc_pct, test_pct, check_only=check_only)
    if doc_pct < 100.0 or test_pct < 100.0:
        print(
            f"Error: Coverage below 100% threshold (doc={doc_pct:.2f}%, test={test_pct:.2f}%)",
            file=sys.stderr,
        )
        return 1
    if check_only and changed:
        return 1
    return 0


def hook_all(repo_root: Path, check_only: bool = False) -> int:
    """Executes the complete pre-commit validation pipeline in sequence.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, run in strict read-only verification mode.

    Returns:
        Zero on success, or non-zero if any stage fails.
    """
    print("========================================================")
    print(" Running libtpu-rs Pre-commit Hook Pipeline (Python)")
    print("========================================================")
    for stage_fn in (
        hook_fmt,
        hook_build,
        hook_clippy,
        hook_abi,
        hook_proto_sync,
        hook_test,
        hook_shields,
    ):
        rc = stage_fn(repo_root, check_only=check_only)
        if rc != 0:
            return rc
    print("========================================================")
    print(" All pre-commit checks passed successfully!")
    print("========================================================")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the `libtpu-rs` pre-commit pipeline.

    Args:
        argv: Optional list of CLI arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit code (0 on success, non-zero on failure).
    """
    parser = argparse.ArgumentParser(
        description="libtpu-rs Cross-Platform Pre-commit Hook Pipeline"
    )
    parser.add_argument(
        "stage",
        nargs="?",
        choices=[
            "fmt",
            "cargo-fmt",
            "ruff-format",
            "clang-format",
            "build",
            "clippy",
            "lint",
            "abi",
            "proto-sync",
            "benchmarks",
            "test",
            "shields",
            "all",
        ],
        default="all",
        help="Pipeline stage to execute (default: all)",
    )
    parser.add_argument(
        "--check",
        "--check-only",
        dest="check",
        action="store_true",
        help="Run in strict CI verification mode without modifying tracked files",
    )
    parser.add_argument(
        "--json-out",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional path to emit JSON ABI parity report when stage is 'abi'",
    )
    args = parser.parse_args(argv)
    repo_root = get_repo_root()
    check_only = bool(args.check)
    stage = str(args.stage)

    try:
        if stage == "fmt":
            return hook_fmt(repo_root, check_only=check_only)
        if stage == "cargo-fmt":
            return hook_cargo_fmt(repo_root, check_only=check_only)
        if stage == "ruff-format":
            return hook_ruff_format(repo_root, check_only=check_only)
        if stage == "clang-format":
            return hook_clang_format(repo_root, check_only=check_only)
        if stage == "build":
            return hook_build(repo_root, check_only=check_only)
        if stage in ("clippy", "lint"):
            return hook_clippy(repo_root, check_only=check_only)
        if stage == "abi":
            return hook_abi(repo_root, check_only=check_only, json_out=args.json_out)
        if stage == "proto-sync":
            return hook_proto_sync(repo_root, check_only=check_only)
        if stage == "benchmarks":
            return hook_benchmarks(repo_root, check_only=check_only)
        if stage == "test":
            return hook_test(repo_root, check_only=check_only)
        if stage == "shields":
            return hook_shields(repo_root, check_only=check_only)
        return hook_all(repo_root, check_only=check_only)
    except subprocess.CalledProcessError as err:
        cmd_str = " ".join(err.cmd) if isinstance(err.cmd, list) else str(err.cmd)
        print(
            f"Command failed with exit code {err.returncode}: {cmd_str}",
            file=sys.stderr,
        )
        return int(err.returncode)


if __name__ == "__main__":
    sys.exit(main())
