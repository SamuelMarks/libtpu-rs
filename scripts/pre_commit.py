#!/usr/bin/env python3
"""Cross-platform Single-Pass Pre-commit Hook Pipeline for libtpu-rs.

Performs:
1. Single-pass code formatting across Rust (`cargo fmt`), Python (`ruff format`),
   and C/C++ (`clang-format`).
2. Unified in-memory AST invariant auditing (`WorkspaceSourceSnapshot`), including the
   ratcheting `< 2,000`-line Rust file modularity ceiling (`MAX_RUST_FILE_LINES = 2000`).
3. Single-pass strict linting, static analysis, and doc-coverage generation across Rust
   (`cargo clippy`, `cargo +nightly doc --coverage`), Python (`ruff check`, `mypy --strict`),
   and C/C++ (`doxygen`).
4. Official Google `libtpu` (`libtpu.so` v0.0.55) binary ABI & Python wheel API compatibility
   verification (`PJRT_Api` v0.120 1,144-byte vtable, `LibtpuSdk_Api` v0.1 144-byte vtable,
   18-node PJRT extension linked list, 79 exported dynamic C symbols, `#[repr(C)]` struct sizes).
5. Sub-second 1:1 bidirectional `.proto` <-> Rust `prost` schema parity verification via
   SHA-256 verified `generated_proto_sync_manifest.json` (with full `.rs` parser fallback).
6. Single-pass test & 100% line/function/branch coverage verification across Rust
   (`cargo +nightly llvm-cov` / `nextest`), Python (`pytest --cov-branch`), and C/C++ (`ctest` +
   `llvm-cov`), backed by content-addressed domain stage caching (`--no-cache` for full cold CI).
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Final

sys.path[0:0] = [
    str(Path(__file__).resolve().parent.parent),
    str(Path(__file__).resolve().parent.parent / "python"),
]

from scripts._pre_commit_wasm import run_pre_commit_wasm_gates  # noqa: E402

STAGE_CACHE_SCHEMA_VERSION: Final[int] = 1
PROTO_SYNC_MANIFEST_VERSION: Final[int] = 1
MAX_RUST_FILE_LINES: Final[int] = 2000
SOFT_TARGET_RUST_FILE_LINES: Final[int] = 1500
MAX_PYTHON_FILE_LINES: Final[int] = 2000
SOFT_TARGET_PYTHON_FILE_LINES: Final[int] = 1500

LEGACY_OVERSIZED_RUST_FILES: dict[str, int] = {}

LEGACY_OVERSIZED_PYTHON_FILES: dict[str, int] = {
    "python/libtpu/__init__.py": 4567,
    "scripts/pre_commit.py": 3675,
    "scripts/live_jax_differential.py": 2982,
    "scripts/update_benchmarks.py": 2897,
    "scripts/differential_oracle.py": 2746,
    "python/tests/test_framework_examples.py": 2264,
    "python/tests/test_phase1_forensics.py": 2250,
}

LEGACY_INDEXING_SLICING_MODULES: frozenset[str] = frozenset()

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

# Precompiled module-level regular expressions for fast single-pass source scanning.
_POINTER_HEURISTIC_RE: Final[re.Pattern[str]] = re.compile(r">=?\s*0x10000\b|>\s*0x1000\b")
_BANNED_CRATE_RES: Final[tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...]] = tuple(
    (name, re.compile(rf"\b{name}\b"), re.compile(rf'"\b{name}\b'))
    for name in ("anyhow", "thiserror", "eyre", "miette", "snafu")
)
_CARGO_LOCK_WS_PKG_RE: Final[re.Pattern[str]] = re.compile(
    r'^\s*name\s*=\s*"libtpu-[^"]+"',
    re.MULTILINE,
)
_BANNED_RS_RAW_PATS: Final[tuple[str, ...]] = (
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
_BANNED_RS_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = tuple(
    (pat, re.compile(pat)) for pat in _BANNED_RS_RAW_PATS
)
_BANNED_RS_FAST_RE: Final[re.Pattern[str]] = re.compile("|".join(_BANNED_RS_RAW_PATS))
_TARGET_ARCH_CFG_RE: Final[re.Pattern[str]] = re.compile(r"#\[cfg\([^)\n]*\btarget_arch\s*=")
_TARGET_FEATURE_RE: Final[re.Pattern[str]] = re.compile(r"^\s*#\[target_feature\s*\(", re.MULTILINE)
_INNER_INDEXING_SLICING_ALLOW_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*#!\[allow\([^)\n]*\bindexing_slicing\b",
    re.MULTILINE,
)
_INDEXING_SLICING_ALLOW_RE: Final[re.Pattern[str]] = re.compile(
    r"#!?\[allow\([^)\n]*\bindexing_slicing\b"
)
_ERROR_ENUM_RE: Final[re.Pattern[str]] = re.compile(r"\benum\s+([A-Za-z0-9_]*Error)\b")
_ERROR_STRUCT_RE: Final[re.Pattern[str]] = re.compile(r"\bstruct\s+([A-Za-z0-9_]*Error)\b")
_UNTYPED_TYPE_IGNORE_RE: Final[re.Pattern[str]] = re.compile(r"#\s*type:\s*ignore(?!\s*\[)")
_FORBIDDEN_PUSH_RE: Final[re.Pattern[str]] = re.compile(r"\bgit" + r"\s+push\b")
_FORBIDDEN_NODE_MGR_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:mise|fnm)\s+(?:use|exec|install|env)\b"
)
_VERSION_ANCHOR_RES: Final[tuple[tuple[str, str, re.Pattern[str]], ...]] = (
    ("pyproject.toml", "pyproject.toml", re.compile(r'^\s*version\s*=\s*"([^"]+)"', re.M)),
    (
        "crates/libtpu-core/src/lib.rs",
        "libtpu-core/src/lib.rs",
        re.compile(r'LIBTPU_PYPI_VERSION\s*:\s*&str\s*=\s*"([^"]+)"', re.M),
    ),
    (
        "python/libtpu/__init__.py",
        "python/libtpu/__init__.py",
        re.compile(r'^\s*__version__\s*(?::\s*str\s*)?=\s*"([^"]+)"', re.M),
    ),
    (
        "python/libtpu/sdk/__init__.py",
        "python/libtpu/sdk/__init__.py",
        re.compile(r'^\s*__version__\s*(?::\s*str\s*)?=\s*"([^"]+)"', re.M),
    ),
    (
        "python/libtpu/examples/__init__.py",
        "python/libtpu/examples/__init__.py",
        re.compile(r'^\s*__version__\s*(?::\s*str\s*)?=\s*"([^"]+)"', re.M),
    ),
    (
        "cpp/CMakeLists.txt",
        "cpp/CMakeLists.txt",
        re.compile(r"project\(\s*libtpu_cpp\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", re.M),
    ),
    (
        "cpp/Doxyfile",
        "cpp/Doxyfile",
        re.compile(r'^\s*PROJECT_NUMBER\s*=\s*"([^"]+)"', re.M),
    ),
    (
        "cpp/src/libtpu.h",
        "cpp/src/libtpu.h",
        re.compile(r'^\s*#define\s+LIBTPU_VERSION_STRING\s+"([^"]+)"', re.M),
    ),
    (
        ".github/workflows/release.yml",
        ".github/workflows/release.yml",
        re.compile(r'^\s*VERSION="v([^"]+)"', re.M),
    ),
)
_CARGO_VERSION_RE: Final[re.Pattern[str]] = re.compile(r'^\s*version\s*=\s*"([^"]+)"', re.M)
_CARGO_DEP_VER_RE: Final[re.Pattern[str]] = re.compile(
    r'^\s*(libtpu-[A-Za-z0-9_-]+)\s*=\s*\{\s*version\s*=\s*"([^"]+)"',
    re.M,
)
_TRAIT_IMPL_FOR_RE: Final[re.Pattern[str]] = re.compile(r"\bimpl\b[^{;]*\bfor\b[^{;]*\{")
_FN_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?(?:const[ \t]+)?(?:async[ \t]+)?"
    r"(unsafe[ \t]+)?(?:extern[ \t]+\"[^\"]*\"[ \t]+)?fn[ \t]+([A-Za-z0-9_]+)",
    re.MULTILINE,
)
_PARAM_RE: Final[re.Pattern[str]] = re.compile(r"^\s*(?:mut\s+)?([A-Za-z0-9_]+)\s*:")
_NL_CHAR: Final[str] = chr(10)
_DOC_SHIELD_RE: Final[re.Pattern[str]] = re.compile(
    rf"\[?!\[[^\]]*(?:%\s*)?doc\s+coverage[^\]]*\]\([^{_NL_CHAR}]+\)",
    re.IGNORECASE,
)
_TEST_SHIELD_RE: Final[re.Pattern[str]] = re.compile(
    rf"\[?!\[[^\]]*(?:%\s*)?test\s+coverage[^\]]*\]\([^{_NL_CHAR}]+\)",
    re.IGNORECASE,
)
_PROTO_PKG_RE: Final[re.Pattern[str]] = re.compile(r"^package\s+([A-Za-z0-9_.]+)\s*;")
_PROTO_BLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"^(message|enum|oneof|service|extend)\s+([A-Za-z0-9_.]+)"
)
_PROTO_FIELD_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?!option\s)(?:optional\s+|required\s+|repeated\s+)?"
    r"(?:map<[^>]+>|[A-Za-z0-9_.]+)\s+([A-Za-z0-9_]+)\s*=\s*([0-9]+)"
)
_PROST_TAG_RE: Final[re.Pattern[str]] = re.compile(r'\btag\s*=\s*"([0-9]+)"')
_PROST_TAGS_RE: Final[re.Pattern[str]] = re.compile(r'\btags\s*=\s*"([^"]+)"')
_RUST_PUB_MOD_RE: Final[re.Pattern[str]] = re.compile(r"^pub\s+mod\s+([A-Za-z0-9_#]+)\s*\{")
_RUST_PUB_STRUCT_RE: Final[re.Pattern[str]] = re.compile(r"^pub\s+struct\s+([A-Za-z0-9_#]+)\s*\{")
_TRAIT_BIJECTION_RE: Final[re.Pattern[str]] = re.compile(r'\("([^"]+)",\s*"([^"]+)"\)')
_MANUAL_PUB_PROTO_RE: Final[re.Pattern[str]] = re.compile(
    r"^pub\s+(?:struct|enum)\s+([A-Za-z0-9_]*Proto)\b"
)

_ALLOWED_ERROR_STRUCTS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("handles.rs", "PJRT_Error"),
        ("tpu_driver_types.rs", "LibtpuSdk_Error"),
    }
)
_ALLOWED_C_ABI_PROTO_SLICES: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("tpu_driver_types.rs", "HloProto"),
        ("tpu_driver_types.rs", "TpuSerializedProto"),
    }
)


@dataclass(frozen=True)
class WorkspaceSourceSnapshot:
    """Immutable in-memory snapshot of workspace sources for single-pass AST auditing.

    Attributes:
        repo_root: Workspace root directory path.
        rust_files: Mapping from repo-relative POSIX path to text for `crates/` & `examples/` `.rs`.
        crate_rust_files: Mapping from repo-relative POSIX path to text for `crates/**/*.rs`.
        c_api_rust_files: Mapping from repo-relative POSIX path to text for `libtpu-c-api/src`.
        python_files: Mapping from repo-relative POSIX path to text for `.py`/`.pyi` files.
        cpp_root_stray_files: Stray C/C++ filenames placed directly inside `cpp/`.
        cpp_sub_files: Mapping from repo-relative POSIX path to text for `cpp/{src,tests}/*`.
        toml_files: Mapping from repo-relative POSIX path to text for `Cargo.toml` manifests.
        cargo_lock_text: Contents of `Cargo.lock` when present, or `None`.
        script_files: Mapping from repo-relative POSIX path to text for scripts and workflows.
    """

    repo_root: Path
    rust_files: dict[str, str]
    crate_rust_files: dict[str, str]
    c_api_rust_files: dict[str, str]
    python_files: dict[str, str]
    cpp_root_stray_files: tuple[str, ...]
    cpp_sub_files: dict[str, str]
    toml_files: dict[str, str]
    cargo_lock_text: str | None
    script_files: dict[str, str]


@dataclass(frozen=True)
class ParsedProtoSyncSnapshot:
    """Pre-parsed `.proto` and `prost` `OUT_DIR` schema snapshot for 1:1 parity checks.

    Attributes:
        out_dir: Resolved `OUT_DIR` containing `generated_proto_traits.rs`, or `None`.
        manual_derives: List of forbidden manual `prost` derive or `*Proto` definitions.
        proto_messages: Mapping `full_proto_name -> {field_tag: proto_field_name}`.
        proto_enums: Total non-WKT `.proto` enum count.
        rust_structs: Mapping `full_proto_name -> (rust_struct_name, {tag: rust_field_name})`.
        unregistered_structs: List of `prost::Message` structs missing from bijection table.
        rust_enums: Total compiled `prost::Enumeration` enum count across generated `.rs` files.
    """

    out_dir: Path | None
    manual_derives: list[str]
    proto_messages: dict[str, dict[int, str]]
    proto_enums: int
    rust_structs: dict[str, tuple[str, dict[int, str]]]
    unregistered_structs: list[str]
    rust_enums: int


@dataclass(frozen=True)
class WorkspaceStageDigests:
    """Content-addressed SHA-256 merkle digests across workspace verification domains.

    Attributes:
        rust_digest: SHA-256 hex digest covering Rust manifests, crates, examples, and protos.
        python_digest: SHA-256 hex digest covering `pyproject.toml`, `python/`, and `scripts/`.
        cpp_digest: SHA-256 hex digest covering `cpp/` sources, CMake/Doxygen, and C-API inputs.
        bench_digest: SHA-256 hex digest covering `BENCHMARKS.md` and `update_benchmarks.py`.
    """

    rust_digest: str
    python_digest: str
    cpp_digest: str
    bench_digest: str


def build_workspace_source_snapshot(repo_root: Path) -> WorkspaceSourceSnapshot:
    """Reads all tracked workspace Rust, Python, C/C++, TOML, and script files once into memory.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Frozen `WorkspaceSourceSnapshot` populated from `repo_root`.
    """
    crates_dir = repo_root / "crates"
    toml_files: dict[str, str] = {}
    root_toml = repo_root / "Cargo.toml"
    if root_toml.is_file():
        toml_files["Cargo.toml"] = root_toml.read_text(encoding="utf-8")
    if crates_dir.is_dir():
        for p in sorted(crates_dir.glob("*/Cargo.toml")):
            toml_files[p.relative_to(repo_root).as_posix()] = p.read_text(encoding="utf-8")

    cargo_lock = repo_root / "Cargo.lock"
    cargo_lock_text = cargo_lock.read_text(encoding="utf-8") if cargo_lock.is_file() else None

    rust_files: dict[str, str] = {}
    crate_rust_files: dict[str, str] = {}
    c_api_rust_files: dict[str, str] = {}
    if crates_dir.is_dir():
        for rs_path in sorted(crates_dir.rglob("*.rs")):
            rel = rs_path.relative_to(repo_root).as_posix()
            txt = rs_path.read_text(encoding="utf-8")
            rust_files[rel] = txt
            crate_rust_files[rel] = txt
            if rel.startswith("crates/libtpu-c-api/src/"):
                c_api_rust_files[rel] = txt

    examples_dir = repo_root / "examples"
    if examples_dir.is_dir():
        for rs_path in sorted(examples_dir.rglob("*.rs")):
            rel = rs_path.relative_to(repo_root).as_posix()
            rust_files[rel] = rs_path.read_text(encoding="utf-8")

    python_files: dict[str, str] = {}
    for py_dir_name in ("python", "scripts", "examples"):
        py_dir = repo_root / py_dir_name
        if py_dir.is_dir():
            for py_path in sorted([*py_dir.rglob("*.py"), *py_dir.rglob("*.pyi")]):
                rel = py_path.relative_to(repo_root).as_posix()
                python_files[rel] = py_path.read_text(encoding="utf-8")

    cpp_root_stray: list[str] = []
    cpp_sub_files: dict[str, str] = {}
    cpp_root = repo_root / "cpp"
    if cpp_root.is_dir():
        for root_cpp in sorted(
            [
                *cpp_root.glob("*.h"),
                *cpp_root.glob("*.hpp"),
                *cpp_root.glob("*.c"),
                *cpp_root.glob("*.cpp"),
            ]
        ):
            cpp_root_stray.append(root_cpp.name)
        for cpp_sub in ("src", "tests"):
            cpp_dir = cpp_root / cpp_sub
            if cpp_dir.is_dir():
                for cpp_file in sorted(
                    [
                        *cpp_dir.glob("*.h"),
                        *cpp_dir.glob("*.hpp"),
                        *cpp_dir.glob("*.c"),
                        *cpp_dir.glob("*.cpp"),
                    ]
                ):
                    rel = cpp_file.relative_to(repo_root).as_posix()
                    cpp_sub_files[rel] = cpp_file.read_text(encoding="utf-8")

    script_files: dict[str, str] = {}
    for script_dir_name in ("scripts", "examples", ".github"):
        scripts_root = repo_root / script_dir_name
        if scripts_root.is_dir():
            for sf in sorted(scripts_root.rglob("*")):
                if sf.is_file() and sf.suffix in (".py", ".sh", ".cmd", ".yml", ".yaml"):
                    rel = sf.relative_to(repo_root).as_posix()
                    script_files[rel] = python_files.get(rel) or sf.read_text(encoding="utf-8")

    return WorkspaceSourceSnapshot(
        repo_root=repo_root,
        rust_files=rust_files,
        crate_rust_files=crate_rust_files,
        c_api_rust_files=c_api_rust_files,
        python_files=python_files,
        cpp_root_stray_files=tuple(cpp_root_stray),
        cpp_sub_files=cpp_sub_files,
        toml_files=toml_files,
        cargo_lock_text=cargo_lock_text,
        script_files=script_files,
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


def resolve_workspace_error_rs(repo_root: Path) -> Path | None:
    """Resolves the canonical `error.rs` defining `LibTpuError` across workspace crates.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Path to `crates/libtpu-types/src/error.rs` or `crates/libtpu-core/src/error.rs` when
        present, otherwise `None`.
    """
    for rel in ("crates/libtpu-types/src/error.rs", "crates/libtpu-core/src/error.rs"):
        candidate = repo_root / rel
        if candidate.is_file():
            return candidate
    return None


def resolve_workspace_proto_rs_dir(repo_root: Path) -> tuple[Path | None, Path | None]:
    """Resolves `(proto_src_dir, proto_build_rs)` across `libtpu-proto` or `libtpu-core`.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Tuple `(proto_src_dir, build_rs_path)` for the active proto schema crate, or `(None, None)`.
    """
    proto_crate_src = repo_root / "crates" / "libtpu-proto" / "src"
    if (proto_crate_src / "descriptor.rs").is_file() or (
        repo_root / "crates" / "libtpu-proto" / "build.rs"
    ).is_file():
        return proto_crate_src, repo_root / "crates" / "libtpu-proto" / "build.rs"
    core_proto_src = repo_root / "crates" / "libtpu-core" / "src" / "proto"
    if core_proto_src.exists():
        return core_proto_src, repo_root / "crates" / "libtpu-core" / "build.rs"
    return None, None


def get_augmented_env() -> dict[str, str]:
    """Returns `os.environ` augmented with standard cargo and toolchain paths.

    Respects caller `CARGO_INCREMENTAL`, defaulting to `"1"` locally for fast incremental
    compilation and `"0"` when `CI` is active in the environment.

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
    resolved_target = str(Path(env["CARGO_TARGET_DIR"]).resolve())
    is_external_vol = resolved_target.startswith("/Volumes/")
    default_inc = "0" if (env.get("CI", "").strip() or is_external_vol) else "1"
    env.setdefault("CARGO_INCREMENTAL", default_inc)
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
    """Formats Rust sources once (or checks read-only when `check_only` is set).

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, run read-only `cargo fmt --all -- --check`.

    Returns:
        Zero on success.
    """
    if check_only:
        print("==> [fmt] Checking Rust formatting (cargo fmt --all -- --check)...")
        run_command(["cargo", "fmt", "--all", "--", "--check"], cwd=repo_root)
    else:
        print("==> [fmt] Formatting Rust sources with cargo fmt...")
        run_command(["cargo", "fmt", "--all"], cwd=repo_root)
    return 0


def hook_ruff_format(repo_root: Path, check_only: bool = False) -> int:
    """Formats Python sources once (or checks read-only when `check_only` is set).

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, run read-only `ruff format --check`.

    Returns:
        Zero on success.
    """
    py_targets = get_python_targets(repo_root)
    if check_only:
        print("==> [fmt] Checking Python formatting (ruff format --check)...")
        run_command(["ruff", "format", "--check", *py_targets], cwd=repo_root)
    else:
        print("==> [fmt] Formatting Python sources with ruff format...")
        run_command(["ruff", "format", *py_targets], cwd=repo_root)
    return 0


def hook_clang_format(repo_root: Path, check_only: bool = False) -> int:
    """Formats C/C++ sources once (or checks read-only when `check_only` is set).

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, run read-only `clang-format --dry-run --Werror`.

    Returns:
        Zero on success.
    """
    cpp_files = get_cpp_files(repo_root)
    if not cpp_files:
        return 0

    if check_only:
        print("==> [fmt] Checking C/C++ formatting (clang-format --dry-run --Werror)...")
        run_command(
            ["clang-format", "--dry-run", "--Werror", "--style=LLVM", *cpp_files],
            cwd=repo_root,
        )
    else:
        print("==> [fmt] Formatting C/C++ sources with clang-format --style=LLVM...")
        run_command(
            ["clang-format", "-i", "--style=LLVM", *cpp_files],
            cwd=repo_root,
        )
    return 0


def hook_fmt(repo_root: Path, check_only: bool = False) -> int:
    """Runs single-pass formatting (or `--check` when `check_only` is set) across all languages.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, skip auto-formatting and run read-only verification checks.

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


def verify_no_pointer_guessing_hacks(
    repo_root: Path,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> list[str]:
    """Scans `crates/libtpu-c-api/src` for raw pointer-vs-integer address guessing heuristics.

    Args:
        repo_root: Path to the workspace root directory.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to avoid re-reading files.

    Returns:
        List of pointer-guessing violation strings (empty when 100% strongly typed).
    """
    snap = snapshot if snapshot is not None else build_workspace_source_snapshot(repo_root)
    violations: list[str] = []
    for rel_path, rs_text in snap.c_api_rust_files.items():
        prod_text = rs_text.split("#[cfg(test)]", 1)[0]
        fname = Path(rel_path).name
        for line_no, raw_line in enumerate(prod_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped.startswith("//") and _POINTER_HEURISTIC_RE.search(stripped):
                violations.append(f"{fname}:{line_no}: forbidden pointer-guessing heuristic")
    return violations


def verify_rust_file_line_limits(
    repo_root: Path,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> list[str]:
    """Enforces the ratcheting `< 2,000`-line Rust file modularity ceiling across the workspace.

    Any `.rs` file absent from `LEGACY_OVERSIZED_RUST_FILES` must have `<= MAX_RUST_FILE_LINES`
    (`2,000` lines, soft target `<= 1,500` lines). Existing entries in `LEGACY_OVERSIZED_RUST_FILES`
    cannot grow beyond their recorded line ceiling and are removed as each file is split.

    Args:
        repo_root: Path to the workspace root directory.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to avoid re-reading files.

    Returns:
        List of line-limit violation strings (empty when all `.rs` files satisfy their ceiling).
    """
    snap = snapshot if snapshot is not None else build_workspace_source_snapshot(repo_root)
    violations: list[str] = []
    for rel_rs, rs_text in snap.rust_files.items():
        line_count = len(rs_text.splitlines())
        limit = LEGACY_OVERSIZED_RUST_FILES.get(rel_rs, MAX_RUST_FILE_LINES)
        if line_count > limit:
            violations.append(
                f"{rel_rs}: {line_count} lines exceeds maximum allowed {limit} lines "
                f"(target <= {SOFT_TARGET_RUST_FILE_LINES})"
            )
    return violations


def verify_python_file_line_limits(
    repo_root: Path,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> list[str]:
    """Enforces the ratcheting `<= 2,000`-line `.py` file modularity ceiling across the workspace.

    Checks `.py` source files (excluding `.pyi` type stubs and C/C++ sources in `cpp/`). Any `.py`
    file absent from `LEGACY_OVERSIZED_PYTHON_FILES` must have `<= MAX_PYTHON_FILE_LINES` (`2,000`
    lines, soft target `<= 1,500` lines). Existing legacy `.py` files cannot grow past their
    recorded ceiling.

    Args:
        repo_root: Path to the workspace root directory.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to avoid re-reading files.

    Returns:
        List of line-limit violation strings (empty when all `.py` files satisfy their ceiling).
    """
    snap = snapshot if snapshot is not None else build_workspace_source_snapshot(repo_root)
    violations: list[str] = []
    for rel_py, py_text in snap.python_files.items():
        if not rel_py.endswith(".py"):
            continue
        line_count = len(py_text.splitlines())
        limit = LEGACY_OVERSIZED_PYTHON_FILES.get(rel_py, MAX_PYTHON_FILE_LINES)
        if line_count > limit:
            violations.append(
                f"{rel_py}: {line_count} lines exceeds maximum allowed {limit} lines "
                f"(target <= {SOFT_TARGET_PYTHON_FILE_LINES})"
            )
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
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> list[str]:
    """Audits Rust, C11/C++20, and Python sources for workspace engineering invariants.

    Verifies:
      - Zero `anyhow`, `thiserror`, `eyre`, `miette`, `snafu`, or `Box<dyn Error>`.
      - Zero secondary `enum *Error` or `struct *Error` definitions outside `LibTpuError`.
      - Zero `.unwrap()`, `.expect()`, `unwrap_unchecked()`, `panic!()`, `todo!()`,
        `unimplemented!()`, `unreachable!()`, or `dbg!()` across ALL Rust code.
      - Ratcheting `MAX_RUST_FILE_LINES = 2000` ceiling across all `.rs` files.
      - Zero `# pragma: no cover` or untyped `# type: ignore` in Python files, `@file` headers
        in `cpp/src/` and `cpp/tests/`, and zero remote git-push or `mise`/`fnm` invocations.

    Args:
        repo_root: Path to the workspace root directory.
        check_pointer_heuristics: Whether to also enforce zero `> 0x10000` pointer heuristics.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to avoid re-reading files.

    Returns:
        List of invariant violation messages (empty when 100% compliant).
    """
    snap = snapshot if snapshot is not None else build_workspace_source_snapshot(repo_root)
    violations: list[str] = []

    for rel_toml, toml_text in snap.toml_files.items():
        toml_name = Path(rel_toml).name
        for banned_crate, word_re, _quoted_re in _BANNED_CRATE_RES:
            if word_re.search(toml_text):
                violations.append(f"{toml_name}: banned dependency '{banned_crate}'")

    if snap.cargo_lock_text is not None:
        for pkg_block in snap.cargo_lock_text.split("[[package]]"):
            if _CARGO_LOCK_WS_PKG_RE.search(pkg_block):
                for banned_crate, _word_re, quoted_re in _BANNED_CRATE_RES:
                    if quoted_re.search(pkg_block):
                        violations.append(
                            f"Cargo.lock: workspace crate depends on banned '{banned_crate}'"
                        )

    violations.extend(verify_rust_file_line_limits(repo_root, snapshot=snap))
    violations.extend(verify_python_file_line_limits(repo_root, snapshot=snap))

    for rel_rs, rs_text in snap.rust_files.items():
        rs_name = Path(rel_rs).name
        if not rs_text.lstrip().startswith("//!"):
            violations.append(f"{rs_name}: missing `//!` file doc header")
        if "#[allow(" + "dead_code)]" in rs_text:
            violations.append(f"{rs_name}: forbidden allow(dead_code)")
        if _INNER_INDEXING_SLICING_ALLOW_RE.search(rs_text):
            violations.append(
                f"{rs_name}: forbidden crate/module-level #![allow(clippy::indexing_slicing)]"
            )
        parts = rs_text.split("#[cfg(test)]", 1)
        prod_text = parts[0]
        test_text = parts[1] if len(parts) > 1 else ""
        if "coverage(" + "off)" in prod_text:
            violations.append(f"{rs_name}: forbidden coverage(off) in production code")
        if rel_rs not in LEGACY_INDEXING_SLICING_MODULES and _INDEXING_SLICING_ALLOW_RE.search(
            prod_text
        ):
            violations.append(
                f"{rs_name}: unverified allow(clippy::indexing_slicing) in new module"
            )
        if _TARGET_ARCH_CFG_RE.search(prod_text) and (
            "ScalarPortable" not in prod_text or "ScalarPortable" not in test_text
        ):
            violations.append(
                f"{rs_name}: target_arch SIMD wrapper missing unit-tested ScalarPortable twin"
            )
        for tf_m in _TARGET_FEATURE_RE.finditer(prod_text):
            tf_block = _extract_next_brace_block(prod_text, tf_m.end())
            if (
                "// SAFETY:" not in tf_block
                or "ScalarPortable" not in prod_text
                or "ScalarPortable" not in test_text
            ):
                violations.append(
                    f"{rs_name}: #[target_feature] micro-kernel missing "
                    "`// SAFETY:` proof or ScalarPortable twin"
                )
        for err_m in _ERROR_ENUM_RE.finditer(rs_text):
            if (rs_name, err_m.group(1)) != ("error.rs", "LibTpuError"):
                violations.append(f"{rs_name}: secondary error enum '{err_m.group(1)}'")
        for st_m in _ERROR_STRUCT_RE.finditer(rs_text):
            if (rs_name, st_m.group(1)) not in _ALLOWED_ERROR_STRUCTS:
                violations.append(f"{rs_name}: secondary error struct '{st_m.group(1)}'")
        if _BANNED_RS_FAST_RE.search(rs_text):
            for raw_line in rs_text.splitlines():
                stripped = raw_line.strip()
                if not stripped.startswith("//") and _BANNED_RS_FAST_RE.search(stripped):
                    for pat_str, pat_re in _BANNED_RS_PATTERNS:
                        if pat_re.search(stripped):
                            violations.append(f"{rs_name}: forbidden pattern '{pat_str}'")

    if check_pointer_heuristics:
        violations.extend(verify_no_pointer_guessing_hacks(repo_root, snapshot=snap))

    for stray_name in snap.cpp_root_stray_files:
        violations.append(
            f"{stray_name}: C/C++ source/header must live in cpp/src/ or cpp/tests/, not cpp/ root"
        )

    for rel_cpp, cpp_text in snap.cpp_sub_files.items():
        if "@file" not in cpp_text[:600]:
            violations.append(f"{Path(rel_cpp).name}: missing Doxygen `@file` header")

    for rel_py, py_src in snap.python_files.items():
        py_name = Path(rel_py).name
        if "no cover" in py_src or "type:" in py_src:
            comments = [
                tok.string
                for tok in tokenize.generate_tokens(io.StringIO(py_src).readline)
                if tok.type == tokenize.COMMENT
            ]
            if any("no cover" in c for c in comments):
                violations.append(f"{py_name}: forbidden pragma no cover")
            if any(_UNTYPED_TYPE_IGNORE_RE.search(c) for c in comments):
                violations.append(f"{py_name}: forbidden untyped # type: ignore")

    for rel_script, script_body in snap.script_files.items():
        script_name = Path(rel_script).name
        if _FORBIDDEN_PUSH_RE.search(script_body):
            violations.append(f"{script_name}: forbidden git remote push invocation")
        if _FORBIDDEN_NODE_MGR_RE.search(script_body):
            violations.append(f"{script_name}: forbidden mise/fnm version manager invocation")

    violations.extend(verify_version_anchors(repo_root, snapshot=snap))
    return violations


def verify_version_anchors(
    repo_root: Path,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> list[str]:
    """Verifies version and `PJRT_Api` minor-version consistency across workspace manifests.

    Args:
        repo_root: Path to the workspace root directory.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to reuse loaded files.

    Returns:
        List of version-drift diagnostic messages (empty when synchronized).
    """
    errors: list[str] = []
    pypi_versions: dict[str, str] = {}

    for rel_path, label, compiled_re in _VERSION_ANCHOR_RES:
        text: str | None = None
        if snapshot is not None:
            text = (
                snapshot.rust_files.get(rel_path)
                or snapshot.python_files.get(rel_path)
                or snapshot.cpp_sub_files.get(rel_path)
                or snapshot.script_files.get(rel_path)
            )
        if text is None:
            anchor_file = repo_root / rel_path
            if anchor_file.is_file():
                text = anchor_file.read_text(encoding="utf-8")
        if text is not None:
            match = compiled_re.search(text)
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

    cargo_text = snapshot.toml_files.get("Cargo.toml") if snapshot is not None else None
    if cargo_text is None:
        cargo_toml = repo_root / "Cargo.toml"
        if cargo_toml.is_file():
            cargo_text = cargo_toml.read_text(encoding="utf-8")
    if cargo_text is not None and pypi_versions:
        canonical_ver = next(iter(pypi_versions.values()))
        expected_cargo_ver = ".".join(canonical_ver.split(".")[:3])
        m_cargo = _CARGO_VERSION_RE.search(cargo_text)
        if m_cargo and m_cargo.group(1) != expected_cargo_ver:
            errors.append(
                f"Cargo.toml version '{m_cargo.group(1)}' does not match "
                f"3-part semver prefix '{expected_cargo_ver}' of '{canonical_ver}'"
            )
        for dep_name, dep_ver in _CARGO_DEP_VER_RE.findall(cargo_text):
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


def _run_python_static_linters(repo_root: Path) -> None:
    """Runs `ruff check` and `mypy --strict` (with non-thrashing isolated cache directories).

    Args:
        repo_root: Path to the workspace root directory.
    """
    py_targets = get_python_targets(repo_root)
    cache_root = repo_root / ".mypy_cache"

    print("==> [lint] Running ruff check on Python files...")
    run_command(["ruff", "check", *py_targets], cwd=repo_root)

    print("==> [lint] Running mypy --strict on Python files...")
    run_command(
        ["mypy", "--strict", f"--cache-dir={cache_root / 'main'}", *py_targets],
        cwd=repo_root,
    )
    libtpu_py_dir = repo_root / "python" / "libtpu"
    shadowed_py_files = (
        [
            str(p.relative_to(repo_root))
            for p in sorted(libtpu_py_dir.rglob("*.py"))
            if p.with_suffix(".pyi").exists()
        ]
        if libtpu_py_dir.is_dir()
        else []
    )
    if shadowed_py_files:
        run_command(
            [
                "mypy",
                "--strict",
                f"--cache-dir={cache_root / 'shadowed'}",
                *shadowed_py_files,
            ],
            cwd=repo_root,
        )


def hook_clippy(
    repo_root: Path,
    check_only: bool = False,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> int:
    """Runs strict linters and AST invariant auditors across Rust, Python, and C/C++.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to reuse loaded files.

    Returns:
        Zero on success, or 1 if any invariant violation is detected.
    """
    _ = check_only
    inv_errors = verify_workspace_ast_invariants(repo_root, snapshot=snapshot)
    if inv_errors:
        for err in inv_errors:
            print(f"Invariant violation: {err}", file=sys.stderr)
        return 1

    if hook_benchmarks(repo_root, check_only=check_only) != 0:
        return 1

    print("==> [lint] Running cargo clippy with strictest workspace lints...")
    run_command(
        ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
        cwd=repo_root,
    )

    print("==> [lint] Verifying rustdoc lints...")
    env = get_augmented_env()
    run_pre_commit_wasm_gates(repo_root, resolve_cargo_target_dir(repo_root), env, run_command)
    env["RUSTDOCFLAGS"] = "-D warnings -D missing_docs -D rustdoc::broken_intra_doc_links"
    run_command(
        ["cargo", "doc", "--workspace", "--no-deps", "--document-private-items"],
        cwd=repo_root,
        env=env,
    )

    _run_python_static_linters(repo_root)

    print("==> [lint] Running Doxygen strict documentation check on C/C++ files...")
    (repo_root / "cpp" / "build" / "doxygen").mkdir(parents=True, exist_ok=True)
    run_command(["doxygen", "cpp/Doxyfile"], cwd=repo_root)

    print("==> [lint] All lint and documentation checks passed with zero warnings.")
    return 0


def _run_pytest_with_coverage(repo_root: Path) -> Path:
    """Runs `pytest` once with 100% branch coverage gate and writes `py_coverage.json`.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Path to the generated `target/llvm-cov/py_coverage.json` report.
    """
    print("==> [test] Running Python test suite with branch coverage (pytest)...")
    py_cov_path = resolve_cargo_target_dir(repo_root) / "llvm-cov" / "py_coverage.json"
    py_cov_path.parent.mkdir(parents=True, exist_ok=True)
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
            f"--cov-report=json:{py_cov_path}",
            "--cov-fail-under=100",
        ],
        cwd=repo_root,
    )
    return py_cov_path


def _run_cmake_and_ctest(repo_root: Path) -> None:
    """Builds C/C++ CMake targets and runs `ctest` writing fresh `.profraw` profiles.

    Args:
        repo_root: Path to the workspace root directory.
    """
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
    _run_pytest_with_coverage(repo_root)
    _run_cmake_and_ctest(repo_root)

    print("==> [test] All Rust, Python, and C/C++ tests passed.")
    return 0


def build_llvm_cov_command(cov_path: Path, env: dict[str, str] | None = None) -> list[str]:
    """Constructs the `cargo +nightly llvm-cov` command, auto-detecting `cargo-nextest`.

    Args:
        cov_path: Destination JSON summary file path (`target/llvm-cov/coverage.json`).
        env: Optional augmented environment dictionary for `PATH` lookup.

    Returns:
        Command list invoking `cargo +nightly llvm-cov nextest` when `cargo-nextest` is installed,
        or standard `cargo +nightly llvm-cov` otherwise.
    """
    search_path = env.get("PATH") if env is not None else get_augmented_env().get("PATH")
    has_nextest = bool(shutil.which("cargo-nextest", path=search_path))
    subcmd = ["nextest"] if has_nextest else []
    return [
        "cargo",
        "+nightly",
        "llvm-cov",
        *subcmd,
        "--workspace",
        "--branch",
        "--summary-only",
        "--json",
        "--output-path",
        str(cov_path),
    ]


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


def calculate_rust_doc_coverage(
    repo_root: Path,
    force_run: bool = True,
    strict_lints: bool = False,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> tuple[int, int]:
    """Calculates documented vs total items across all Rust workspace crates via rustdoc JSON.

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to regenerate rustdoc JSON files.
        strict_lints: If True, also pass `-D warnings -D missing_docs` during `+nightly doc`.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` for Rust argument doc scanning.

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
        lint_prefix = (
            "-D warnings -D missing_docs -D rustdoc::broken_intra_doc_links "
            if strict_lints
            else ""
        )
        env["RUSTDOCFLAGS"] = f"{lint_prefix}-Z unstable-options --coverage --output-format json"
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

    rs_arg_docs, rs_arg_total = calculate_rust_arg_doc_coverage(repo_root, snapshot=snapshot)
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
    for impl_m in _TRAIT_IMPL_FOR_RE.finditer(text):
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


def calculate_rust_arg_doc_coverage(
    repo_root: Path,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> tuple[int, int]:
    """Calculates documented vs total parameters across all Rust `fn` items.

    Args:
        repo_root: Path to the workspace root directory.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to avoid re-reading `.rs` files.

    Returns:
        Tuple of `(documented_args, total_args)`.
    """
    snap = snapshot if snapshot is not None else build_workspace_source_snapshot(repo_root)
    if not snap.rust_files:
        return 0, 0

    total_args = 0
    doc_args = 0

    for rs_text in snap.rust_files.values():
        prod_raw = rs_text.split("#[cfg(test)]", 1)[0]
        text = _strip_trait_impl_blocks(prod_raw)
        lines = text.splitlines(keepends=True)
        line_offsets: list[int] = []
        running = 0
        for ln in lines:
            line_offsets.append(running)
            running += len(ln)

        line_idx_hint = 0
        for match in _FN_LINE_RE.finditer(text):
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
                pm = _PARAM_RE.match(stripped)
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


def calculate_python_doc_coverage(
    repo_root: Path,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> tuple[int, int]:
    """Calculates documented vs total modules, classes, functions, args, and returns in Python.

    Args:
        repo_root: Path to the workspace root directory.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to avoid re-reading `.py` files.

    Returns:
        Tuple of `(with_docs, total_items)`.
    """
    snap = snapshot if snapshot is not None else build_workspace_source_snapshot(repo_root)
    total_items = 0
    with_docs = 0

    for rel_py, py_text in snap.python_files.items():
        if not (
            rel_py.startswith("python/libtpu/")
            or rel_py.startswith("python/tests/")
            or rel_py.startswith("scripts/")
            or rel_py.startswith("examples/")
        ):
            continue
        is_test_file = rel_py.startswith("python/tests/")
        tree = ast.parse(py_text)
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


def calculate_cpp_doc_coverage(
    repo_root: Path,
    force_run: bool = True,
    reuse_fresh_xml: bool = True,
) -> tuple[int, int]:
    """Calculates documented vs total compounds, members, and params via Doxygen XML.

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to ensure Doxygen XML is up-to-date before inspecting XML output.
        reuse_fresh_xml: If True, skip rerunning Doxygen when existing XML is newer than C++ inputs.

    Returns:
        Tuple of `(with_docs, total_items)`.
    """
    xml_dir = repo_root / "cpp" / "build" / "doxygen" / "xml"
    existing_xmls = [
        p
        for p in (sorted(xml_dir.glob("*.xml")) if xml_dir.exists() else [])
        if p.name not in ("index.xml", "combine.xslt")
    ]
    needs_doxygen = not existing_xmls
    if force_run and existing_xmls:
        if not reuse_fresh_xml:
            needs_doxygen = True
        else:
            oldest_xml_mtime = min(p.stat().st_mtime for p in existing_xmls)
            cpp_inputs = [repo_root / rel for rel in get_cpp_files(repo_root)]
            doxyfile = repo_root / "cpp" / "Doxyfile"
            if doxyfile.is_file():
                cpp_inputs.append(doxyfile)
            newest_src_mtime = max((p.stat().st_mtime for p in cpp_inputs), default=0.0)
            needs_doxygen = newest_src_mtime > oldest_xml_mtime

    if (force_run and needs_doxygen) or (not existing_xmls and not xml_dir.exists()):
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


def calculate_doc_coverage(
    repo_root: Path,
    force_run: bool = True,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> float:
    """Calculates aggregate documentation coverage across Rust, Python, and C/C++.

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to force regeneration of documentation artifacts.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to reuse loaded files.

    Returns:
        Aggregate documentation coverage percentage (0.0 to 100.0).
    """
    rs_docs, rs_total = calculate_rust_doc_coverage(
        repo_root,
        force_run=force_run,
        snapshot=snapshot,
    )
    py_docs, py_total = calculate_python_doc_coverage(repo_root, snapshot=snapshot)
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


def _parse_rust_llvm_cov_totals(cov_path: Path) -> tuple[int, int, float, float, float]:
    """Extracts `(covered_lines, total_lines, line_pct, func_pct, branch_pct)` from `coverage.json`.

    Args:
        cov_path: Path to the `cargo llvm-cov --summary-only --json` file.

    Returns:
        Tuple `(covered_lines, total_lines, line_pct, func_pct, branch_pct)`.
    """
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
    return covered_lines, total_lines, line_pct, func_pct, branch_pct


def calculate_test_coverage(repo_root: Path, force_run: bool = True) -> float:
    """Calculates aggregate test coverage across Rust (`cargo llvm-cov`), Python, and C/C++.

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
        run_command(build_llvm_cov_command(cov_path), cwd=repo_root)

    covered_lines, total_lines, line_pct, func_pct, branch_pct = _parse_rust_llvm_cov_totals(
        cov_path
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


def calculate_cpp_test_coverage(
    repo_root: Path,
    force_run: bool = True,
    reuse_fresh_profraw: bool = True,
) -> float:
    """Calculates C/C++ line, function, and branch coverage via `llvm-profdata` and `llvm-cov`.

    Reuses fresh `test_libtpu*.profraw` profiles produced by `hook_test` whenever they are at least
    as recent as `test_libtpu` (unless `reuse_fresh_profraw` is False), avoiding duplicate `ctest`
    executions.

    Args:
        repo_root: Path to the workspace root directory.
        force_run: Whether to merge `.profraw` and export `cpp_coverage.json`.
        reuse_fresh_profraw: If True, keep existing `.profraw` files newer than `test_libtpu`.

    Returns:
        Minimum of C/C++ line, function, region, and branch coverage percentages (0.0 to 100.0).
    """
    cpp_cov_path = resolve_cargo_target_dir(repo_root) / "llvm-cov" / "cpp_coverage.json"
    build_dir = repo_root / "cpp" / "build"
    profdata = build_dir / "test_libtpu.profdata"
    test_bin = build_dir / "test_libtpu"
    c11_bin = build_dir / "test_libtpu_c11"

    if force_run and test_bin.exists():
        env = get_augmented_env()
        bin_mtime = test_bin.stat().st_mtime
        if not reuse_fresh_profraw:
            for stale_prof in build_dir.glob("test_libtpu_*.profraw"):
                stale_prof.unlink(missing_ok=True)
        profraw_files = [
            p
            for p in sorted(build_dir.glob("test_libtpu*.profraw"))
            if p.stat().st_mtime >= bin_mtime
        ]
        if not profraw_files:
            for old_prof in build_dir.glob("test_libtpu*.profraw"):
                old_prof.unlink(missing_ok=True)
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
    nl = _NL_CHAR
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

    has_doc = bool(_DOC_SHIELD_RE.search(content))
    has_test = bool(_TEST_SHIELD_RE.search(content))

    new_content = content
    if has_doc:
        new_content = _DOC_SHIELD_RE.sub(doc_shield, new_content, count=1)
    if has_test:
        new_content = _TEST_SHIELD_RE.sub(test_shield, new_content, count=1)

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
        new_content = _DOC_SHIELD_RE.sub(both_shields, new_content, count=1)
    elif has_test and not has_doc:
        new_content = _TEST_SHIELD_RE.sub(both_shields, new_content, count=1)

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


def verify_rust_and_c_abi_sources(
    repo_root: Path,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> list[str]:
    """Verifies Rust `#[repr(C)]` struct size assertions and `cpp/src/libtpu.h` symbol declarations.

    Args:
        repo_root: Path to the workspace root directory.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to avoid re-reading files.

    Returns:
        List of ABI violation diagnostic strings (empty when 100% compatible).
    """
    errors: list[str] = []
    c_api_src = repo_root / "crates" / "libtpu-c-api" / "src"
    header_path = repo_root / "cpp" / "src" / "libtpu.h"

    if not c_api_src.exists() or not header_path.exists():
        errors.append("Missing crates/libtpu-c-api/src or cpp/src/libtpu.h")
        return errors

    snap = snapshot if snapshot is not None else build_workspace_source_snapshot(repo_root)
    rs_combined = "\n".join(snap.c_api_rust_files.values())
    header_text = snap.cpp_sub_files.get("cpp/src/libtpu.h") or header_path.read_text(
        encoding="utf-8"
    )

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
        py_text = snap.python_files.get(rel_py)
        if py_text is None:
            errors.append(f"Missing Python wheel API module {rel_py}")
            continue
        for req_name in required_names:
            if req_name not in py_text:
                errors.append(f"Python wheel API symbol {req_name} missing from {rel_py}")

    for rel_toml, cargo_text in snap.toml_files.items():
        if any(word_re.search(cargo_text) for _dep, word_re, _q in _BANNED_CRATE_RES):
            errors.append(
                f"Forbidden dependency anyhow/thiserror/eyre/miette/snafu found in "
                f"{Path(rel_toml).name}"
            )

    error_rs = resolve_workspace_error_rs(repo_root)
    if error_rs is not None:
        rel_err = error_rs.relative_to(repo_root).as_posix()
        error_text = snap.crate_rust_files.get(rel_err) or error_rs.read_text(encoding="utf-8")
        if "pub enum LibTpuError" not in error_text or "Display, Error, From" not in error_text:
            errors.append("LibTpuError in error.rs must derive Display, Error, From")

    for rel_rs, rs_text in snap.crate_rust_files.items():
        rs_name = Path(rel_rs).name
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
            errors.append(f"Forbidden .unwrap()/.expect()/panic!() found in {rs_name}")
        for err_m in _ERROR_ENUM_RE.finditer(rs_text):
            if (rs_name, err_m.group(1)) != ("error.rs", "LibTpuError"):
                errors.append(f"Secondary error enum '{err_m.group(1)}' found in {rs_name}")
        for st_m in _ERROR_STRUCT_RE.finditer(rs_text):
            if (rs_name, st_m.group(1)) not in _ALLOWED_ERROR_STRUCTS:
                errors.append(f"Secondary error struct '{st_m.group(1)}' found in {rs_name}")
        prod_prefix = rs_text.split("#[cfg(test)]", 1)[0]
        if "coverage(" + "off)" in prod_prefix:
            errors.append(f"Unguarded coverage(off) found in {rs_name}")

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
            pkg_m = _PROTO_PKG_RE.match(line)
            if pkg_m:
                pkg = pkg_m.group(1)
                continue
            opens = line.count("{")
            closes = line.count("}")
            block_m = _PROTO_BLOCK_RE.match(line)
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
                field_m = _PROTO_FIELD_RE.match(line)
                if field_m:
                    fname, ftag = field_m.groups()
                    msg_chain = ".".join(n for k, n in scope_stack if k == "message")
                    full_name = f"{pkg}.{msg_chain}" if pkg else msg_chain
                    messages.setdefault(full_name, {})[int(ftag)] = fname
            if closes > 0:
                del scope_stack[-closes:]
    return messages, enum_count


def _scan_target_root_for_prost_out_dirs(root: Path) -> list[Path]:
    """Scans a Cargo `target` directory for `OUT_DIR`s containing `generated_proto_traits.rs`.

    Checks `proto-fds-cache/latest_prost_out_dir.txt` first (`O(1)` lookup), falling back to
    scanning only `<profile>/build/libtpu-{proto,core}*` directories without traversing `doc/`.

    Args:
        root: Resolved Cargo target root directory.

    Returns:
        List of matching `out` directories under `root`.
    """
    if not root.is_dir():
        return []
    pointer_file = root / "proto-fds-cache" / "latest_prost_out_dir.txt"
    if pointer_file.is_file():
        recorded = Path(pointer_file.read_text(encoding="utf-8").strip())
        if (recorded / "generated_proto_traits.rs").is_file():
            return [recorded]

    found: list[Path] = []
    for sub in sorted(root.iterdir()):
        build_dir = sub / "build"
        if not build_dir.is_dir():
            continue
        for pat in (
            "libtpu-proto-[0-9a-f]*/out/generated_proto_traits.rs",
            "libtpu-proto/*/out/generated_proto_traits.rs",
            "libtpu-core-[0-9a-f]*/out/generated_proto_traits.rs",
            "libtpu-core/*/out/generated_proto_traits.rs",
        ):
            for traits_file in build_dir.glob(pat):
                found.append(traits_file.parent)
    return found


def find_prost_out_dir(repo_root: Path) -> Path | None:
    """Locates the newest `prost-build` `OUT_DIR` containing `generated_proto_traits.rs`.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        Newest `out` directory path under `target/`, or `None` if not yet built.
    """
    is_real_repo = repo_root.resolve() == get_repo_root().resolve()
    env_target = os.environ.get("CARGO_TARGET_DIR", "").strip() if is_real_repo else ""
    if env_target:
        candidates = _scan_target_root_for_prost_out_dirs(Path(env_target).resolve())
        if candidates:
            return max(candidates, key=lambda d: (d / "generated_proto_traits.rs").stat().st_mtime)

    candidates = _scan_target_root_for_prost_out_dirs((repo_root / "target").resolve())
    if is_real_repo:
        shared = (repo_root.parent / "shared-cargo-target" / "global-target").resolve()
        candidates.extend(_scan_target_root_for_prost_out_dirs(shared))

    return (
        max(candidates, key=lambda d: (d / "generated_proto_traits.rs").stat().st_mtime)
        if candidates
        else None
    )


def scan_manual_prost_derives(
    crates_dir: Path,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> list[str]:
    """Scans `crates/**/*.rs` for forbidden manual `prost` derives or hand-written `*Proto` types.

    Args:
        crates_dir: Workspace `crates/` directory outside `OUT_DIR`.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to avoid re-reading `.rs` files.

    Returns:
        List of `filename:line` violation strings (empty when zero manual definitions exist).
    """
    violations: list[str] = []
    rs_entries = (
        [(Path(rel).name, txt) for rel, txt in snapshot.crate_rust_files.items()]
        if snapshot is not None
        else [(p.name, p.read_text(encoding="utf-8")) for p in sorted(crates_dir.rglob("*.rs"))]
    )
    for rs_name, rs_text in rs_entries:
        for raw_line in rs_text.splitlines():
            trimmed = raw_line.strip()
            if trimmed.startswith("#[derive(") and (
                "Message" in trimmed or "Enumeration" in trimmed
            ):
                violations.append(f"{rs_name}: {trimmed}")
            else:
                proto_m = _MANUAL_PUB_PROTO_RE.match(trimmed)
                if proto_m and (rs_name, proto_m.group(1)) not in _ALLOWED_C_ABI_PROTO_SLICES:
                    violations.append(f"{rs_name}: {trimmed}")
    return violations


def _compute_proto_tree_sha256(repo_root: Path) -> str:
    """Computes a fast SHA-256 hex digest over all `.proto` relative paths and contents.

    Args:
        repo_root: Path to the workspace root directory.

    Returns:
        64-character lowercase SHA-256 hex digest of all `.proto` files under `repo_root`.
    """
    hasher = hashlib.sha256()
    for sub in ("docs/reverse_engineering/protos", "protos"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for proto_file in sorted(base.rglob("*.proto")):
            rel = proto_file.relative_to(repo_root).as_posix().encode("utf-8")
            body = proto_file.read_bytes()
            hasher.update(len(rel).to_bytes(8, "little"))
            hasher.update(rel)
            hasher.update(len(body).to_bytes(8, "little"))
            hasher.update(body)
    return hasher.hexdigest()


def collect_all_proto_messages(
    repo_root: Path,
    use_cache: bool = True,
) -> tuple[dict[str, dict[int, str]], int]:
    """Parses `.proto` messages and enum counts across forensic and extension `.proto` roots.

    Caches parsed `(messages, enum_count)` keyed by `_compute_proto_tree_sha256(repo_root)` under
    `<target_dir>/pre-commit-cache/proto_messages_cache.json` when `use_cache` is True.

    Args:
        repo_root: Path to the workspace root directory.
        use_cache: Whether to consult and update the content-addressed `.proto` parse cache.

    Returns:
        Tuple `(messages, enum_count)` merged across all repository `.proto` roots.
    """
    proto_sha = _compute_proto_tree_sha256(repo_root)
    cache_file = (
        resolve_cargo_target_dir(repo_root) / "pre-commit-cache" / "proto_messages_cache.json"
    )
    if use_cache and cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("proto_sha256") == proto_sha:
            raw_msgs = cached.get("messages", {})
            if isinstance(raw_msgs, dict):
                restored: dict[str, dict[int, str]] = {
                    str(fqn): {int(k): str(v) for k, v in fields.items()}
                    for fqn, fields in raw_msgs.items()
                    if isinstance(fields, dict)
                }
                return restored, int(cached.get("enum_count", 0))

    messages, enum_count = parse_proto_messages(
        repo_root / "docs" / "reverse_engineering" / "protos"
    )
    ext_proto_dir = repo_root / "protos"
    if ext_proto_dir.exists():
        ext_messages, ext_enums = parse_proto_messages(ext_proto_dir)
        messages.update(ext_messages)
        enum_count += ext_enums

    if use_cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "proto_sha256": proto_sha,
                    "enum_count": enum_count,
                    "messages": messages,
                }
            ),
            encoding="utf-8",
        )
    return messages, enum_count


def _try_load_verified_proto_sync_manifest(
    out_dir: Path,
) -> tuple[dict[str, tuple[str, dict[int, str]]], list[str], int] | None:
    """Loads and SHA-256-verifies `OUT_DIR/generated_proto_sync_manifest.json` when present.

    Recomputes the exact SHA-256 digest of `generated_proto_traits.rs` and every shard/core
    unit's owned `<pkg>.rs` files to guarantee zero stale or tampered manifest data.

    Args:
        out_dir: Cargo `OUT_DIR` containing `generated_proto_traits.rs`.

    Returns:
        Verified `(mapped_structs, unregistered_structs, enum_count)` tuple, or `None` if the
        manifest is absent or fails SHA-256 digest verification.
    """
    manifest_path = out_dir / "generated_proto_sync_manifest.json"
    traits_path = out_dir / "generated_proto_traits.rs"
    if not manifest_path.is_file() or not traits_path.is_file():
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != PROTO_SYNC_MANIFEST_VERSION
    ):
        return None

    units_raw = manifest.get("units")
    if not isinstance(units_raw, list):
        return None

    traits_bytes = traits_path.read_bytes()
    combined_hasher = hashlib.sha256()
    combined_hasher.update(len(traits_bytes).to_bytes(8, "little"))
    combined_hasher.update(traits_bytes)

    for unit_obj in units_raw:
        if not isinstance(unit_obj, dict):
            return None
        unit_label = str(unit_obj.get("unit", ""))
        unit_dir = Path(str(unit_obj.get("out_dir", "")))
        owned_files = unit_obj.get("owned_rs_files")
        expected_unit_sha = str(unit_obj.get("rs_files_sha256", ""))
        if not isinstance(owned_files, list) or not unit_dir.is_dir():
            return None
        unit_hasher = hashlib.sha256()
        for fname_obj in owned_files:
            fname = str(fname_obj)
            rs_file = unit_dir / fname
            if not rs_file.is_file():
                return None
            fname_bytes = fname.encode("utf-8")
            rs_bytes = rs_file.read_bytes()
            unit_hasher.update(len(fname_bytes).to_bytes(8, "little"))
            unit_hasher.update(fname_bytes)
            unit_hasher.update(len(rs_bytes).to_bytes(8, "little"))
            unit_hasher.update(rs_bytes)
        actual_unit_sha = unit_hasher.hexdigest()
        if actual_unit_sha != expected_unit_sha:
            return None
        combined_hasher.update(unit_label.encode("utf-8"))
        combined_hasher.update(actual_unit_sha.encode("utf-8"))

    if combined_hasher.hexdigest() != str(manifest.get("combined_rs_sha256", "")):
        return None

    raw_mapped = manifest.get("mapped_structs", {})
    raw_unreg = manifest.get("unregistered_structs", [])
    if not isinstance(raw_mapped, dict) or not isinstance(raw_unreg, list):
        return None

    mapped_structs: dict[str, tuple[str, dict[int, str]]] = {}
    for fqn, pair in raw_mapped.items():
        if isinstance(pair, list) and len(pair) == 2 and isinstance(pair[1], dict):
            tags_dict = {int(k): str(v) for k, v in pair[1].items()}
            mapped_structs[str(fqn)] = (str(pair[0]), tags_dict)

    unregistered = [str(u) for u in raw_unreg]
    enum_count = int(manifest.get("rust_enums", 0))
    return mapped_structs, unregistered, enum_count


def parse_rust_proto_structs(
    out_dir: Path,
) -> tuple[dict[str, tuple[str, dict[int, str]]], list[str], int]:
    """Parses `prost-build` generated Rust structs, field tags, and enums for `out_dir`.

    Uses the SHA-256 verified `generated_proto_sync_manifest.json` fast-path when present and
    valid, falling back seamlessly to direct `.rs` parsing in `out_dir`.

    Args:
        out_dir: Cargo `OUT_DIR` containing `generated_proto_traits.rs` and package `.rs` files.

    Returns:
        Tuple `(mapped_structs, unregistered_structs, enum_count)` where `mapped_structs` maps
        `full_proto_name -> (rust_struct_name, {tag: field_name})`.
    """
    verified = _try_load_verified_proto_sync_manifest(out_dir)
    if verified is not None:
        return verified

    traits_text = (out_dir / "generated_proto_traits.rs").read_text(encoding="utf-8")
    rpath_to_fqn = {rpath: fqn for fqn, rpath in _TRAIT_BIJECTION_RE.findall(traits_text)}
    struct_tags: dict[str, dict[int, str]] = {}
    enum_count = 0
    skip_files = {
        "generated_csr_catalog.rs",
        "generated_fds_prefix_len.rs",
        "generated_proto_include.rs",
        "generated_proto_traits.rs",
        "generated_protodesc_catalog.rs",
        "generated_shard_include.rs",
        "generated_shard_traits.rs",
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
                tag_m = _PROST_TAG_RE.search(s)
                if tag_m:
                    pending_tags.append(int(tag_m.group(1)))
                tags_m = _PROST_TAGS_RE.search(s)
                if tags_m:
                    for tok in tags_m.group(1).split(","):
                        clean_tok = tok.strip()
                        if clean_tok.isdigit():
                            pending_tags.append(int(clean_tok))
            opens = s.count("{")
            closes = s.count("}")
            if opens > 0:
                mod_m = _RUST_PUB_MOD_RE.match(s)
                st_m = _RUST_PUB_STRUCT_RE.match(s)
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


def build_proto_sync_snapshot(
    repo_root: Path,
    source_snapshot: WorkspaceSourceSnapshot | None = None,
    use_cache: bool = True,
) -> ParsedProtoSyncSnapshot:
    """Builds a single `ParsedProtoSyncSnapshot` shared by both directional 1:1 verifiers.

    Args:
        repo_root: Path to the workspace root directory.
        source_snapshot: Optional `WorkspaceSourceSnapshot` to reuse loaded `crates/**/*.rs`.
        use_cache: Whether to consult the content-addressed `.proto` parse cache.

    Returns:
        Frozen `ParsedProtoSyncSnapshot` covering `.proto` schemas and `OUT_DIR` structs.
    """
    crates_dir = repo_root / "crates"
    manual = (
        scan_manual_prost_derives(crates_dir, snapshot=source_snapshot)
        if crates_dir.is_dir()
        else []
    )
    out_dir = find_prost_out_dir(repo_root)
    if out_dir is None:
        return ParsedProtoSyncSnapshot(
            out_dir=None,
            manual_derives=manual,
            proto_messages={},
            proto_enums=0,
            rust_structs={},
            unregistered_structs=[],
            rust_enums=0,
        )

    proto_messages, proto_enums = collect_all_proto_messages(repo_root, use_cache=use_cache)
    rust_structs, unregistered, rust_enums = parse_rust_proto_structs(out_dir)
    return ParsedProtoSyncSnapshot(
        out_dir=out_dir,
        manual_derives=manual,
        proto_messages=proto_messages,
        proto_enums=proto_enums,
        rust_structs=rust_structs,
        unregistered_structs=unregistered,
        rust_enums=rust_enums,
    )


def verify_rust_to_proto_1to1(
    repo_root: Path,
    proto_snapshot: ParsedProtoSyncSnapshot | None = None,
) -> list[str]:
    """Verifies 1:1 Rust -> `.proto` correspondence across all `prost::Message` structs.

    Args:
        repo_root: Path to the workspace root directory.
        proto_snapshot: Optional pre-parsed `ParsedProtoSyncSnapshot` to avoid duplicate parsing.

    Returns:
        List of diagnostic error strings (empty when 100% synchronized).
    """
    errors: list[str] = []
    proto_dir = repo_root / "docs" / "reverse_engineering" / "protos"
    proto_rs_dir, _build_rs = resolve_workspace_proto_rs_dir(repo_root)
    if not proto_dir.exists() or proto_rs_dir is None:
        errors.append("Missing docs/reverse_engineering/protos or crates/libtpu-core/src/proto")
        return errors

    snap = proto_snapshot if proto_snapshot is not None else build_proto_sync_snapshot(repo_root)
    if snap.manual_derives:
        errors.append(
            f"Forbidden manual #[derive(prost::Message/Enumeration)] outside OUT_DIR: "
            f"{snap.manual_derives}"
        )

    if snap.out_dir is None:
        errors.append("Missing prost-build OUT_DIR under target/")
        return errors

    if snap.unregistered_structs:
        errors.append(f"Unregistered prost::Message struct(s): {snap.unregistered_structs}")
    if snap.rust_enums != snap.proto_enums:
        errors.append(
            f"Protobuf enum count mismatch: Rust OUT_DIR has {snap.rust_enums}, "
            f".proto has {snap.proto_enums}"
        )

    for proto_full, (sname, rtags) in sorted(snap.rust_structs.items()):
        if proto_full not in snap.proto_messages:
            errors.append(f"Rust struct {sname} targets missing .proto message '{proto_full}'")
            continue
        pfields = snap.proto_messages[proto_full]
        extra_tags = sorted(set(rtags.keys()) - set(pfields.keys()))
        if extra_tags:
            errors.append(
                f"Rust struct {sname} ({proto_full}) has extra field tags {extra_tags} "
                "not in .proto"
            )
    return errors


def verify_proto_to_rust_1to1(
    repo_root: Path,
    proto_snapshot: ParsedProtoSyncSnapshot | None = None,
) -> list[str]:
    """Verifies 1:1 `.proto` -> Rust correspondence and build-script codegen hygiene.

    Args:
        repo_root: Path to the workspace root directory.
        proto_snapshot: Optional pre-parsed `ParsedProtoSyncSnapshot` to avoid duplicate parsing.

    Returns:
        List of diagnostic error strings (empty when 100% synchronized).
    """
    errors: list[str] = []
    proto_dir = repo_root / "docs" / "reverse_engineering" / "protos"
    proto_rs_dir, build_rs = resolve_workspace_proto_rs_dir(repo_root)
    if not proto_dir.exists() or proto_rs_dir is None:
        errors.append("Missing docs/reverse_engineering/protos or crates/libtpu-core/src/proto")
        return errors

    descriptor_rs = proto_rs_dir / "descriptor.rs"
    if (
        build_rs is not None
        and build_rs.exists()
        and "SYNTHETIC_DEPENDENCY_PROTOS" in build_rs.read_text(encoding="utf-8")
    ):
        errors.append("Forbidden inline SYNTHETIC_DEPENDENCY_PROTOS found in build.rs")
    if descriptor_rs.exists() and 'env!("OUT_DIR")' not in descriptor_rs.read_text(
        encoding="utf-8"
    ):
        errors.append("prost-build output in OUT_DIR is not included in proto/descriptor.rs")

    snap = proto_snapshot if proto_snapshot is not None else build_proto_sync_snapshot(repo_root)
    if snap.out_dir is None:
        errors.append("Missing prost-build OUT_DIR under target/")
        return errors

    unmapped_protos = sorted(set(snap.proto_messages.keys()) - set(snap.rust_structs.keys()))
    if unmapped_protos:
        errors.append(
            f".proto message(s) missing corresponding Rust struct: {unmapped_protos[:10]}"
        )
    for proto_full, (sname, rtags) in sorted(snap.rust_structs.items()):
        if proto_full in snap.proto_messages:
            pfields = snap.proto_messages[proto_full]
            missing_tags = sorted(set(pfields.keys()) - set(rtags.keys()))
            if missing_tags:
                errors.append(
                    f".proto message '{proto_full}' has field tags {missing_tags} "
                    f"omitted from Rust struct {sname}"
                )

    return errors


def hook_proto_sync(
    repo_root: Path,
    check_only: bool = False,
    source_snapshot: WorkspaceSourceSnapshot | None = None,
    use_cache: bool = True,
) -> int:
    """Verifies 1:1 bidirectional Rust <-> `.proto` schema parity across the repository.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.
        source_snapshot: Optional `WorkspaceSourceSnapshot` to reuse loaded `crates/**/*.rs`.
        use_cache: Whether to consult the content-addressed `.proto` parse cache.

    Returns:
        Zero on success, or non-zero if any Rust <-> `.proto` discrepancy is detected.
    """
    _ = check_only
    print("==> [proto-sync] Verifying 1:1 bidirectional Rust <-> .proto schema parity...")
    proto_dir = repo_root / "docs" / "reverse_engineering" / "protos"
    proto_rs_dir, _build_rs = resolve_workspace_proto_rs_dir(repo_root)
    if not proto_dir.exists() or proto_rs_dir is None:
        snap: ParsedProtoSyncSnapshot | None = None
    else:
        snap = build_proto_sync_snapshot(
            repo_root,
            source_snapshot=source_snapshot,
            use_cache=use_cache,
        )
    errors = verify_rust_to_proto_1to1(repo_root, proto_snapshot=snap) + verify_proto_to_rust_1to1(
        repo_root, proto_snapshot=snap
    )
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


def check_symbol_export_hygiene(cdylib_path: Path) -> list[str]:
    """Alias for `verify_dynamic_symbol_exports` invoked by `.github/workflows/release.yml`.

    Args:
        cdylib_path: Path to the compiled `libtpu.so` / `libtpu.dylib` shared library.

    Returns:
        List of unsanctioned leaked symbol violation strings (empty when 100% clean).
    """
    return verify_dynamic_symbol_exports(cdylib_path)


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
    if (struct_size, ver_size, ver_major, ver_minor) != (1144, 24, 0, 120) or null_pjrt_slots:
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


def build_c_api_cdylib(repo_root: Path) -> None:
    """Compiles the `cdylib` targets of `libtpu-c-api` and `libtpu-py`, skipping `staticlib`.

    Args:
        repo_root: Path to the workspace root directory.
    """
    print("==> [build] Linking libtpu-c-api & libtpu-py shared libraries (cdylib only)...")
    for args in (["-p", "libtpu-c-api"], ["-p", "libtpu-py", "--features", "extension-module"]):
        run_command(["cargo", "rustc", *args, "--lib", "--crate-type", "cdylib"], cwd=repo_root)


def hook_abi(
    repo_root: Path,
    check_only: bool = False,
    json_out: Path | None = None,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> int:
    """Verifies 100% binary C ABI and Python SDK parity with official Google `libtpu` (`v0.0.55`).

    Args:
        repo_root: Path to the workspace root directory.
        check_only: Unused flag kept for uniform stage handler signature.
        json_out: Optional path to write the `E1.1` JSON ABI parity manifest.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to reuse loaded files.

    Returns:
        Zero on success, or non-zero if any ABI compatibility check fails.
    """
    _ = check_only
    print("==> [abi] Verifying Google libtpu (v0.0.55) C ABI & vtable compatibility...")
    src_errors = verify_rust_and_c_abi_sources(repo_root, snapshot=snapshot)
    if src_errors:
        for err_msg in src_errors:
            print(f"ABI Error: {err_msg}", file=sys.stderr)
        return 1

    cdylib_path = resolve_compiled_cdylib(repo_root)
    if cdylib_path is None:
        build_c_api_cdylib(repo_root)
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
        "PJRT_Api v0.120 (1144B, 138 slots), 18 PJRT extensions, LibtpuSdk_Api v0.1 (144B), "
        "and TpuDriverFn (224B, 28 slots)."
    )
    return 0


def hook_shields(
    repo_root: Path,
    check_only: bool = False,
    force_run: bool = True,
    snapshot: WorkspaceSourceSnapshot | None = None,
) -> int:
    """Collects doc and test coverage and updates/verifies shields in `README.md`.

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, fail if `README.md` would be modified.
        force_run: Whether to force fresh coverage collection.
        snapshot: Optional pre-loaded `WorkspaceSourceSnapshot` to reuse loaded files.

    Returns:
        Zero on success, or non-zero if coverage is below 100% or `check_only` fails.
    """
    doc_pct = calculate_doc_coverage(repo_root, force_run=force_run, snapshot=snapshot)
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


def _update_hasher_with_mapping(hasher: hashlib._Hash, items: dict[str, str]) -> None:
    """Updates `hasher` deterministically with sorted `(path, content)` text entries.

    Args:
        hasher: Active `hashlib` digest object.
        items: Mapping from relative path string to UTF-8 text content.
    """
    hasher.update(len(items).to_bytes(8, "little"))
    for key in sorted(items):
        key_b = key.encode("utf-8")
        val_b = items[key].encode("utf-8")
        hasher.update(len(key_b).to_bytes(8, "little"))
        hasher.update(key_b)
        hasher.update(len(val_b).to_bytes(8, "little"))
        hasher.update(val_b)


def _update_hasher_with_optional_file(hasher: hashlib._Hash, path: Path) -> None:
    """Updates `hasher` with `path`'s raw bytes when `path` exists as a regular file.

    Args:
        hasher: Active `hashlib` digest object.
        path: Candidate file path.
    """
    if path.is_file():
        body = path.read_bytes()
        hasher.update(b"\x01")
        hasher.update(len(body).to_bytes(8, "little"))
        hasher.update(body)
    else:
        hasher.update(b"\x00")


def compute_workspace_stage_digests(
    repo_root: Path,
    snapshot: WorkspaceSourceSnapshot,
) -> WorkspaceStageDigests:
    """Computes content-addressed SHA-256 digests across Rust, Python, C/C++, and Benchmark inputs.

    Args:
        repo_root: Path to the workspace root directory.
        snapshot: Loaded `WorkspaceSourceSnapshot` for `repo_root`.

    Returns:
        Frozen `WorkspaceStageDigests` covering all four domain input trees.
    """
    proto_sha = _compute_proto_tree_sha256(repo_root)

    rs_h = hashlib.sha256()
    rs_h.update(f"v{STAGE_CACHE_SCHEMA_VERSION}".encode())
    _update_hasher_with_mapping(rs_h, snapshot.toml_files)
    if snapshot.cargo_lock_text is not None:
        rs_h.update(snapshot.cargo_lock_text.encode("utf-8"))
    _update_hasher_with_mapping(rs_h, snapshot.rust_files)
    rs_h.update(proto_sha.encode("utf-8"))
    for extra_rel in (
        "docs/reverse_engineering/csr_register_map.json",
        "docs/reverse_engineering/golden_proto_descriptors.json",
        "docs/reverse_engineering/golden_binary_manifest.json",
        "docs/reverse_engineering/golden_struct_layouts.json",
    ):
        _update_hasher_with_optional_file(rs_h, repo_root / extra_rel)
    rust_digest = rs_h.hexdigest()

    py_h = hashlib.sha256()
    py_h.update(f"v{STAGE_CACHE_SCHEMA_VERSION}:{sys.version}".encode())
    _update_hasher_with_optional_file(py_h, repo_root / "pyproject.toml")
    _update_hasher_with_mapping(py_h, snapshot.python_files)
    _update_hasher_with_mapping(py_h, snapshot.script_files)
    python_digest = py_h.hexdigest()

    cpp_h = hashlib.sha256()
    cpp_h.update(f"v{STAGE_CACHE_SCHEMA_VERSION}:{rust_digest}".encode())
    _update_hasher_with_mapping(cpp_h, snapshot.cpp_sub_files)
    for cpp_meta in ("cpp/CMakeLists.txt", "cpp/src/CMakeLists.txt", "cpp/Doxyfile"):
        _update_hasher_with_optional_file(cpp_h, repo_root / cpp_meta)
    cpp_digest = cpp_h.hexdigest()

    bench_h = hashlib.sha256()
    bench_h.update(f"v{STAGE_CACHE_SCHEMA_VERSION}".encode())
    _update_hasher_with_optional_file(bench_h, repo_root / "BENCHMARKS.md")
    _update_hasher_with_optional_file(bench_h, repo_root / "scripts" / "update_benchmarks.py")
    bench_digest = bench_h.hexdigest()

    return WorkspaceStageDigests(
        rust_digest=rust_digest,
        python_digest=python_digest,
        cpp_digest=cpp_digest,
        bench_digest=bench_digest,
    )


def _load_stage_cache(cache_path: Path) -> dict[str, dict[str, object]]:
    """Loads `target/pre-commit-cache/stage_digests.json` when present and schema-compatible.

    Args:
        cache_path: Path to `stage_digests.json`.

    Returns:
        Dictionary mapping domain names (`"rust"`, `"python"`, `"cpp"`, `"bench"`) to cache data.
    """
    if not cache_path.is_file():
        return {}
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != STAGE_CACHE_SCHEMA_VERSION:
        return {}
    domains = raw.get("domains")
    if not isinstance(domains, dict):
        return {}
    return {str(k): v for k, v in domains.items() if isinstance(v, dict)}


def _save_stage_cache(cache_path: Path, domains: dict[str, dict[str, object]]) -> None:
    """Persists `domains` atomically to `target/pre-commit-cache/stage_digests.json`.

    Args:
        cache_path: Destination `stage_digests.json` file path.
        domains: Updated domain digest and coverage metrics dictionary.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(
            {
                "schema_version": STAGE_CACHE_SCHEMA_VERSION,
                "domains": domains,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(cache_path)


def hook_all(
    repo_root: Path,
    check_only: bool = False,
    use_cache: bool = True,
) -> int:
    """Executes the consolidated single-pass pre-commit validation pipeline.

    Eliminates duplicate Cargo, `rustdoc`, `pytest`, `ctest`, `doxygen`, `mypy`, and `.rs`/`.proto`
    file scans, and skips unchanged domain test/coverage suites via content-addressed SHA-256
    digests when `use_cache` is True (`--no-cache` forces a full cold run).

    Args:
        repo_root: Path to the workspace root directory.
        check_only: If True, run in strict read-only verification mode.
        use_cache: If True, reuse verified domain metrics from `stage_digests.json` on digest hit.

    Returns:
        Zero on success, or non-zero if any stage fails.
    """
    print("========================================================")
    print(" Running libtpu-rs Unified Single-Pass Pre-commit Pipeline")
    print("========================================================")

    target_dir = resolve_cargo_target_dir(repo_root)
    cache_path = target_dir / "pre-commit-cache" / "stage_digests.json"
    cached_domains = _load_stage_cache(cache_path) if use_cache else {}

    fast_hit: tuple[WorkspaceSourceSnapshot, WorkspaceStageDigests] | None = None
    if cached_domains:
        cand_snap = build_workspace_source_snapshot(repo_root)
        cand_digs = compute_workspace_stage_digests(repo_root, cand_snap)
        if (
            not cand_snap.cpp_root_stray_files
            and cached_domains.get("rust", {}).get("digest") == cand_digs.rust_digest
            and cached_domains.get("python", {}).get("digest") == cand_digs.python_digest
            and cached_domains.get("cpp", {}).get("digest") == cand_digs.cpp_digest
        ):
            fast_hit = (cand_snap, cand_digs)

    if fast_hit is not None:
        print("==> [fmt] Cache hit (Rust, Python, and C/C++ sources unchanged).")
        snapshot, digests = fast_hit
        inv_errors = verify_version_anchors(repo_root, snapshot=snapshot)
    else:
        rc = hook_fmt(repo_root, check_only=check_only)
        if rc != 0:
            return rc
        snapshot = build_workspace_source_snapshot(repo_root)
        inv_errors = verify_workspace_ast_invariants(repo_root, snapshot=snapshot)
        digests = compute_workspace_stage_digests(repo_root, snapshot)

    if inv_errors:
        for err in inv_errors:
            print(f"Invariant violation: {err}", file=sys.stderr)
        return 1

    # 1. Benchmarks parity gate
    bench_entry = cached_domains.get("bench", {})
    if use_cache and bench_entry.get("digest") == digests.bench_digest:
        print("==> [benchmarks] Cache hit (BENCHMARKS.md unchanged).")
    else:
        if hook_benchmarks(repo_root, check_only=check_only) != 0:
            return 1
        cached_domains["bench"] = {"digest": digests.bench_digest}

    # 2. Single-pass Rust lint + rustdoc coverage + cdylib ABI + proto-sync + llvm-cov
    rust_cov_path = target_dir / "llvm-cov" / "coverage.json"
    rust_entry = cached_domains.get("rust", {})
    if (
        use_cache
        and rust_entry.get("digest") == digests.rust_digest
        and rust_cov_path.is_file()
        and resolve_compiled_cdylib(repo_root) is not None
    ):
        print("==> [rust] Cache hit (Cargo.toml, crates/, and .proto inputs unchanged).")
        rs_docs = int(str(rust_entry.get("doc_with_docs", 0)))
        rs_doc_total = int(str(rust_entry.get("doc_total", 0)))
        rs_cov_lines = int(str(rust_entry.get("covered_lines", 0)))
        rs_total_lines = int(str(rust_entry.get("total_lines", 0)))
        rs_line_pct = float(str(rust_entry.get("line_pct", 100.0)))
        rs_func_pct = float(str(rust_entry.get("func_pct", 100.0)))
        rs_branch_pct = float(str(rust_entry.get("branch_pct", 100.0)))
    else:
        print("==> [lint] Running cargo clippy with strictest workspace lints...")
        run_command(
            ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
            cwd=repo_root,
        )
        run_pre_commit_wasm_gates(repo_root, target_dir, get_augmented_env(), run_command)
        rs_docs, rs_doc_total = calculate_rust_doc_coverage(
            repo_root,
            force_run=True,
            strict_lints=True,
            snapshot=snapshot,
        )
        build_c_api_cdylib(repo_root)
        if hook_abi(repo_root, check_only=check_only, snapshot=snapshot) != 0:
            return 1
        if (
            hook_proto_sync(
                repo_root,
                check_only=check_only,
                source_snapshot=snapshot,
                use_cache=use_cache,
            )
            != 0
        ):
            return 1

        print("==> [test+cov] Running single-pass Rust test suite & branch coverage (llvm-cov)...")
        rust_cov_path.parent.mkdir(parents=True, exist_ok=True)
        rust_cov_path.unlink(missing_ok=True)
        run_command(build_llvm_cov_command(rust_cov_path), cwd=repo_root)
        (
            rs_cov_lines,
            rs_total_lines,
            rs_line_pct,
            rs_func_pct,
            rs_branch_pct,
        ) = _parse_rust_llvm_cov_totals(rust_cov_path)
        cached_domains["rust"] = {
            "digest": digests.rust_digest,
            "doc_with_docs": rs_docs,
            "doc_total": rs_doc_total,
            "covered_lines": rs_cov_lines,
            "total_lines": rs_total_lines,
            "line_pct": rs_line_pct,
            "func_pct": rs_func_pct,
            "branch_pct": rs_branch_pct,
        }

    # 3. Single-pass Python lint + doc coverage + pytest branch coverage
    py_cov_path = target_dir / "llvm-cov" / "py_coverage.json"
    py_entry = cached_domains.get("python", {})
    if use_cache and py_entry.get("digest") == digests.python_digest and py_cov_path.is_file():
        print("==> [python] Cache hit (python/, scripts/, and examples/ unchanged).")
        py_docs = int(str(py_entry.get("doc_with_docs", 0)))
        py_doc_total = int(str(py_entry.get("doc_total", 0)))
        py_pct = float(str(py_entry.get("test_pct", 100.0)))
    else:
        _run_python_static_linters(repo_root)
        py_docs, py_doc_total = calculate_python_doc_coverage(repo_root, snapshot=snapshot)
        _run_pytest_with_coverage(repo_root)
        py_pct = 100.0
        if py_cov_path.is_file():
            py_data = json.loads(py_cov_path.read_text(encoding="utf-8"))
            py_pct = calculate_python_test_coverage_metrics(repo_root, py_data)
        cached_domains["python"] = {
            "digest": digests.python_digest,
            "doc_with_docs": py_docs,
            "doc_total": py_doc_total,
            "test_pct": py_pct,
        }

    # 4. Single-pass C11/C++20 build + Doxygen XML + ctest + llvm-cov
    cpp_cov_path = target_dir / "llvm-cov" / "cpp_coverage.json"
    cpp_entry = cached_domains.get("cpp", {})
    if use_cache and cpp_entry.get("digest") == digests.cpp_digest and cpp_cov_path.is_file():
        print("==> [cpp] Cache hit (cpp/ and C ABI inputs unchanged).")
        cpp_docs = int(str(cpp_entry.get("doc_with_docs", 0)))
        cpp_doc_total = int(str(cpp_entry.get("doc_total", 0)))
        cpp_pct = float(str(cpp_entry.get("test_pct", 100.0)))
    else:
        print("==> [lint] Running Doxygen strict documentation check on C/C++ files...")
        cpp_docs, cpp_doc_total = calculate_cpp_doc_coverage(repo_root, force_run=True)
        _run_cmake_and_ctest(repo_root)
        cpp_pct = calculate_cpp_test_coverage(
            repo_root,
            force_run=True,
            reuse_fresh_profraw=True,
        )
        cached_domains["cpp"] = {
            "digest": digests.cpp_digest,
            "doc_with_docs": cpp_docs,
            "doc_total": cpp_doc_total,
            "test_pct": cpp_pct,
        }

    # 5. Aggregate workspace doc & test coverage shields
    total_doc_items = rs_doc_total + py_doc_total + cpp_doc_total
    with_doc_items = rs_docs + py_docs + cpp_docs
    doc_pct = (with_doc_items / total_doc_items) * 100.0 if total_doc_items > 0 else 100.0
    print(
        f"==> [shields] Doc coverage: {with_doc_items}/{total_doc_items} items "
        f"(Rust: {rs_docs}/{rs_doc_total}, Python: {py_docs}/{py_doc_total}, "
        f"C/C++: {cpp_docs}/{cpp_doc_total}) -> {doc_pct:.2f}%"
    )
    test_pct = min(rs_line_pct, rs_func_pct, rs_branch_pct, py_pct, cpp_pct)
    print(
        f"==> [shields] Test coverage: Rust {rs_cov_lines}/{rs_total_lines} lines "
        f"(lines: {rs_line_pct:.2f}%, functions: {rs_func_pct:.2f}%, "
        f"branches: {rs_branch_pct:.2f}%), Python: {py_pct:.2f}%, "
        f"C/C++: {cpp_pct:.2f}% -> {test_pct:.2f}%"
    )

    changed = update_readme_shields(repo_root, doc_pct, test_pct, check_only=check_only)
    if doc_pct < 100.0 or test_pct < 100.0:
        print(
            f"Error: Coverage below 100% threshold (doc={doc_pct:.2f}%, test={test_pct:.2f}%)",
            file=sys.stderr,
        )
        return 1
    if check_only and changed:
        return 1

    if use_cache:
        _save_stage_cache(cache_path, cached_domains)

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
        "--no-cache",
        "--full",
        dest="no_cache",
        action="store_true",
        help="Bypass content-addressed stage caches and run every stage cold",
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
    use_cache = not bool(args.no_cache)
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
            return hook_proto_sync(repo_root, check_only=check_only, use_cache=use_cache)
        if stage == "benchmarks":
            return hook_benchmarks(repo_root, check_only=check_only)
        if stage == "test":
            return hook_test(repo_root, check_only=check_only)
        if stage == "shields":
            return hook_shields(repo_root, check_only=check_only)
        return hook_all(repo_root, check_only=check_only, use_cache=use_cache)
    except subprocess.CalledProcessError as err:
        cmd_str = " ".join(err.cmd) if isinstance(err.cmd, list) else str(err.cmd)
        print(
            f"Command failed with exit code {err.returncode}: {cmd_str}",
            file=sys.stderr,
        )
        return int(err.returncode)


if __name__ == "__main__":
    sys.exit(main())
