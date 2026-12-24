"""Unit tests for single-pass `scripts/pre_commit.py` caching, manifest fast-paths, and ratchets."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import scripts.pre_commit as pc

NL = chr(10)


def _write_minimal_clean_workspace(ws: Path) -> None:
    """Populates a minimal 100%-compliant synthetic workspace in `ws`.

    Args:
        ws: Temporary directory root to initialize.
    """
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "Cargo.toml").write_text(
        '[workspace.package]\nversion = "0.0.54"\n',
        encoding="utf-8",
    )
    (ws / "Cargo.lock").write_text(
        '[[package]]\nname = "libtpu-core"\nversion = "0.0.54"\n',
        encoding="utf-8",
    )
    (ws / "pyproject.toml").write_text('[project]\nversion = "0.0.54"\n', encoding="utf-8")
    (ws / "README.md").write_text(
        f"# `libtpu-rs`{NL}{NL}"
        "[![% doc coverage](https://img.shields.io/badge/doc%20coverage-100%25-brightgreen.svg)]"
        f"(#verification--quality-gates){NL}"
        "[![% test coverage](https://img.shields.io/badge/test%20coverage-100%25-brightgreen.svg)]"
        f"(#verification--quality-gates){NL}",
        encoding="utf-8",
    )
    core_src = ws / "crates" / "libtpu-core" / "src"
    core_src.mkdir(parents=True, exist_ok=True)
    (ws / "crates" / "libtpu-core" / "Cargo.toml").write_text(
        '[package]\nname = "libtpu-core"\n',
        encoding="utf-8",
    )
    (core_src / "lib.rs").write_text(
        '//! Core.\npub const LIBTPU_PYPI_VERSION: &str = "0.0.54";\n',
        encoding="utf-8",
    )
    (core_src / "error.rs").write_text(
        "//! Error.\n#[derive(Debug, Display, Error, From)]\npub enum LibTpuError { Ok }\n",
        encoding="utf-8",
    )
    py_pkg = ws / "python" / "libtpu"
    py_pkg.mkdir(parents=True, exist_ok=True)
    (py_pkg / "__init__.py").write_text(
        '"""Package doc."""\n__version__: str = "0.0.54"\n',
        encoding="utf-8",
    )
    (ws / "python" / "conftest.py").write_text('"""Root conftest."""\n', encoding="utf-8")
    cpp_src = ws / "cpp" / "src"
    cpp_src.mkdir(parents=True, exist_ok=True)
    (cpp_src / "libtpu.h").write_text(
        '/** @file libtpu.h */\n#define LIBTPU_VERSION_STRING "0.0.54"\n',
        encoding="utf-8",
    )


def test_snapshot_resolvers_env_and_line_limit_ratchet(tmp_path: Path) -> None:
    """Tests `WorkspaceSourceSnapshot`, crate path resolvers, `CI` env, and `< 2,000`-line ratchet.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    env_local = {"CARGO_TARGET_DIR": str(tmp_path / "local_target")}
    with patch.dict("os.environ", env_local, clear=True):
        aug_local = pc.get_augmented_env()
        assert aug_local["CARGO_INCREMENTAL"] == "1"

    with patch.dict("os.environ", {"CI": "true"}, clear=True):
        aug_ci = pc.get_augmented_env()
        assert aug_ci["CARGO_INCREMENTAL"] == "0"

    assert pc.resolve_workspace_error_rs(tmp_path) is None
    assert pc.resolve_workspace_proto_rs_dir(tmp_path) == (None, None)

    ws = tmp_path / "ws"
    _write_minimal_clean_workspace(ws)
    assert pc.resolve_workspace_error_rs(ws) == ws / "crates" / "libtpu-core" / "src" / "error.rs"

    types_err = ws / "crates" / "libtpu-types" / "src" / "error.rs"
    types_err.parent.mkdir(parents=True)
    types_err.write_text(
        "//! Types error.\n#[derive(Debug, Display, Error, From)]\npub enum LibTpuError { Ok }\n",
        encoding="utf-8",
    )
    assert pc.resolve_workspace_error_rs(ws) == types_err

    proto_crate_src = ws / "crates" / "libtpu-proto" / "src"
    proto_crate_src.mkdir(parents=True)
    (proto_crate_src / "descriptor.rs").write_text(
        '//! Desc.\n// env!("OUT_DIR")\n', encoding="utf-8"
    )
    assert pc.resolve_workspace_proto_rs_dir(ws) == (
        proto_crate_src,
        ws / "crates" / "libtpu-proto" / "build.rs",
    )

    snap = pc.build_workspace_source_snapshot(ws)
    assert pc.verify_rust_file_line_limits(ws, snapshot=snap) == []
    assert pc.calculate_python_doc_coverage(ws, snapshot=snap) == (1, 1)

    oversized_new = ws / "crates" / "libtpu-core" / "src" / "too_big.rs"
    oversized_new.write_text(
        "//! Too big.\n" + ("/// Doc.\npub const X: u32 = 1;\n" * 1005),
        encoding="utf-8",
    )
    limit_errs = pc.verify_rust_file_line_limits(ws)
    assert len(limit_errs) == 1
    assert "too_big.rs" in limit_errs[0]
    assert f"exceeds maximum allowed {pc.MAX_RUST_FILE_LINES} lines" in limit_errs[0]

    with patch.dict(
        pc.LEGACY_OVERSIZED_RUST_FILES,
        {"crates/libtpu-core/src/too_big.rs": 2011},
        clear=False,
    ):
        assert pc.verify_rust_file_line_limits(ws) == []

    with patch.dict(
        pc.LEGACY_OVERSIZED_RUST_FILES,
        {"crates/libtpu-core/src/too_big.rs": 2010},
        clear=False,
    ):
        assert len(pc.verify_rust_file_line_limits(ws)) == 1

    py_dir = ws / "python" / "libtpu"
    py_dir.mkdir(parents=True, exist_ok=True)
    (py_dir / "stub_big.pyi").write_text(
        '"""Stub."""\n' + ("X: int\n" * 2050),
        encoding="utf-8",
    )
    assert pc.verify_python_file_line_limits(ws) == []

    oversized_py = py_dir / "too_big.py"
    oversized_py.write_text(
        '"""Too big."""\n' + ("X = 1\n" * 2005),
        encoding="utf-8",
    )
    py_errs = pc.verify_python_file_line_limits(ws)
    assert len(py_errs) == 1
    assert "too_big.py" in py_errs[0]
    assert f"exceeds maximum allowed {pc.MAX_PYTHON_FILE_LINES} lines" in py_errs[0]

    with patch.dict(
        pc.LEGACY_OVERSIZED_PYTHON_FILES,
        {"python/libtpu/too_big.py": 2006},
        clear=False,
    ):
        assert pc.verify_python_file_line_limits(ws) == []

    with patch.dict(
        pc.LEGACY_OVERSIZED_PYTHON_FILES,
        {"python/libtpu/too_big.py": 2005},
        clear=False,
    ):
        assert len(pc.verify_python_file_line_limits(ws)) == 1


def test_proto_sync_manifest_fastpath_tamper_detection_and_cache(tmp_path: Path) -> None:
    """Tests `generated_proto_sync_manifest.json` SHA-256 verification and `.proto` cache.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    ws = tmp_path / "proto_ws"
    proto_dir = ws / "docs" / "reverse_engineering" / "protos"
    ext_dir = ws / "protos" / "libtpu_ext"
    proto_rs_dir = ws / "crates" / "libtpu-core" / "src" / "proto"
    proto_dir.mkdir(parents=True)
    ext_dir.mkdir(parents=True)
    proto_rs_dir.mkdir(parents=True)

    (proto_dir / "demo.proto").write_text(
        'syntax = "proto3";\npackage demo;\nenum Kind { KIND_UNSPECIFIED = 0; }\n'
        "service DemoSvc { rpc Ping(Item) returns (Item); }\n"
        "message Item {\n  int32 id = 1;\n}\n",
        encoding="utf-8",
    )
    (ext_dir / "ext.proto").write_text(
        'syntax = "proto3";\npackage libtpu.ext;\nmessage ExtMsg {\n  string tag = 1;\n}\n',
        encoding="utf-8",
    )
    (proto_rs_dir / "descriptor.rs").write_text('//! Desc.\n// env!("OUT_DIR")\n', encoding="utf-8")

    # Cold + warm `.proto` cache + corrupt cache fallback
    msgs1, enums1 = pc.collect_all_proto_messages(ws, use_cache=True)
    assert enums1 == 1
    assert set(msgs1.keys()) == {"demo.Item", "libtpu.ext.ExtMsg"}
    msgs2, enums2 = pc.collect_all_proto_messages(ws, use_cache=True)
    assert (msgs2, enums2) == (msgs1, enums1)

    cache_file = ws / "target" / "pre-commit-cache" / "proto_messages_cache.json"
    assert cache_file.is_file()
    cache_file.write_text('{"proto_sha256": "stale", "messages": "bad"}', encoding="utf-8")
    msgs3, enums3 = pc.collect_all_proto_messages(ws, use_cache=True)
    assert (msgs3, enums3) == (msgs1, enums1)

    same_sha = pc._compute_proto_tree_sha256(ws)
    cache_file.write_text(
        json.dumps({"proto_sha256": same_sha, "messages": "not-a-dict"}),
        encoding="utf-8",
    )
    msgs4, enums4 = pc.collect_all_proto_messages(ws, use_cache=True)
    assert (msgs4, enums4) == (msgs1, enums1)

    # Test pointer file fast-path + stale pointer fallback + non-build subdir skipping
    out_dir = ws / "target" / "debug" / "build" / "libtpu-core" / "hash123" / "out"
    out_dir.mkdir(parents=True)
    (ws / "target" / "doc").mkdir(parents=True)
    traits_rs = out_dir / "generated_proto_traits.rs"
    traits_content = (
        "pub const BIJ: &[(&str, &str)] = &[\n"
        '    ("demo.Item", "generated_prost_schemas::demo::Item"),\n'
        '    ("libtpu.ext.ExtMsg", "generated_prost_schemas::libtpu::ext::ExtMsg"),\n'
        "];\n"
    )
    traits_rs.write_text(traits_content, encoding="utf-8")

    pointer = ws / "target" / "proto-fds-cache" / "latest_prost_out_dir.txt"
    pointer.parent.mkdir(parents=True)
    pointer.write_text(str(out_dir), encoding="utf-8")
    assert pc.find_prost_out_dir(ws) == out_dir

    pointer.write_text(str(ws / "target" / "missing_out"), encoding="utf-8")
    assert pc.find_prost_out_dir(ws) == out_dir

    assert pc._scan_target_root_for_prost_out_dirs(ws / "nonexistent_target") == []

    # Build valid SHA-256 verified `generated_proto_sync_manifest.json`
    demo_rs = out_dir / "demo.rs"
    demo_rs.write_text(
        "#[derive(Clone, Copy, Enumeration)]\npub enum Kind { Unspecified = 0 }\n"
        "pub mod item_nested {\n"
        "    #[derive(Clone, PartialEq, Oneof)]\n"
        "    pub enum Payload { Raw(i32) }\n"
        "}\n"
        "#[derive(Clone, Message)]\npub struct Item {\n"
        '    #[prost(int32, tag = "1")]\n    pub id: i32,\n}\n',
        encoding="utf-8",
    )
    ext_rs = out_dir / "libtpu.ext.rs"
    ext_rs.write_text(
        "#[derive(Clone, Message)]\npub struct ExtMsg {\n"
        '    #[prost(string, tag = "1")]\n    pub tag: String,\n}\n',
        encoding="utf-8",
    )

    unit_h = hashlib.sha256()
    for fname in ("demo.rs", "libtpu.ext.rs"):
        fb = fname.encode("utf-8")
        rb = (out_dir / fname).read_bytes()
        unit_h.update(len(fb).to_bytes(8, "little"))
        unit_h.update(fb)
        unit_h.update(len(rb).to_bytes(8, "little"))
        unit_h.update(rb)
    unit_sha = unit_h.hexdigest()

    comb_h = hashlib.sha256()
    tb = traits_rs.read_bytes()
    comb_h.update(len(tb).to_bytes(8, "little"))
    comb_h.update(tb)
    comb_h.update(b"core")
    comb_h.update(unit_sha.encode("utf-8"))

    manifest_path = out_dir / "generated_proto_sync_manifest.json"
    valid_manifest: dict[str, object] = {
        "schema_version": pc.PROTO_SYNC_MANIFEST_VERSION,
        "fds_sha256": same_sha,
        "combined_rs_sha256": comb_h.hexdigest(),
        "units": [
            {
                "unit": "core",
                "out_dir": str(out_dir),
                "owned_rs_files": ["demo.rs", "libtpu.ext.rs"],
                "rs_files_sha256": unit_sha,
            }
        ],
        "rust_enums": 1,
        "unregistered_structs": [],
        "mapped_structs": {
            "demo.Item": ["Item", {"1": "id"}],
            "libtpu.ext.ExtMsg": ["ExtMsg", {"1": "tag"}],
            "ignored_bad_entry": "not-a-pair",
        },
    }
    manifest_path.write_text(json.dumps(valid_manifest), encoding="utf-8")
    loaded = pc._try_load_verified_proto_sync_manifest(out_dir)
    assert loaded is not None
    assert loaded[2] == 1
    assert pc.hook_proto_sync(ws, check_only=True) == 0

    # Test every tamper / invalid-schema branch in `_try_load_verified_proto_sync_manifest`
    for bad_payload in (
        {"schema_version": 999},
        {"schema_version": pc.PROTO_SYNC_MANIFEST_VERSION, "units": "bad"},
        {"schema_version": pc.PROTO_SYNC_MANIFEST_VERSION, "units": ["not-a-dict"]},
        {
            "schema_version": pc.PROTO_SYNC_MANIFEST_VERSION,
            "units": [{"unit": "s0", "out_dir": str(ws / "missing"), "owned_rs_files": []}],
        },
        {
            "schema_version": pc.PROTO_SYNC_MANIFEST_VERSION,
            "units": [
                {
                    "unit": "s0",
                    "out_dir": str(out_dir),
                    "owned_rs_files": ["missing.rs"],
                    "rs_files_sha256": "dead",
                }
            ],
        },
        {
            **valid_manifest,
            "units": [
                {
                    "unit": "core",
                    "out_dir": str(out_dir),
                    "owned_rs_files": ["demo.rs", "libtpu.ext.rs"],
                    "rs_files_sha256": "tampered_unit_sha",
                }
            ],
        },
        {**valid_manifest, "combined_rs_sha256": "tampered_combined_sha"},
        {**valid_manifest, "mapped_structs": "not-a-dict"},
    ):
        manifest_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        assert pc._try_load_verified_proto_sync_manifest(out_dir) is None

    # Even with corrupt manifest JSON content, `parse_rust_proto_structs` falls back to `.rs` files!
    assert pc.hook_proto_sync(ws, check_only=True, use_cache=False) == 0


def test_single_pass_hook_all_stage_cache_and_nextest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests `hook_all` cold run, warm stage-digest cache hit, `--no-cache`, and failure branches.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    cov_out = tmp_path / "coverage.json"
    with patch("shutil.which", return_value="/usr/local/bin/cargo-nextest"):
        cmd_nx = pc.build_llvm_cov_command(cov_out, env={"PATH": "/usr/local/bin"})
        assert "nextest" in cmd_nx
    with patch("shutil.which", return_value=None):
        cmd_std = pc.build_llvm_cov_command(cov_out)
        assert "nextest" not in cmd_std

    dummy_cdylib = tmp_path / "libtpu.so"
    dummy_cdylib.write_bytes(b"\x7fELF")
    with patch.object(pc, "verify_dynamic_symbol_exports", return_value=[]) as mock_hyg:
        assert pc.check_symbol_export_hygiene(dummy_cdylib) == []
        assert mock_hyg.call_count == 1

    # Test `calculate_cpp_test_coverage` profraw reuse vs stale profraw regeneration
    cpp_ws = tmp_path / "cpp_ws"
    cpp_build = cpp_ws / "cpp" / "build"
    cpp_build.mkdir(parents=True)
    test_bin = cpp_build / "test_libtpu"
    test_bin.write_text("bin", encoding="utf-8")
    fresh_prof = cpp_build / "test_libtpu_123.profraw"
    fresh_prof.write_text("prof", encoding="utf-8")
    now = time.time()
    os.utime(test_bin, (now - 10, now - 10))
    os.utime(fresh_prof, (now, now))

    cpp_cmds: list[list[str]] = []

    def fake_cpp_cmd(
        cmd: list[str],
        cwd: Path,
        env: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> object:
        """Records `calculate_cpp_test_coverage` commands on fresh vs stale `.profraw`.

        Args:
            cmd: Command vector.
            cwd: Working directory.
            env: Optional environment dictionary.
            capture_output: Whether stdout is captured.

        Returns:
            CompletedProcess-compatible stub with `stdout`.
        """
        _ = (cwd, env, capture_output)
        cpp_cmds.append(list(cmd))

        class _Res:
            """Stub subprocess result."""

            stdout = (
                '{"data":[{"totals":{"lines":{"percent":100.0},'
                '"functions":{"percent":100.0},"regions":{"percent":100.0},'
                '"branches":{"count":4,"percent":100.0}}}]}'
            )

        return _Res()

    with patch.object(pc, "run_command", side_effect=fake_cpp_cmd):
        assert (
            pc.calculate_cpp_test_coverage(cpp_ws, force_run=True, reuse_fresh_profraw=True)
            == 100.0
        )
        assert not any(c[0] == "ctest" for c in cpp_cmds)
        cpp_cmds.clear()
        os.utime(fresh_prof, (now - 30, now - 30))
        assert (
            pc.calculate_cpp_test_coverage(cpp_ws, force_run=True, reuse_fresh_profraw=True)
            == 100.0
        )
        assert any(c[0] == "ctest" for c in cpp_cmds)
        cpp_cmds.clear()
        fresh_prof.write_text("prof", encoding="utf-8")
        assert (
            pc.calculate_cpp_test_coverage(cpp_ws, force_run=True, reuse_fresh_profraw=False)
            == 100.0
        )
        assert any(c[0] == "ctest" for c in cpp_cmds)

    # Test `calculate_cpp_doc_coverage` XML mtime reuse vs stale/forced rerun
    doxy_ws = tmp_path / "doxy_ws"
    (doxy_ws / "cpp" / "src").mkdir(parents=True)
    (doxy_ws / "cpp" / "Doxyfile").write_text("PROJECT_NAME = libtpu\n", encoding="utf-8")
    cpp_hdr = doxy_ws / "cpp" / "src" / "libtpu.h"
    cpp_hdr.write_text("/** @file libtpu.h */\n", encoding="utf-8")
    doxy_xml_dir = doxy_ws / "cpp" / "build" / "doxygen" / "xml"
    doxy_xml_dir.mkdir(parents=True)
    doxy_xml = doxy_xml_dir / "libtpu_8h.xml"
    doxy_xml.write_text(
        '<doxygen><compounddef kind="file"><briefdescription><para>Doc</para></briefdescription>'
        "<detaileddescription/></compounddef></doxygen>",
        encoding="utf-8",
    )
    os.utime(doxy_ws / "cpp" / "Doxyfile", (now - 20, now - 20))
    os.utime(cpp_hdr, (now - 20, now - 20))
    os.utime(doxy_xml, (now, now))
    with patch.object(pc, "run_command") as mock_doxy:
        assert pc.calculate_cpp_doc_coverage(doxy_ws, force_run=True, reuse_fresh_xml=True) == (
            1,
            1,
        )
        assert mock_doxy.call_count == 0
        assert pc.calculate_cpp_doc_coverage(doxy_ws, force_run=True, reuse_fresh_xml=False) == (
            1,
            1,
        )
        assert mock_doxy.call_count == 1
        os.utime(cpp_hdr, (now + 10, now + 10))
        assert pc.calculate_cpp_doc_coverage(doxy_ws, force_run=True, reuse_fresh_xml=True) == (
            1,
            1,
        )
        assert mock_doxy.call_count == 2

    # Test `_load_stage_cache` invalid branches
    bad_cache = tmp_path / "bad_stage_cache.json"
    assert pc._load_stage_cache(bad_cache) == {}
    bad_cache.write_text('{"schema_version": 999}', encoding="utf-8")
    assert pc._load_stage_cache(bad_cache) == {}
    bad_cache.write_text(
        json.dumps({"schema_version": pc.STAGE_CACHE_SCHEMA_VERSION, "domains": "bad"}),
        encoding="utf-8",
    )
    assert pc._load_stage_cache(bad_cache) == {}

    # Test `hook_all` end-to-end: cold miss -> warm hit -> failure gates
    ws = tmp_path / "all_ws"
    _write_minimal_clean_workspace(ws)
    (ws / "examples").mkdir(parents=True, exist_ok=True)
    (ws / "examples" / "ex.py").write_text('"""Example."""\n', encoding="utf-8")
    fake_cdylib = ws / "target" / "debug" / "libtpu.dylib"
    fake_cdylib.parent.mkdir(parents=True, exist_ok=True)
    fake_cdylib.write_text("cdylib", encoding="utf-8")

    executed: list[list[str]] = []

    def fake_pipeline_run(
        cmd: list[str],
        cwd: Path,
        env: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> object:
        """Simulates Cargo, rustdoc, pytest, doxygen, and llvm-cov outputs for `hook_all`.

        Args:
            cmd: Command vector.
            cwd: Working directory.
            env: Optional environment dictionary.
            capture_output: Capture flag.

        Returns:
            Dummy object.
        """
        _ = (env, capture_output)
        executed.append(list(cmd))
        if cmd[:3] == ["cargo", "+nightly", "doc"]:
            doc_d = cwd / "target" / "doc"
            doc_d.mkdir(parents=True, exist_ok=True)
            (doc_d / "libtpu_core.json").write_text(
                '{"src/lib.rs":{"total":10,"with_docs":10}}',
                encoding="utf-8",
            )
        elif "llvm-cov" in cmd and "--output-path" in cmd:
            out_p = Path(cmd[cmd.index("--output-path") + 1])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                '{"data":[{"totals":{"lines":{"count":20,"covered":20,"percent":100.0},'
                '"functions":{"percent":100.0},"branches":{"count":4,"percent":100.0}}}]}',
                encoding="utf-8",
            )
        elif cmd[0] == "pytest":
            for arg in cmd:
                if arg.startswith("--cov-report=json:"):
                    py_p = Path(arg.split(":", 1)[1])
                    py_p.parent.mkdir(parents=True, exist_ok=True)
                    py_p.write_text(
                        '{"totals":{"num_statements":10,"covered_lines":10,'
                        '"num_branches":2,"covered_branches":2}}',
                        encoding="utf-8",
                    )
        return object()

    def fake_cpp_cov_ok(
        repo_root: Path,
        force_run: bool = True,
        reuse_fresh_profraw: bool = True,
    ) -> float:
        """Writes `cpp_coverage.json` and returns `100.0`.

        Args:
            repo_root: Workspace root path.
            force_run: Unused force flag.
            reuse_fresh_profraw: Unused reuse flag.

        Returns:
            `100.0`.
        """
        _ = (force_run, reuse_fresh_profraw)
        cpp_p = repo_root / "target" / "llvm-cov" / "cpp_coverage.json"
        cpp_p.parent.mkdir(parents=True, exist_ok=True)
        cpp_p.write_text('{"data":[{"totals":{"lines":{"percent":100.0}}}]}', encoding="utf-8")
        return 100.0

    monkeypatch.setattr(pc, "run_command", fake_pipeline_run)
    monkeypatch.setattr(pc, "hook_abi", lambda *_a, **_kw: 0)
    monkeypatch.setattr(pc, "hook_proto_sync", lambda *_a, **_kw: 0)
    monkeypatch.setattr(pc, "calculate_cpp_doc_coverage", lambda *_a, **_kw: (5, 5))
    monkeypatch.setattr(pc, "calculate_cpp_test_coverage", fake_cpp_cov_ok)

    # 1. Cold run populates `stage_digests.json`
    assert pc.hook_all(ws, check_only=True, use_cache=True) == 0
    assert (ws / "target" / "pre-commit-cache" / "stage_digests.json").is_file()
    assert any(c[:2] == ["cargo", "clippy"] for c in executed)

    # 2. Warm run with identical files hits all 4 domain caches (including `fmt` + AST fast-path!)
    executed.clear()
    assert pc.hook_all(ws, check_only=True, use_cache=True) == 0
    assert not any(c[:2] == ["cargo", "clippy"] for c in executed)
    assert not any(c[0] == "pytest" for c in executed)

    # 2b. Partial cache miss (Python edit) re-runs `fmt` + Python while hitting Rust & C++ cache
    py_mod = ws / "python" / "libtpu" / "__init__.py"
    py_mod.write_text(py_mod.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    executed.clear()
    assert pc.hook_all(ws, check_only=True, use_cache=True) == 0
    assert not any(c[:2] == ["cargo", "clippy"] for c in executed)
    assert any(c[0] == "pytest" for c in executed)

    # 3. `use_cache=False` (`--no-cache`) forces full execution (including without `Cargo.lock`)
    (ws / "Cargo.lock").unlink()
    executed.clear()
    assert pc.hook_all(ws, check_only=False, use_cache=False) == 0
    assert any(c[:2] == ["cargo", "clippy"] for c in executed)

    # 4. Missing `py_coverage.json` after pytest run + zero doc items + shield drift / <100% failure
    def fake_no_py_json(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> object:
        """Skips creating `py_coverage.json` while writing empty rustdoc + `<100%` Rust coverage.

        Args:
            cmd: Command vector.
            cwd: Working directory.
            env: Optional environment override.

        Returns:
            Dummy object.
        """
        _ = (cwd, env)
        if "llvm-cov" in cmd and "--output-path" in cmd:
            out_p = Path(cmd[cmd.index("--output-path") + 1])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                '{"data":[{"totals":{"lines":{"count":20,"covered":18,"percent":90.0},'
                '"functions":{"percent":100.0},"branches":{"count":4,"percent":100.0}}}]}',
                encoding="utf-8",
            )
        return object()

    (ws / "target" / "llvm-cov" / "py_coverage.json").unlink()
    for jf in (ws / "target" / "doc").glob("*.json"):
        jf.unlink()
    monkeypatch.setattr(pc, "run_command", fake_no_py_json)
    monkeypatch.setattr(pc, "calculate_python_doc_coverage", lambda *_a, **_kw: (0, 0))
    monkeypatch.setattr(pc, "calculate_cpp_doc_coverage", lambda *_a, **_kw: (0, 0))
    assert pc.hook_all(ws, check_only=False, use_cache=False) == 1

    # Shield drift failure under `check_only=True` when coverage is 100%
    (ws / "README.md").write_text("# Outdated README without shields\n", encoding="utf-8")
    monkeypatch.setattr(pc, "run_command", fake_pipeline_run)
    assert pc.hook_all(ws, check_only=True, use_cache=False) == 1

    # Individual stage failures inside `hook_all`: AST invariant, benchmarks, ABI, proto-sync
    monkeypatch.setattr(pc, "hook_proto_sync", lambda *_a, **_kw: 1)
    assert pc.hook_all(ws, check_only=False, use_cache=False) == 1

    monkeypatch.setattr(pc, "hook_abi", lambda *_a, **_kw: 1)
    assert pc.hook_all(ws, check_only=False, use_cache=False) == 1

    monkeypatch.setattr(pc, "hook_benchmarks", lambda *_a, **_kw: 1)
    assert pc.hook_all(ws, check_only=False, use_cache=False) == 1

    (ws / "crates" / "libtpu-core" / "src" / "bad.rs").write_text(
        "fn no_doc() {}\n", encoding="utf-8"
    )
    assert pc.hook_all(ws, check_only=False, use_cache=False) == 1


def test_find_prost_out_dir_shared_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `find_prost_out_dir` fallback to `shared-cargo-target/global-target`.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    fake_parent = tmp_path / "repos"
    fake_repo = fake_parent / "libtpu-rs"
    fake_repo.mkdir(parents=True)
    shared_out = (
        fake_parent
        / "shared-cargo-target"
        / "global-target"
        / "debug"
        / "build"
        / "libtpu-core-abc"
        / "out"
    )
    shared_out.mkdir(parents=True)
    (shared_out / "generated_proto_traits.rs").write_text("// traits\n", encoding="utf-8")

    monkeypatch.setattr(pc, "get_repo_root", lambda: fake_repo)
    with patch.dict("os.environ", {"CARGO_TARGET_DIR": str(tmp_path / "empty_env_target")}):
        assert pc.find_prost_out_dir(fake_repo) == shared_out
