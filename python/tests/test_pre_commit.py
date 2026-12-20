"""Unit tests for the `scripts/pre_commit.py` pipeline and shield updater."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import pytest

import scripts.pre_commit as pc

NL = chr(10)


def test_pre_commit_helpers_and_badges(tmp_path: Path) -> None:
    """Tests helper functions, badge formatting, and XML inspection in `scripts/pre_commit.py`.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    root = pc.get_repo_root()
    assert (root / "Cargo.toml").exists()

    env = pc.get_augmented_env()
    assert "PATH" in env
    assert "GIT_INDEX_FILE" not in env

    with patch.dict("os.environ", {"PATH": "", "CARGO_TARGET_DIR": ""}):
        env2 = pc.get_augmented_env()
        assert "PATH" in env2
        assert env2["CARGO_TARGET_DIR"] == str(root / "target")
        assert pc.resolve_cargo_target_dir(root) == root / "target"

    custom_tgt = tmp_path / "custom_cargo_target"
    with patch.dict("os.environ", {"CARGO_TARGET_DIR": str(custom_tgt)}):
        env3 = pc.get_augmented_env()
        assert env3["CARGO_TARGET_DIR"] == str(custom_tgt)
        assert pc.resolve_cargo_target_dir(root) == custom_tgt
        assert pc.resolve_cargo_target_dir(tmp_path) == tmp_path / "target"

    cpp_files = pc.get_cpp_files(root)
    assert "cpp/src/libtpu.h" in cpp_files
    assert "cpp/src/libtpu.hpp" in cpp_files
    assert "cpp/src/libtpu.cpp" in cpp_files

    assert pc.get_python_targets(root) == ["python/", "scripts/", "examples/"]
    assert pc.get_python_targets(tmp_path) == ["python/"]

    assert pc.get_badge_color(100.0) == "brightgreen"
    assert pc.get_badge_color(92.0) == "green"
    assert pc.get_badge_color(85.0) == "yellowgreen"
    assert pc.get_badge_color(75.0) == "yellow"
    assert pc.get_badge_color(65.0) == "orange"
    assert pc.get_badge_color(40.0) == "red"

    assert pc.format_pct(100.0) == "100%"
    assert pc.format_pct(90.0) == "90%"
    assert pc.format_pct(94.56) == "94.6%"

    assert not pc._has_xml_text_or_children(None)
    empty_el = ET.fromstring("<briefdescription>   </briefdescription>")
    assert not pc._has_xml_text_or_children(empty_el)
    text_el = ET.fromstring("<briefdescription>Doc text</briefdescription>")
    assert pc._has_xml_text_or_children(text_el)
    child_el = ET.fromstring("<briefdescription><para>Doc</para></briefdescription>")
    assert pc._has_xml_text_or_children(child_el)

    res = pc.run_command(["python3", "-c", "print('ok')"], cwd=tmp_path, capture_output=True)
    assert res.stdout.strip() == "ok"

    res_unres = pc.run_command(
        [str(Path(sys.executable)), "-c", "print('direct')"],
        cwd=tmp_path,
        env={"PATH": ""},
        capture_output=True,
    )
    assert res_unres.stdout.strip() == "direct"


def test_update_readme_shields_variants(tmp_path: Path) -> None:
    """Tests `update_readme_shields` across missing, partial, and up-to-date `README.md` files.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    assert pc.update_readme_shields(tmp_path, 100.0, 100.0, check_only=True)
    assert not (tmp_path / "README.md").exists()

    assert pc.update_readme_shields(tmp_path, 100.0, 100.0, check_only=False)
    content = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "% doc coverage" in content
    assert "% test coverage" in content

    assert not pc.update_readme_shields(tmp_path, 100.0, 100.0, check_only=False)
    assert pc.update_readme_shields(tmp_path, 85.5, 92.0, check_only=True)

    no_h1 = tmp_path / "no_h1"
    no_h1.mkdir()
    (no_h1 / "README.md").write_text(f"Plain text without heading{NL}", encoding="utf-8")
    assert pc.update_readme_shields(no_h1, 100.0, 100.0)
    assert "% doc coverage" in (no_h1 / "README.md").read_text(encoding="utf-8")

    only_doc = tmp_path / "only_doc"
    only_doc.mkdir()
    (only_doc / "README.md").write_text(
        f"# Title{NL}{NL}[![% doc coverage](https://img.shields.io/badge/doc-90%25-green.svg)](#){NL}",
        encoding="utf-8",
    )
    assert pc.update_readme_shields(only_doc, 100.0, 100.0)
    text_only_doc = (only_doc / "README.md").read_text(encoding="utf-8")
    assert "% doc coverage" in text_only_doc
    assert "% test coverage" in text_only_doc

    only_test = tmp_path / "only_test"
    only_test.mkdir()
    (only_test / "README.md").write_text(
        f"# Title{NL}{NL}[![% test coverage](https://img.shields.io/badge/test-90%25-green.svg)](#){NL}",
        encoding="utf-8",
    )
    assert pc.update_readme_shields(only_test, 100.0, 100.0)
    text_only_test = (only_test / "README.md").read_text(encoding="utf-8")
    assert "% doc coverage" in text_only_test
    assert "% test coverage" in text_only_test

    with_ci_shields = tmp_path / "with_ci_shields"
    with_ci_shields.mkdir()
    ci_badge = "[![CI & Pre-commit Quality Gates](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/ci.yml)"
    rel_badge = "[![Release Binaries & Python Wheels](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/release.yml/badge.svg)](https://github.com/SamuelMarks/libtpu-rs/actions/workflows/release.yml)"
    lic_badge = "[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)"
    (with_ci_shields / "README.md").write_text(
        f"# `libtpu-rs`{NL}{NL}{lic_badge}{NL}{ci_badge}{NL}{rel_badge}{NL}"
        f"[![% doc coverage](https://img.shields.io/badge/doc%20coverage-95%25-green.svg)](#verification--quality-gates){NL}"
        f"[![% test coverage](https://img.shields.io/badge/test%20coverage-95%25-green.svg)](#verification--quality-gates){NL}",
        encoding="utf-8",
    )
    assert pc.update_readme_shields(with_ci_shields, 100.0, 100.0)
    updated_with_ci = (with_ci_shields / "README.md").read_text(encoding="utf-8")
    assert f"{lic_badge}{NL}{ci_badge}{NL}{rel_badge}" in updated_with_ci
    assert "doc%20coverage-100%25-brightgreen.svg" in updated_with_ci
    assert "test%20coverage-100%25-brightgreen.svg" in updated_with_ci


def test_coverage_calculators(tmp_path: Path) -> None:
    """Tests Rust, Python, and C++ documentation and test coverage calculators.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    doc_dir = tmp_path / "target" / "doc"
    doc_dir.mkdir(parents=True)
    (doc_dir / "sample.json").write_text(
        json.dumps(
            {
                "src/lib.rs": {"total": 10, "with_docs": 10},
                "ignored": "not-a-dict",
            }
        ),
        encoding="utf-8",
    )
    rs_docs, rs_total = pc.calculate_rust_doc_coverage(tmp_path, force_run=False)
    assert (rs_docs, rs_total) == (10, 10)

    def fake_rustdoc(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
        """Writes synthetic rustdoc JSON output for testing.

        Args:
            cmd: Command list.
            cwd: Working directory.
            env: Environment dictionary.
        """
        _ = (cmd, env)
        (cwd / "target" / "doc" / "gen.json").write_text(
            json.dumps({"src/lib.rs": {"total": 5, "with_docs": 5}}),
            encoding="utf-8",
        )

    with patch.object(pc, "run_command", side_effect=fake_rustdoc):
        rs_docs2, rs_total2 = pc.calculate_rust_doc_coverage(tmp_path, force_run=True)
        assert (rs_docs2, rs_total2) == (5, 5)

    rs_crate = tmp_path / "crates" / "demo" / "src"
    rs_crate.mkdir(parents=True)
    (rs_crate / "lib.rs").write_text(
        f"/// Docs.{NL}/// # Arguments{NL}/// * `x` - X value.{NL}"
        f"pub fn documented(&self, x: (i32, i32), y: i32, (a, b): (u8, u8)) {{}}{NL}"
        f"/// Docs.{NL}pub fn no_args() {{}}{NL}"
        f"impl Trait for Demo {{{NL}    fn tr(&self, z: i32) {{ if z > 0 {{}} }}{NL}}}{NL}"
        f"/// Malformed.{NL}pub fn missing_paren{NL}",
        encoding="utf-8",
    )
    assert pc.calculate_rust_arg_doc_coverage(tmp_path) == (1, 2)

    py_pkg = tmp_path / "python" / "libtpu"
    py_pkg.mkdir(parents=True)
    (py_pkg / "mod.py").write_text(
        f'"""Module doc."""{NL}{NL}'
        f'class Cls:{NL}    """Class doc."""{NL}'
        f"    def m(self, a: int, *var: int, **kw: int) -> None:{NL}"
        f'        """Method.{NL}{NL}        Args:{NL}'
        f"            a: A.{NL}            *var: V.{NL}"
        f'            **kw: K.{NL}        """{NL}'
        f"        return None{NL}{NL}"
        f'def fn(b: int) -> None:{NL}    """Fn doc."""{NL}',
        encoding="utf-8",
    )
    py_tests_dir = tmp_path / "python" / "tests"
    py_tests_dir.mkdir(parents=True)
    (py_tests_dir / "test_sample.py").write_text(
        f'"""Sample test doc."""{NL}def test_ok() -> None:{NL}    """Ok."""{NL}    assert True{NL}',
        encoding="utf-8",
    )
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "helper.py").write_text(
        f"class UndocCls:{NL}    pass{NL}{NL}def undoc() -> None:{NL}    pass{NL}",
        encoding="utf-8",
    )
    py_docs, py_total = pc.calculate_python_doc_coverage(tmp_path)
    assert (py_docs, py_total) == (9, 13)

    xml_dir = tmp_path / "cpp" / "build" / "doxygen" / "xml"
    xml_dir.mkdir(parents=True)
    (xml_dir / "index.xml").write_text("<doxygenindex/>", encoding="utf-8")
    (xml_dir / "struct_foo.xml").write_text(
        """<doxygen>
        <compounddef kind="struct">
            <briefdescription><para>Struct doc</para></briefdescription>
            <detaileddescription></detaileddescription>
            <sectiondef>
                <memberdef kind="function">
                    <briefdescription><para>Fn doc</para></briefdescription>
                    <detaileddescription>
                        <para><parameterlist kind="param"><parameteritem>
                            <parameternamelist><parametername>x</parametername></parameternamelist>
                        </parameteritem></parameterlist></para>
                    </detaileddescription>
                    <param><declname>x</declname></param>
                    <param><declname>y</declname></param>
                    <param><type>void</type></param>
                </memberdef>
                <memberdef kind="friend">
                    <briefdescription></briefdescription>
                    <detaileddescription></detaileddescription>
                </memberdef>
                <memberdef kind="variable">
                    <briefdescription></briefdescription>
                    <detaileddescription></detaileddescription>
                </memberdef>
            </sectiondef>
        </compounddef>
        <compounddef kind="struct">
            <briefdescription></briefdescription>
            <detaileddescription></detaileddescription>
        </compounddef>
        <compounddef kind="dir">
            <briefdescription></briefdescription>
        </compounddef>
        </doxygen>""",
        encoding="utf-8",
    )
    cpp_docs, cpp_total = pc.calculate_cpp_doc_coverage(tmp_path, force_run=False)
    assert (cpp_docs, cpp_total) == (3, 6)

    with patch.object(pc, "run_command"):
        cpp_docs2, cpp_total2 = pc.calculate_cpp_doc_coverage(tmp_path, force_run=True)
        assert (cpp_docs2, cpp_total2) == (3, 6)

    empty_root = tmp_path / "empty"
    (empty_root / "python" / "libtpu").mkdir(parents=True)
    with patch.object(pc, "run_command"):
        assert pc.calculate_doc_coverage(empty_root, force_run=False) == 100.0

    with (
        patch.object(pc, "calculate_rust_doc_coverage", return_value=(10, 10)),
        patch.object(pc, "calculate_python_doc_coverage", return_value=(5, 5)),
        patch.object(pc, "calculate_cpp_doc_coverage", return_value=(5, 5)),
    ):
        assert pc.calculate_doc_coverage(tmp_path, force_run=False) == 100.0

    cov_dir = tmp_path / "target" / "llvm-cov"
    cov_dir.mkdir(parents=True)
    (cov_dir / "coverage.json").write_text(
        json.dumps(
            {
                "data": [
                    {
                        "totals": {
                            "lines": {"count": 100, "covered": 100, "percent": 100.0},
                            "functions": {"count": 20, "covered": 20, "percent": 100.0},
                            "branches": {"count": 10, "covered": 10, "percent": 100.0},
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (cov_dir / "py_coverage.json").write_text(
        json.dumps(
            {
                "totals": {
                    "num_statements": 10,
                    "covered_lines": 10,
                    "num_branches": 4,
                    "covered_branches": 4,
                    "percent_covered": 100.0,
                },
                "files": {
                    "python/libtpu/mod.py": {"executed_lines": list(range(1, 25))},
                    "python/libtpu/missing.py": {"executed_lines": []},
                    "scripts/helper.py": {"executed_lines": []},
                },
            }
        ),
        encoding="utf-8",
    )
    assert pc.calculate_test_coverage(tmp_path, force_run=False) < 100.0
    (cov_dir / "py_coverage.json").write_text(
        json.dumps({"totals": {"percent_covered": 100.0}}),
        encoding="utf-8",
    )
    assert pc.calculate_test_coverage(tmp_path, force_run=False) == 100.0

    def fake_cov_run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
        """Writes synthetic llvm-cov JSON output for testing.

        Args:
            cmd: Command list.
            cwd: Working directory.
            env: Environment dictionary.
        """
        _ = env
        if "llvm-cov" in cmd:
            (cwd / "target" / "llvm-cov" / "coverage.json").write_text(
                json.dumps(
                    {
                        "data": [
                            {
                                "totals": {
                                    "lines": {
                                        "count": 100,
                                        "covered": 100,
                                        "percent": 100.0,
                                    },
                                    "functions": {
                                        "count": 20,
                                        "covered": 20,
                                        "percent": 100.0,
                                    },
                                    "branches": {
                                        "count": 0,
                                        "covered": 0,
                                        "percent": 0.0,
                                    },
                                }
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

    (cov_dir / "py_coverage.json").unlink()
    with patch.object(pc, "run_command", side_effect=fake_cov_run):
        assert pc.calculate_test_coverage(tmp_path, force_run=True) == 100.0

    cpp_build = tmp_path / "cpp" / "build"
    cpp_build.mkdir(parents=True, exist_ok=True)
    test_bin = cpp_build / "test_libtpu"
    test_bin.write_text("bin", encoding="utf-8")

    def fake_cpp_cov(
        cmd: list[str],
        cwd: Path,
        env: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Simulates ctest, llvm-profdata, and llvm-cov export.

        Args:
            cmd: Command list.
            cwd: Working directory.
            env: Environment dictionary.
            capture_output: Whether stdout is captured.

        Returns:
            CompletedProcess with synthetic llvm-cov JSON.
        """
        _ = (cwd, env, capture_output)
        out = json.dumps(
            {
                "data": [
                    {
                        "totals": {
                            "lines": {"count": 50, "covered": 50, "percent": 100.0},
                            "functions": {"count": 10, "covered": 10, "percent": 100.0},
                            "branches": {"count": 8, "covered": 8, "percent": 100.0},
                        }
                    }
                ]
            }
        )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=out, stderr="")

    (cpp_build / "test_libtpu_999.profraw").write_text("stale", encoding="utf-8")
    with patch.object(pc, "run_command", side_effect=fake_cpp_cov):
        assert pc.calculate_cpp_test_coverage(tmp_path, force_run=True) == 100.0
    (cpp_build / "test_libtpu_c11").write_text("bin_c11", encoding="utf-8")
    (cpp_build / "test_libtpu.profraw").write_text("prof", encoding="utf-8")
    with (
        patch.object(pc, "run_command", side_effect=fake_cpp_cov),
        patch("shutil.which", return_value=None),
    ):
        assert pc.calculate_cpp_test_coverage(tmp_path, force_run=True) == 100.0

    (cov_dir / "cpp_coverage.json").write_text(
        json.dumps(
            {
                "data": [
                    {
                        "totals": {
                            "lines": {"count": 50, "covered": 50, "percent": 100.0},
                            "functions": {"count": 10, "covered": 10, "percent": 100.0},
                            "branches": {"count": 0, "covered": 0, "percent": 0.0},
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert pc.calculate_cpp_test_coverage(tmp_path, force_run=False) == 100.0

    (cov_dir / "cpp_coverage.json").write_text(
        json.dumps(
            {
                "data": [
                    {
                        "totals": {
                            "lines": {"count": 50, "covered": 45, "percent": 90.0},
                            "functions": {"count": 10, "covered": 8, "percent": 80.0},
                            "branches": {"count": 8, "covered": 6, "percent": 75.0},
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert pc.calculate_cpp_test_coverage(tmp_path, force_run=False) == 75.0


def test_hooks_and_cli_dispatch(tmp_path: Path) -> None:
    """Tests stage hooks (`fmt`, `build`, `clippy`, `test`, `shields`, `all`) and `main`.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    (tmp_path / "cpp" / "src").mkdir(parents=True)
    (tmp_path / "cpp" / "src" / "sample.cpp").write_text(
        f"/** @file sample.cpp */{NL}int x = 0;{NL}", encoding="utf-8"
    )

    with patch.object(pc, "run_command") as mock_run:
        assert pc.hook_fmt(tmp_path, check_only=False) == 0
        assert mock_run.call_count == 6
        called_cmds = [call.args[0] for call in mock_run.call_args_list]
        assert ["cargo", "fmt", "--all", "--", "--check"] in called_cmds
        assert pc.hook_fmt(tmp_path, check_only=True) == 0
        assert mock_run.call_count == 9

    with patch.object(pc, "run_command") as mock_run_no_cpp:
        empty_ws = tmp_path / "no_cpp"
        empty_ws.mkdir()
        assert pc.hook_fmt(empty_ws, check_only=True) == 0
        assert mock_run_no_cpp.call_count == 2
        assert pc.hook_fmt(empty_ws, check_only=False) == 0
        assert mock_run_no_cpp.call_count == 6

    with patch.object(pc, "run_command") as mock_build:
        assert pc.hook_build(tmp_path) == 0
        assert mock_build.call_count == 3
        build_cmds = [call.args[0] for call in mock_build.call_args_list]
        assert ["cargo", "build", "--workspace", "--all-targets"] in build_cmds

    with patch.object(pc, "run_command") as mock_lint:
        assert pc.hook_clippy(tmp_path) == 0
        assert mock_lint.call_count == 5
        lint_cmds = [call.args[0] for call in mock_lint.call_args_list]
        assert [
            "cargo",
            "clippy",
            "--workspace",
            "--all-targets",
            "--all-features",
            "--",
            "-D",
            "warnings",
        ] in lint_cmds
        assert (tmp_path / "cpp" / "build" / "doxygen").is_dir()

    stubbed_pkg = tmp_path / "python" / "libtpu"
    stubbed_pkg.mkdir(parents=True, exist_ok=True)
    (stubbed_pkg / "shadowed.py").write_text('"""Doc."""\nx: int = 1\n', encoding="utf-8")
    (stubbed_pkg / "shadowed.pyi").write_text('"""Stub."""\nx: int\n', encoding="utf-8")
    (stubbed_pkg / "unshadowed.py").write_text('"""Doc."""\ny: int = 2\n', encoding="utf-8")
    with patch.object(pc, "run_command") as mock_lint_shadowed:
        assert pc.hook_clippy(tmp_path) == 0
        assert mock_lint_shadowed.call_count == 6
        assert ["mypy", "--strict", "python/libtpu/shadowed.py"] in [
            call.args[0] for call in mock_lint_shadowed.call_args_list
        ]

    with patch.object(pc, "run_command") as mock_test:
        assert pc.hook_test(tmp_path) == 0
        assert mock_test.call_count == 5

    (tmp_path / "cpp" / "build" / "CMakeCache.txt").write_text("", encoding="utf-8")
    stale_prof = tmp_path / "cpp" / "build" / "test_libtpu_stale.profraw"
    stale_prof.write_text("", encoding="utf-8")
    with patch.object(pc, "run_command") as mock_test_existing:
        assert pc.hook_test(tmp_path) == 0
        assert mock_test_existing.call_count == 4
        assert not stale_prof.exists()

    (tmp_path / "README.md").write_text(
        f"# Title{NL}{NL}"
        f"[![% doc coverage](https://img.shields.io/badge/doc%20coverage-100%25-brightgreen.svg)](#verification--quality-gates){NL}"
        f"[![% test coverage](https://img.shields.io/badge/test%20coverage-100%25-brightgreen.svg)](#verification--quality-gates){NL}",
        encoding="utf-8",
    )
    with (
        patch.object(pc, "calculate_doc_coverage", return_value=100.0),
        patch.object(pc, "calculate_test_coverage", return_value=100.0),
    ):
        assert pc.hook_shields(tmp_path, check_only=True, force_run=False) == 0

    with (
        patch.object(pc, "calculate_doc_coverage", return_value=95.0),
        patch.object(pc, "calculate_test_coverage", return_value=100.0),
    ):
        assert pc.hook_shields(tmp_path, check_only=False, force_run=False) == 1

    (tmp_path / "README.md").write_text(f"# Outdated{NL}", encoding="utf-8")
    with (
        patch.object(pc, "calculate_doc_coverage", return_value=100.0),
        patch.object(pc, "calculate_test_coverage", return_value=100.0),
    ):
        assert pc.hook_shields(tmp_path, check_only=True, force_run=False) == 1

    with (
        patch.object(pc, "hook_fmt", return_value=0),
        patch.object(pc, "hook_build", return_value=0),
        patch.object(pc, "hook_clippy", return_value=0),
        patch.object(pc, "hook_abi", return_value=0),
        patch.object(pc, "hook_proto_sync", return_value=0),
        patch.object(pc, "hook_test", return_value=0),
        patch.object(pc, "hook_shields", return_value=0),
    ):
        assert pc.hook_all(tmp_path) == 0

    with (
        patch.object(pc, "hook_fmt", return_value=0),
        patch.object(pc, "hook_build", return_value=2),
    ):
        assert pc.hook_all(tmp_path) == 2

    with (
        patch.object(pc, "hook_fmt", return_value=0),
        patch.object(pc, "hook_cargo_fmt", return_value=0),
        patch.object(pc, "hook_ruff_format", return_value=0),
        patch.object(pc, "hook_clang_format", return_value=0),
        patch.object(pc, "hook_build", return_value=0),
        patch.object(pc, "hook_clippy", return_value=0),
        patch.object(pc, "hook_abi", return_value=0),
        patch.object(pc, "hook_proto_sync", return_value=0),
        patch.object(pc, "hook_test", return_value=0),
        patch.object(pc, "hook_shields", return_value=0),
        patch.object(pc, "hook_all", return_value=0),
    ):
        assert pc.main(["fmt", "--check"]) == 0
        assert pc.main(["cargo-fmt", "--check"]) == 0
        assert pc.main(["ruff-format", "--check"]) == 0
        assert pc.main(["clang-format", "--check"]) == 0
        assert pc.main(["build"]) == 0
        assert pc.main(["clippy"]) == 0
        assert pc.main(["lint"]) == 0
        assert pc.main(["abi"]) == 0
        assert pc.main(["proto-sync"]) == 0
        assert pc.main(["benchmarks"]) == 0
        assert pc.main(["test"]) == 0
        assert pc.main(["shields"]) == 0
        assert pc.main(["all"]) == 0

    def raise_called_process_error(repo_root: Path, check_only: bool = False) -> int:
        """Raises `subprocess.CalledProcessError` for testing error handling in `main`.

        Args:
            repo_root: Repository root path.
            check_only: Check-only flag.

        Returns:
            Never returns; always raises `CalledProcessError`.
        """
        _ = (repo_root, check_only)
        raise subprocess.CalledProcessError(returncode=3, cmd=["cargo", "fmt"])

    with patch.object(pc, "hook_fmt", side_effect=raise_called_process_error):
        assert pc.main(["fmt"]) == 3

    import runpy

    import pytest

    with (
        patch.object(sys, "argv", ["pre_commit.py", "--help"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        runpy.run_path(str(Path(pc.__file__)), run_name="__main__")
    assert exc_info.value.code == 0


def test_abi_compatibility_hook(tmp_path: Path) -> None:
    """Tests `hook_abi` and Google `libtpu` binary ABI compatibility verifiers.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    import ctypes

    real_root = pc.get_repo_root()
    assert pc.verify_rust_and_c_abi_sources(real_root) == []
    real_cdylib = pc.resolve_compiled_cdylib(real_root)
    assert real_cdylib is not None
    with patch.dict("os.environ", {"CARGO_TARGET_DIR": str(real_cdylib.parent.parent)}):
        assert pc.resolve_compiled_cdylib(real_root) is not None
    assert pc.verify_binary_vtable_abi(real_cdylib) == []
    assert pc.hook_abi(real_root, check_only=True) == 0
    abi_json = tmp_path / "e1_abi_parity.json"
    assert pc.hook_abi(real_root, check_only=True, json_out=abi_json) == 0
    assert json.loads(abi_json.read_text(encoding="utf-8"))["status"] == "PASS"

    # Test resolve_compiled_cdylib when no library exists vs when one exists
    assert pc.resolve_compiled_cdylib(tmp_path) is None
    fake_lib = tmp_path / "target" / "debug" / "libtpu.dylib"
    fake_lib.parent.mkdir(parents=True, exist_ok=True)
    fake_lib.write_text("stub", encoding="utf-8")
    assert pc.resolve_compiled_cdylib(tmp_path) == fake_lib

    # Test verify_rust_and_c_abi_sources failure branches
    assert pc.verify_rust_and_c_abi_sources(tmp_path) == [
        "Missing crates/libtpu-c-api/src or cpp/src/libtpu.h"
    ]
    c_src = tmp_path / "crates" / "libtpu-c-api" / "src"
    c_src.mkdir(parents=True, exist_ok=True)
    (c_src / "lib.rs").write_text(
        "// empty .unwrap()\n"
        "#[cfg_attr(coverage_nightly, coverage(" + "off))]\n"
        "pub enum ExtraError { A }\n"
        "pub struct ExtraStructError;\n",
        encoding="utf-8",
    )
    (c_src / "handles.rs").write_text("pub struct PJRT_Error;\n", encoding="utf-8")
    h_dir = tmp_path / "cpp" / "src"
    h_dir.mkdir(parents=True, exist_ok=True)
    (h_dir / "libtpu.h").write_text("/* empty */", encoding="utf-8")
    py_init = tmp_path / "python" / "libtpu"
    py_init.mkdir(parents=True, exist_ok=True)
    (py_init / "__init__.py").write_text("# empty", encoding="utf-8")
    assert pc.verify_rust_and_c_abi_sources(tmp_path) != []
    core_src = tmp_path / "crates" / "libtpu-core" / "src"
    core_src.mkdir(parents=True, exist_ok=True)
    (core_src / "error.rs").write_text("pub enum BadOnlyError {}\n", encoding="utf-8")
    (tmp_path / "Cargo.toml").write_text("miette = '1.0'", encoding="utf-8")
    src_errs = pc.verify_rust_and_c_abi_sources(tmp_path)
    assert any("missing from crates/libtpu-c-api/src" in e for e in src_errs)
    assert any("missing from cpp/src/libtpu.h" in e for e in src_errs)
    assert any("size_of assertion missing" in e for e in src_errs)
    assert any("Missing Python wheel API module" in e for e in src_errs)
    assert any("Python wheel API symbol" in e for e in src_errs)
    assert any("Forbidden dependency anyhow/thiserror" in e for e in src_errs)
    assert any("LibTpuError in error.rs must derive" in e for e in src_errs)
    assert any("Forbidden .unwrap()" in e for e in src_errs)
    assert any("Secondary error enum 'ExtraError'" in e for e in src_errs)
    assert any("Secondary error struct 'ExtraStructError'" in e for e in src_errs)
    assert any("Unguarded coverage(off)" in e for e in src_errs)

    # Test hook_abi source error branch
    assert pc.hook_abi(tmp_path) == 1

    # Test hook_abi when cdylib is built on demand vs missing after build vs binary errors
    with (
        patch.object(pc, "verify_rust_and_c_abi_sources", return_value=[]),
        patch.object(pc, "resolve_compiled_cdylib", side_effect=[None, None]),
        patch.object(pc, "run_command"),
    ):
        assert pc.hook_abi(tmp_path) == 1

    with (
        patch.object(pc, "verify_rust_and_c_abi_sources", return_value=[]),
        patch.object(pc, "resolve_compiled_cdylib", return_value=real_cdylib),
        patch.object(pc, "verify_binary_vtable_abi", return_value=["bad vtable"]),
    ):
        assert pc.hook_abi(tmp_path) == 1

    # Test verify_binary_vtable_abi error branches using synthetic ctypes buffers
    class _MissingSymLib:
        """Stub CDLL missing exported symbols."""

    with patch.object(ctypes, "CDLL", return_value=_MissingSymLib()):
        errs = pc.verify_binary_vtable_abi(fake_lib)
        assert any("missing from dynamic symbol table" in e for e in errs)

    class _NullApiLib:
        """Stub CDLL returning NULL from GetPjrtApi / GetLibtpuSdkApi."""

        def __getattr__(self, _name: str) -> object:
            """Returns a callable returning 0 for any symbol lookup.

            Args:
                _name: Attribute name.

            Returns:
                Callable returning 0.
            """
            return lambda *_a: 0

    with patch.object(ctypes, "CDLL", return_value=_NullApiLib()):
        errs = pc.verify_binary_vtable_abi(fake_lib)
        assert errs == ["GetPjrtApi() or GetLibtpuSdkApi() returned NULL"]

    bad_pjrt_buf = (ctypes.c_uint64 * 143)()
    bad_pjrt_buf[0] = 999
    bad_sdk_buf = (ctypes.c_uint64 * 18)()
    bad_drv_fn_buf = (ctypes.c_uint64 * 28)()
    bad_drv_buf = (ctypes.c_uint64 * 2)(ctypes.addressof(bad_drv_fn_buf), 0)

    class _CorruptVtableLib:
        """Stub CDLL with corrupt vtable headers and NULL slots."""

        def __init__(self, drv_ret: int) -> None:
            """Initializes the corrupt vtable stub.

            Args:
                drv_ret: Value returned by `TpuDriver_Open`.
            """
            self._drv_ret = drv_ret
            for sym in pc.GOOGLE_LIBTPU_EXPORTED_SYMBOLS:
                setattr(self, sym, lambda *_a: 0)
            self.GetPjrtApi = lambda: ctypes.addressof(bad_pjrt_buf)
            self.GetLibtpuSdkApi = lambda: ctypes.addressof(bad_sdk_buf)
            self.TpuDriver_Open = lambda _w: self._drv_ret
            self.TpuDriver_Close = lambda _d: None

    with patch.object(ctypes, "CDLL", return_value=_CorruptVtableLib(0)):
        errs = pc.verify_binary_vtable_abi(fake_lib)
        assert any("PJRT_Api header/slots mismatch" in e for e in errs)
        assert any("PJRT_Extension_Base chain mismatch" in e for e in errs)
        assert any("LibtpuSdk_Api mismatch" in e for e in errs)
        assert any("TpuDriver_Open returned NULL" in e for e in errs)

    with patch.object(
        ctypes, "CDLL", return_value=_CorruptVtableLib(ctypes.addressof(bad_drv_buf))
    ):
        errs = pc.verify_binary_vtable_abi(fake_lib)
        assert any("TpuDriverFn null slots" in e for e in errs)

    # Test hook_proto_sync and 1:1 Rust <-> .proto verifiers on real repo and failure cases
    assert pc.verify_rust_to_proto_1to1(real_root) == []
    assert pc.verify_proto_to_rust_1to1(real_root) == []
    assert pc.hook_proto_sync(real_root, check_only=True) == 0

    assert pc.verify_rust_to_proto_1to1(tmp_path) == [
        "Missing docs/reverse_engineering/protos or crates/libtpu-core/src/proto"
    ]
    assert pc.verify_proto_to_rust_1to1(tmp_path) == [
        "Missing docs/reverse_engineering/protos or crates/libtpu-core/src/proto"
    ]
    assert pc.hook_proto_sync(tmp_path) == 1

    p_dir = tmp_path / "docs" / "reverse_engineering" / "protos"
    r_dir = tmp_path / "crates" / "libtpu-core" / "src" / "proto"
    p_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)
    (p_dir / "sample.proto").write_text(
        "// Sample schema\n\n"
        'syntax = "proto3";\n'
        "message NoPkgMsg {\n"
        "  int32 a = 1;\n"
        "  int32 b = 2;\n"
        "}\n"
        "package demo;\n"
        "message EmptyMsg {}\n"
        "enum DemoEnum { ZERO = 0; }\n"
        "message DemoMsg {\n"
        "  int32 x = 1;\n"
        "  int32 omitted_in_rust = 2;\n"
        "}\n",
        encoding="utf-8",
    )
    (r_dir / "sample.rs").write_text(
        "#[derive(Clone, Message)]\n"
        "pub struct ManualBad { pub x: i32 }\n"
        "pub struct HandWrittenProto { pub y: i32 }\n"
        "pub enum HandWrittenEnumProto { Zero = 0 }\n",
        encoding="utf-8",
    )
    (tmp_path / "crates" / "libtpu-core" / "build.rs").write_text(
        "const SYNTHETIC_DEPENDENCY_PROTOS: usize = 0;\n", encoding="utf-8"
    )
    (r_dir / "descriptor.rs").write_text("// no out_dir\n", encoding="utf-8")

    # Without target/debug/build/libtpu-core-*/out -> reports missing OUT_DIR + manual derive
    no_out_r2p = pc.verify_rust_to_proto_1to1(tmp_path)
    no_out_p2r = pc.verify_proto_to_rust_1to1(tmp_path)
    assert any("Forbidden manual #[derive" in e for e in no_out_r2p)
    assert any("Missing prost-build OUT_DIR" in e for e in no_out_r2p)
    assert any("Missing prost-build OUT_DIR" in e for e in no_out_p2r)
    assert any("Forbidden inline SYNTHETIC_DEPENDENCY_PROTOS" in e for e in no_out_p2r)
    assert any("prost-build output in OUT_DIR is not included" in e for e in no_out_p2r)

    # Populate synthetic OUT_DIR to test unregistered, enum mismatch, and tag drift
    out_dir = tmp_path / "target" / "debug" / "build" / "libtpu-core-abc" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "generated_proto_include.rs").write_text("// skipped\n", encoding="utf-8")
    (out_dir / "generated_proto_traits.rs").write_text(
        "pub const ALL_GENERATED_PROTO_BIJECTION: &[(&str, &str)] = &[\n"
        '    ("demo.NonExistent", "generated_prost_schemas::demo::MissingTargetProto"),\n'
        '    ("demo.DemoMsg", "generated_prost_schemas::demo::DemoMsgProto"),\n'
        "];\n",
        encoding="utf-8",
    )
    (out_dir / "demo.rs").write_text(
        "#[derive(Clone, ::prost::Message)]\n"
        "pub struct UnregisteredProto {\n"
        '    #[prost(int32, tag = "1")]\n'
        "    pub x: i32,\n"
        "}\n"
        "#[derive(Clone, ::prost::Message)]\n"
        "pub struct MissingTargetProto {\n"
        '    #[prost(int32, tag = "1")]\n'
        "    pub x: i32,\n"
        "}\n"
        "#[derive(Clone, ::prost::Message)]\n"
        "pub struct DemoMsgProto {\n"
        '    #[prost(int32, tag = "1")]\n'
        "    pub x: i32,\n"
        '    #[prost(int32, tag = "99")]\n'
        "    pub extra: i32,\n"
        '    #[prost(oneof = "DemoOneof", tags = "50, bad")]\n'
        "    pub oneof_field: Option<i32>,\n"
        "    #[prost(skip)]\n"
        "    pub skipped: i32,\n"
        "}\n",
        encoding="utf-8",
    )
    r2p_errs = pc.verify_rust_to_proto_1to1(tmp_path)
    p2r_errs = pc.verify_proto_to_rust_1to1(tmp_path)
    assert any("Unregistered prost::Message struct(s)" in e for e in r2p_errs)
    assert any("Protobuf enum count mismatch" in e for e in r2p_errs)
    assert any("targets missing .proto message" in e for e in r2p_errs)
    assert any("has extra field tags [50, 99]" in e for e in r2p_errs)
    assert any(".proto message(s) missing corresponding Rust struct" in e for e in p2r_errs)
    assert any("omitted from Rust struct DemoMsgProto" in e for e in p2r_errs)
    with patch.dict("os.environ", {"CARGO_TARGET_DIR": str(tmp_path / "target")}):
        assert pc.find_prost_out_dir(pc.get_repo_root()) is not None
    with patch.dict("os.environ", {"CARGO_TARGET_DIR": ""}):
        assert pc.find_prost_out_dir(pc.get_repo_root()) is not None


def test_github_actions_workflows_present_and_complete() -> None:
    """Verifies `.github/workflows/ci.yml` and `release.yml` exist and cover all hooks."""
    root = pc.get_repo_root()
    ci_path = root / ".github" / "workflows" / "ci.yml"
    release_path = root / ".github" / "workflows" / "release.yml"
    assert ci_path.exists()
    assert release_path.exists()

    ci_text = ci_path.read_text(encoding="utf-8")
    for stage in ("fmt", "build", "clippy", "test", "all"):
        assert f"scripts/pre_commit.py {stage}" in ci_text
    assert "pre-commit run --all-files" in ci_text

    release_text = release_path.read_text(encoding="utf-8")
    assert '"v*"' in release_text
    assert ".whl" in release_text
    for target in (
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
    ):
        assert target in release_text
    assert "x86_64-apple-darwin" not in release_text

    readme_text = (root / "README.md").read_text(encoding="utf-8")
    assert "actions/workflows/ci.yml/badge.svg" in readme_text
    assert "actions/workflows/release.yml/badge.svg" in readme_text

    pre_commit_cfg = (root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "id: cargo-fmt" in pre_commit_cfg
    assert "id: ruff-format" in pre_commit_cfg
    assert "id: clang-format" in pre_commit_cfg
    assert "clang-format --style=LLVM" in pre_commit_cfg


def _build_synthetic_elf64() -> bytes:
    """Constructs a minimal valid 64-bit little-endian ELF image with `.dynsym` and `.rela.dyn`.

    Returns:
        Raw ELF64 byte payload containing an exported `GetPjrtApi` function symbol and relocations.
    """
    import struct

    import scripts.re_extract as re_ext

    shstrtab = b"\x00.shstrtab\x00.dynstr\x00.dynsym\x00.rela.dyn\x00"
    dynstr = b"\x00GetPjrtApi\x00"
    sym_null = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    sym_func = struct.pack(
        "<IBBHQQ",
        1,
        (re_ext.STB_GLOBAL << 4) | re_ext.STT_FUNC,
        0,
        1,
        0x0B4F9B90,
        5,
    )
    sym_weak_empty = struct.pack(
        "<IBBHQQ",
        0,
        (re_ext.STB_WEAK << 4) | re_ext.STT_FUNC,
        0,
        1,
        0x1000,
        4,
    )
    sym_not_func = struct.pack("<IBBHQQ", 1, 0, 0, 0, 0, 0)
    dynsym = sym_null + sym_func + sym_weak_empty + sym_not_func

    rela_rel = struct.pack("<QQQ", 0x3000, re_ext.R_X86_64_RELATIVE, 0x0B4F9B90)
    rela_other = struct.pack("<QQQ", 0x3008, 1, 0)
    rela_dyn = rela_rel + rela_other

    ehdr_size = 64
    off_shstrtab = ehdr_size
    off_dynstr = off_shstrtab + len(shstrtab)
    off_dynsym = off_dynstr + len(dynstr)
    off_rela = off_dynsym + len(dynsym)
    off_shdr = off_rela + len(rela_dyn)

    sh_null = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh_shstr = struct.pack(
        "<IIQQQQIIQQ",
        1,
        re_ext.SHT_STRTAB,
        0,
        0,
        off_shstrtab,
        len(shstrtab),
        0,
        0,
        1,
        0,
    )
    sh_dynstr = struct.pack(
        "<IIQQQQIIQQ",
        11,
        re_ext.SHT_STRTAB,
        0,
        0,
        off_dynstr,
        len(dynstr),
        0,
        0,
        1,
        0,
    )
    sh_dynsym = struct.pack(
        "<IIQQQQIIQQ",
        19,
        re_ext.SHT_DYNSYM,
        0,
        0,
        off_dynsym,
        len(dynsym),
        2,
        0,
        8,
        24,
    )
    sh_rela = struct.pack(
        "<IIQQQQIIQQ",
        27,
        re_ext.SHT_RELA,
        0,
        0,
        off_rela,
        len(rela_dyn),
        0,
        0,
        8,
        24,
    )

    e_ident = (
        re_ext.ELF_MAGIC + bytes([re_ext.ELFCLASS64, re_ext.ELFDATA2LSB, 1, 0]) + (b"\x00" * 8)
    )
    ehdr_tail = struct.pack(
        "<HHIQQQIHHHHHH",
        3,
        62,
        1,
        0,
        0,
        off_shdr,
        0,
        ehdr_size,
        0,
        0,
        64,
        5,
        1,
    )
    return (
        e_ident
        + ehdr_tail
        + shstrtab
        + dynstr
        + dynsym
        + rela_dyn
        + sh_null
        + sh_shstr
        + sh_dynstr
        + sh_dynsym
        + sh_rela
    )


def test_re_extract_forensics_and_validation(tmp_path: Path) -> None:
    """Tests `scripts/re_extract.py` ELF64 parsing, wheel inspection, and manifest validation.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    import io
    import struct
    import urllib.request
    import zipfile

    import pytest

    import scripts.re_extract as re_ext

    assert re_ext.compute_sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )

    class _FakeResp(io.BytesIO):
        """Fake HTTP response context manager."""

        def __enter__(self) -> _FakeResp:
            """Enters context manager.

            Returns:
                Self.
            """
            return self

        def __exit__(self, *_args: object) -> None:
            """Exits context manager.

            Args:
                *_args: Exception arguments.
            """

    fake_pypi_json = json.dumps(
        {
            "urls": [
                {"filename": "libtpu-0.0.53.1.tar.gz", "url": "https://x/sdist", "digests": {}},
                {
                    "filename": "libtpu-0.0.53.1-cp311-manylinux_2_31_x86_64.whl",
                    "url": "https://files.pythonhosted.org/libtpu.whl",
                    "digests": {"sha256": "deadbeef"},
                },
            ]
        }
    ).encode("utf-8")
    with patch.object(
        urllib.request, "urlopen", side_effect=lambda *_a, **_kw: _FakeResp(fake_pypi_json)
    ):
        url, sha = re_ext.fetch_pypi_wheel_url("0.0.53.1", "x86_64")
        assert url == "https://files.pythonhosted.org/libtpu.whl"
        assert sha == "deadbeef"
        with pytest.raises(ValueError, match="No libtpu==0.0.53.1 wheel found"):
            re_ext.fetch_pypi_wheel_url("0.0.53.1", "s390x")

    with pytest.raises(ValueError, match="Invalid ELF header"):
        re_ext.parse_elf64_sections_and_dynsym(b"not-an-elf")

    bad_class = re_ext.ELF_MAGIC + bytes([1, 1]) + (b"\x00" * 58)
    with pytest.raises(ValueError, match="Unsupported ELF class"):
        re_ext.parse_elf64_sections_and_dynsym(bad_class)

    no_shdr = (
        re_ext.ELF_MAGIC
        + bytes([re_ext.ELFCLASS64, re_ext.ELFDATA2LSB, 1, 0])
        + (b"\x00" * 8)
        + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, 0, 0, 64, 0, 0, 64, 0, 0)
    )
    assert re_ext.parse_elf64_sections_and_dynsym(no_shdr) == ([], [])

    oob_shdr = (
        re_ext.ELF_MAGIC
        + bytes([re_ext.ELFCLASS64, re_ext.ELFDATA2LSB, 1, 0])
        + (b"\x00" * 8)
        + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, 4096, 0, 64, 0, 0, 64, 2, 99)
    )
    with pytest.raises(ValueError, match="Malformed ELF64 binary"):
        re_ext.parse_elf64_sections_and_dynsym(oob_shdr)

    elf_bytes = _build_synthetic_elf64()
    sections, symbols = re_ext.parse_elf64_sections_and_dynsym(elf_bytes)
    assert any(s.name == ".dynsym" for s in sections)
    assert len(symbols) == 1
    assert symbols[0].name == "GetPjrtApi"
    assert symbols[0].vaddr == 0x0B4F9B90

    relocs = re_ext.resolve_elf64_rela_relocations(elf_bytes)
    assert len(relocs) == 1
    assert relocs[0].offset == 0x3000
    assert relocs[0].addend == 0x0B4F9B90

    word_map = {
        0x1000: 1144,
        0x1008: 0x2000,
        0x1010: 24,
        0x1018: 116 << 32,
        0x1028: 0x0C5A0F90,
        0x2000: 32,
        0x2008: 28,
        0x2010: 0,
        0x2018: 0x0C5B0000,
    }
    vtable = re_ext.reconstruct_pjrt_and_extension_vtables(word_map, 0x1000, num_slots=1)
    assert vtable["struct_size"] == 1144
    assert vtable["minor_version"] == 116
    assert len(vtable["extensions"]) == 1  # type: ignore[arg-type]

    ioc = re_ext.decode_linux_ioctl_command(0x4020DC08)
    assert ioc == {"dir": 1, "size": 32, "type": 0xDC, "nr": 8}
    cpp_vt = re_ext.reconstruct_itanium_vtable(
        {0x5000: 0, 0x5008: 0x6000, 0x5010: 0x7000}, 0x5000, 1
    )
    assert cpp_vt["typeinfo_vaddr"] == 0x6000
    assert cpp_vt["methods"] == [0x7000]

    eh_stream = (
        struct.pack("<II", 12, 0)
        + b"\x01\x00\x01\x78\x10\x00\x00\x00"
        + struct.pack("<IIiI", 12, 12, 0x100, 64)
        + struct.pack("<I", 4)
        + b"\x01\x02\x03\x04"
        + struct.pack("<I", 0)
    )
    eh_recs = re_ext.parse_eh_frame_cfi_records(eh_stream, 0x1000)
    assert len(eh_recs) == 1
    assert eh_recs[0]["byte_len"] == 64
    assert re_ext.parse_eh_frame_cfi_records(struct.pack("<I", 0), 0) == []
    assert re_ext.parse_eh_frame_cfi_records(b"", 0) == []

    arm_stream = struct.pack(
        "<IIIII",
        0x7100001F,  # cmp x0, #0 (ignored since imm12 == 0)
        0xF101601F,  # cmp x0, #88
        0x94000010,  # bl +64
        0x97FFFFF0,  # bl -64 (negative sign-extended imm26)
        0xD65F03C0,  # ret (neither cmp nor bl)
    )
    arm_rep = re_ext.analyze_aarch64_prologue(arm_stream, 0x4000)
    assert arm_rep["expected_struct_size"] == 88
    assert arm_rep["call_targets"] == [0x4048, 0x3FCC]

    jt_bytes = struct.pack("<iii", 0x10, 0x20, -0x08)
    assert re_ext.recover_rodata_jump_table(jt_bytes, 0x2000, 3) == [0x2010, 0x2020, 0x1FF8]
    cg_edges = re_ext.build_call_graph_summary(
        [("GetPjrtApi", 0x1000, [0x2000, 0x3000])],
        {0x2000: "pjrt::CreatePjrtApi"},
    )
    assert len(cg_edges) == 2
    assert cg_edges[0]["callee_name"] == "pjrt::CreatePjrtApi"
    assert cg_edges[1]["callee_name"] == "<indirect>"

    code1 = bytes(
        [
            0x48,
            0x83,
            0x3F,
            0x28,
            0x48,
            0x8B,
            0x07,
            0x48,
            0x8B,
            0x47,
            0x10,
            0x48,
            0x89,
            0x47,
            0x18,
            0x8B,
            0x47,
            0x20,
            0x0F,
            0xB6,
            0x47,
            0x24,
            0x90,
            0xC3,
        ]
    )
    rep1 = re_ext.disassemble_x86_64_prologue(code1)
    assert rep1.expected_struct_size == 40
    assert len(rep1.field_offsets) == 5

    code2 = bytes(
        [
            0xBE,
            0x58,
            0x00,
            0x00,
            0x00,
            0xBE,
            0x60,
            0x00,
            0x00,
            0x00,
            0x48,
            0x81,
            0x3F,
            0x90,
            0x00,
            0x00,
            0x00,
            0x48,
            0x8B,
            0x87,
            0x00,
            0x4C,
            0x01,
            0x00,
            0x8B,
            0x00,
            0x0F,
            0xB6,
            0x00,
            0x00,
            0x0F,
            0x1F,
            0x00,
            0x00,
        ]
    )
    rep2 = re_ext.disassemble_x86_64_prologue(code2)
    assert rep2.expected_struct_size == 144

    pro_ver = re_ext.verify_prologue_struct_sizes_against_golden(
        [
            (7, code1, False),
            (15, arm_stream, True),
            (999, code1, False),
        ],
        {
            "pjrt_slots": [
                {"word_index": 7, "min_struct_size": 40},
                {"word_index": 15, "min_struct_size": 88},
                {"word_index": "bad_idx"},
                "ignored-non-dict",
            ]
        },
    )
    assert len(pro_ver) == 2
    assert pro_ver[0]["matches_golden"] is True
    assert pro_ver[1]["matches_golden"] is True
    assert (
        re_ext.verify_prologue_struct_sizes_against_golden(
            [(7, code1, False)], {"pjrt_slots": "bad"}
        )
        == []
    )

    long_name = ("a" * 130 + ".proto").encode("utf-8")
    # 136 in base-128 varint is [0x88, 0x01]
    proto_sec = (
        b"\x00\x0a\x02ab\x0a\x0exla_data.proto\x12\x03xla"
        b"\x0a\x09hlo.proto"
        b"\x0a\x88\x01" + long_name + b"\x12\x08xla.long"
        b"\x0a\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80"
        b"\x0a\x0dbad_pkg.proto\x12\xff"
        b"\x0a\x0ebad_pkg2.proto\x12\x7f"
        b"\x0a\x08notproto\x00"
    )
    carved = re_ext.carve_protodesc_cold(proto_sec)
    assert len(carved) == 5
    assert carved[0] == {"name": "xla_data.proto", "package": "xla"}
    assert carved[1] == {"name": "hlo.proto", "package": ""}
    assert carved[2] == {"name": long_name.decode("utf-8"), "package": "xla.long"}
    assert re_ext._read_proto_varint(b"\x80", 0) == (0, 2)

    blob = b"\x00tpu_tiles.cfg\x00TILE_8x128"
    toc = (
        struct.pack("<QQQ", 0, 0, 0)
        + struct.pack("<QQQ", 999, 0, 4)
        + struct.pack("<QQQ", 1, 15, 10)
        + struct.pack("<QQQ", 15, 15, 10)
    )
    toc_entries = re_ext.extract_filewrapper_toc(toc, blob)
    assert len(toc_entries) == 2
    assert toc_entries[0] == ("tpu_tiles.cfg", b"TILE_8x128")
    toc_40 = struct.pack("<QQQQQ", 1, 15, 10, 0, 0)
    assert re_ext.extract_filewrapper_toc(toc_40, blob) == [("tpu_tiles.cfg", b"TILE_8x128")]

    whl_path = tmp_path / "libtpu-0.0.53.1.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("libtpu/__init__.py", "# init")
        zf.writestr("libtpu/libtpu.so", elf_bytes)

    summary = re_ext.inspect_wheel_archive(whl_path)
    assert summary["wheel"] == "libtpu-0.0.53.1.whl"
    assert "libtpu/libtpu.so" in summary["binaries"]  # type: ignore[operator]

    real_root = pc.get_repo_root()
    assert re_ext.validate_golden_manifests(real_root) == []
    assert re_ext.main(["--repo-root", str(real_root), "--wheel", str(whl_path)]) == 0
    assert re_ext.main(["--repo-root", str(real_root), "--verify-golden"]) == 0

    assert re_ext.validate_golden_manifests(tmp_path) == [
        "Missing golden_binary_manifest.json or golden_struct_layouts.json"
    ]
    assert re_ext.main(["--repo-root", str(tmp_path)]) == 1

    bad_re = tmp_path / "docs" / "reverse_engineering"
    bad_re.mkdir(parents=True)
    (bad_re / "golden_binary_manifest.json").write_text("{}", encoding="utf-8")
    (bad_re / "golden_struct_layouts.json").write_text("{}", encoding="utf-8")
    bad_errs = re_ext.validate_golden_manifests(tmp_path)
    assert len(bad_errs) >= 10

    mismatch_manifest = {
        "libtpu_so": {
            "pjrt_vtable_slots": [{"min_struct_size": 24}] * 138,
            "filetoc_md5_verified": False,
        },
        "sdk_so_freethreaded": {"sha256": "bad", "entrypoint": "bad"},
    }
    mismatch_layouts = {
        "pjrt_slots": [{"min_struct_size": None}] * 138,
        "extension_functions": [{"ext_type": 24}],
    }
    (bad_re / "golden_binary_manifest.json").write_text(
        json.dumps(mismatch_manifest), encoding="utf-8"
    )
    (bad_re / "golden_struct_layouts.json").write_text(
        json.dumps(mismatch_layouts), encoding="utf-8"
    )
    (bad_re / "golden_proto_descriptors.json").write_text(
        json.dumps({"topologically_closed": False, "descriptors": []}), encoding="utf-8"
    )
    (bad_re / "csr_register_map.json").write_text(json.dumps({"generations": {}}), encoding="utf-8")
    mismatch_errs = re_ext.validate_golden_manifests(tmp_path)
    assert any("min_struct_size mismatch" in e for e in mismatch_errs)
    assert any("expected 162 extension_functions" in e for e in mismatch_errs)
    assert any("sdk_so_freethreaded mismatch" in e for e in mismatch_errs)
    assert any("incomplete descriptor closure" in e for e in mismatch_errs)
    assert any("missing TPU generation CSR maps" in e for e in mismatch_errs)


def test_verify_workspace_ast_invariants(tmp_path: Path) -> None:
    """Tests `verify_workspace_ast_invariants` on clean repo and synthetic violations.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    assert pc.verify_workspace_ast_invariants(pc.get_repo_root()) == []
    assert pc.verify_workspace_ast_invariants(tmp_path / "nonexistent_ws") == []

    (tmp_path / "Cargo.toml").write_text('[dependencies]\nanyhow = "1"\n', encoding="utf-8")
    (tmp_path / "Cargo.lock").write_text(
        '[[package]]\nname = "libtpu-core"\ndependencies = [\n "thiserror",\n]\n'
        '[[package]]\nname = "external-tool"\ndependencies = [\n "anyhow",\n]\n',
        encoding="utf-8",
    )
    crate_src = tmp_path / "crates" / "bad" / "src"
    crate_src.mkdir(parents=True)
    (tmp_path / "crates" / "bad" / "Cargo.toml").write_text(
        '[package]\nname = "bad"\n', encoding="utf-8"
    )
    bad_rs = (
        "// comment .unwrap()\n"
        "#[allow(" + "dead_code)]\n"
        "#[cfg_attr(coverage_nightly, coverage(" + "off))]\n"
        "pub enum SecondaryError { A }\n"
        "pub struct SecondaryStructError;\n"
        "pub fn f() { let x = Some(1).unwrap(); }\n"
        "#[cfg(test)]\n"
        "mod tests {}\n"
    )
    (crate_src / "lib.rs").write_text(bad_rs, encoding="utf-8")
    clean_rs = "//! Clean module.\npub enum LibTpuError { OkVariant }\n"
    (crate_src / "error.rs").write_text(clean_rs, encoding="utf-8")
    (crate_src / "handles.rs").write_text(
        "//! Handles.\npub struct PJRT_Error;\n", encoding="utf-8"
    )

    cpp_dir = tmp_path / "cpp" / "src"
    cpp_dir.mkdir(parents=True)
    (tmp_path / "cpp" / "root_bad.h").write_text("/** @file root_bad.h */\n", encoding="utf-8")
    (cpp_dir / "bad.h").write_text("int x;\n", encoding="utf-8")
    (cpp_dir / "good.hpp").write_text("/** @file good.hpp */\nint y;\n", encoding="utf-8")

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "bad_deploy.sh").write_text(
        "#!/bin/sh\ngit" + " push origin main\nmise" + " use node@22\n",
        encoding="utf-8",
    )
    (scripts_dir / "good_local.sh").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")

    py_dir = tmp_path / "python"
    py_dir.mkdir(parents=True)
    (py_dir / "bad.py").write_text(
        "x = 1  # pragma:" + " no cover\ny = 2  # type:" + " ignore\n",
        encoding="utf-8",
    )
    (py_dir / "good.py").write_text(
        '"""Doc."""\nx = 2  # type: ignore[assignment]\n', encoding="utf-8"
    )

    errs = pc.verify_workspace_ast_invariants(tmp_path)
    assert any("banned dependency 'anyhow'" in e for e in errs)
    assert any("Cargo.lock: workspace crate depends on banned 'thiserror'" in e for e in errs)
    assert any("missing `//!` file doc header" in e for e in errs)
    assert any("forbidden allow(dead_code)" in e for e in errs)
    assert any("forbidden coverage(off)" in e for e in errs)
    assert any("secondary error enum 'SecondaryError'" in e for e in errs)
    assert any("secondary error struct 'SecondaryStructError'" in e for e in errs)
    assert any("unwrap" in e for e in errs)
    assert any("must live in cpp/src/" in e for e in errs)
    assert any("missing Doxygen `@file` header" in e for e in errs)
    assert any("forbidden pragma no cover" in e for e in errs)
    assert any("forbidden untyped # type: ignore" in e for e in errs)
    assert any("forbidden git remote push invocation" in e for e in errs)
    assert any("forbidden mise/fnm version manager invocation" in e for e in errs)
    assert pc.hook_clippy(tmp_path) == 1

    # Verify unwrap inside #[cfg(test)] is also caught and pointer heuristics are detected
    test_unwrap_ws = tmp_path / "test_unwrap_ws"
    c_api_dir = test_unwrap_ws / "crates" / "libtpu-c-api" / "src"
    c_api_dir.mkdir(parents=True)
    assert pc.verify_no_pointer_guessing_hacks(tmp_path / "missing_c_api") == []
    (c_api_dir / "ext.rs").write_text(
        "//! Ext.\n"
        "// > 0x10000 ignored in comment\n"
        "/// Doc.\n///\n/// # Safety\n///\n/// Safe.\n"
        "#[allow(\n    clippy::unused_async\n)]\n"
        "pub async unsafe fn ok_unsafe() {}\n"
        "/// Missing safety.\npub unsafe fn bad_unsafe() { let p = 0usize; if p > 0x10000 {} }\n"
        "#[cfg(test)]\nmod tests {\n    fn t() { let _ = Some(1).unwrap(); }\n}\n",
        encoding="utf-8",
    )
    assert len(pc.verify_no_pointer_guessing_hacks(test_unwrap_ws)) == 1
    heur_errs = pc.verify_workspace_ast_invariants(test_unwrap_ws)
    assert any("unwrap" in e for e in heur_errs)
    assert any("pointer-guessing heuristic" in e for e in heur_errs)
    no_heur_errs = pc.verify_workspace_ast_invariants(
        test_unwrap_ws, check_pointer_heuristics=False
    )
    assert not any("pointer-guessing heuristic" in e for e in no_heur_errs)
    assert pc.calculate_rust_arg_doc_coverage(test_unwrap_ws) == (1, 2)
    (c_api_dir / "top_fn.rs").write_text("/// Top.\npub fn top(a: i32) {}\n", encoding="utf-8")
    assert pc.calculate_rust_arg_doc_coverage(test_unwrap_ws) == (1, 3)

    py_ret_ws = tmp_path / "py_ret_ws"
    py_ret_pkg = py_ret_ws / "python" / "libtpu"
    py_ret_pkg.mkdir(parents=True)
    (py_ret_pkg / "ret_mod.py").write_text(
        '"""Module doc."""\n\n'
        "class Item:\n"
        '    """Class doc."""\n\n'
        "    def __init__(self) -> None:\n"
        '        """Init."""\n\n'
        "    @property\n"
        "    def prop(self) -> int:\n"
        '        """Property doc."""\n'
        "        return 1\n\n"
        "    def stub(self) -> int:\n"
        '        """Stub doc."""\n'
        "        ...\n\n"
        "    def documented_ret(self) -> int:\n"
        '        """Doc.\n\n        Returns:\n            One.\n        """\n'
        "        return 1\n\n"
        "    def missing_ret(self) -> int:\n"
        '        """Doc missing returns."""\n'
        "        return 2\n",
        encoding="utf-8",
    )
    assert pc.calculate_python_doc_coverage(py_ret_ws) == (8, 9)


def test_simd_indexing_benchmark_drift_and_no_git_push_invariants(tmp_path: Path) -> None:
    """Verifies SIMD portable twin checks, indexing_slicing bans, benchmark sync, and zero git push.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    real_root = pc.get_repo_root()
    scripts_dir = real_root / "scripts"
    banned_push_phrase = "git" + " push"
    script_files = [
        p
        for p in sorted(scripts_dir.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".sh", ".cmd")
    ]
    assert len(script_files) >= 5
    for script_path in script_files:
        assert banned_push_phrase not in script_path.read_text(encoding="utf-8"), (
            f"Forbidden git push found in {script_path}"
        )

    assert pc.hook_benchmarks(real_root, check_only=True) == 0
    assert pc.hook_benchmarks(tmp_path, check_only=True) == 0

    drifted_ws = tmp_path / "drifted_ws"
    drifted_ws.mkdir()
    (drifted_ws / "BENCHMARKS.md").write_text(
        "# Broken benchmarks without markers\n", encoding="utf-8"
    )
    assert pc.hook_benchmarks(drifted_ws, check_only=True) == 1
    assert pc.hook_clippy(drifted_ws, check_only=True) == 1

    inv_ws = tmp_path / "inv_ws"
    new_mod_dir = inv_ws / "crates" / "libtpu-core" / "src"
    new_mod_dir.mkdir(parents=True)
    (new_mod_dir / "new_simd.rs").write_text(
        "//! New SIMD module.\n"
        "#![allow(clippy::indexing_slicing)]\n"
        "#[allow(clippy::indexing_slicing)]\n"
        '#[cfg(target_arch = "aarch64")]\n'
        '#[target_feature(enable = "neon")]\n'
        "pub unsafe fn bad_simd() { if true {} }\n",
        encoding="utf-8",
    )
    bad_scripts = inv_ws / "scripts"
    bad_scripts.mkdir(parents=True)
    (bad_scripts / "bad_runner.sh").write_text(
        f"#!/bin/sh\n{banned_push_phrase} origin master\n",
        encoding="utf-8",
    )
    (bad_scripts / "note.txt").write_text("ignored non-script\n", encoding="utf-8")
    inv_errs = pc.verify_workspace_ast_invariants(inv_ws)
    assert any(
        "forbidden crate/module-level #![allow(clippy::indexing_slicing)]" in e for e in inv_errs
    )
    assert any("unverified allow(clippy::indexing_slicing) in new module" in e for e in inv_errs)
    assert any(
        "target_arch SIMD wrapper missing unit-tested ScalarPortable twin" in e for e in inv_errs
    )
    assert any(
        "#[target_feature] micro-kernel missing `// SAFETY:` proof or ScalarPortable twin" in e
        for e in inv_errs
    )
    assert any("forbidden git remote push invocation" in e for e in inv_errs)

    good_simd_ws = tmp_path / "good_simd_ws"
    good_mod_dir = good_simd_ws / "crates" / "libtpu-core" / "src"
    good_mod_dir.mkdir(parents=True)
    (good_mod_dir / "good_simd.rs").write_text(
        "//! Verified SIMD module.\n"
        "pub enum Isa { ScalarPortable }\n"
        '#[cfg(target_arch = "aarch64")]\n'
        '#[target_feature(enable = "neon")]\n'
        "pub unsafe fn good_simd() -> Isa {\n"
        "    // SAFETY: Portable twin verified.\n"
        "    { Isa::ScalarPortable }\n"
        "}\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::*;\n"
        "    #[test]\n"
        "    fn t() { let _ = Isa::ScalarPortable; }\n"
        "}\n",
        encoding="utf-8",
    )
    assert pc.verify_workspace_ast_invariants(good_simd_ws) == []
    assert pc.verify_workspace_ast_invariants(real_root) == []


def test_examples_and_version_anchor_pre_commit_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `examples/` target/doc/coverage scanning and version-anchor drift checks.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
        monkeypatch: Pytest monkeypatch fixture for intercepting subprocess invocations.
    """
    real_root = pc.get_repo_root()
    assert pc.verify_version_anchors(real_root) == []

    ws = tmp_path / "ver_ws"
    (ws / "crates" / "libtpu-core" / "src").mkdir(parents=True)
    (ws / "docs" / "reverse_engineering").mkdir(parents=True)
    (ws / "examples").mkdir(parents=True)
    (ws / "Cargo.toml").write_text(
        '[workspace.package]\nversion = "0.0.54"\n[workspace.dependencies]\n'
        'libtpu-core = { version = "0.0.54", path = "crates/libtpu-core" }\n',
        encoding="utf-8",
    )
    (ws / "pyproject.toml").write_text('[project]\nversion = "0.0.54"\n', encoding="utf-8")
    (ws / "crates" / "libtpu-core" / "src" / "lib.rs").write_text(
        '//! Core.\npub const LIBTPU_PYPI_VERSION: &str = "0.0.54";\n',
        encoding="utf-8",
    )
    (ws / "docs" / "reverse_engineering" / "golden_binary_manifest.json").write_text(
        '{"version": "0.0.54", "libtpu_so": {"pjrt_api_version_minor": 119}}\n',
        encoding="utf-8",
    )
    (ws / "docs" / "reverse_engineering" / "golden_struct_layouts.json").write_text(
        '{"version": "0.0.54", "pjrt_api_minor": 119}\n',
        encoding="utf-8",
    )
    (ws / "examples" / "demo.py").write_text(
        '"""Example doc."""\n\n'
        "def run_demo(steps: int) -> int:\n"
        '    """Runs demo.\n\n    Args:\n        steps: Step count.\n\n'
        '    Returns:\n        Completed step count.\n    """\n'
        "    return steps\n",
        encoding="utf-8",
    )
    (ws / "examples" / "demo_rs.rs").write_text(
        "//! Rust example.\n"
        "/// Runs example.\n"
        "///\n"
        "/// # Arguments\n"
        "///\n"
        "/// * `x` - Input scalar.\n"
        "pub fn demo_fn(x: i32) -> i32 { x }\n",
        encoding="utf-8",
    )

    assert "examples/" in pc.get_python_targets(ws)
    assert pc.verify_version_anchors(ws) == []
    assert pc.verify_workspace_ast_invariants(ws) == []
    assert pc.calculate_rust_arg_doc_coverage(ws) == (1, 1)
    assert pc.calculate_python_doc_coverage(ws) == (4, 4)

    recorded_cmds: list[list[str]] = []

    def fake_run(
        cmd: list[str],
        cwd: Path,
        env: dict[str, str] | None = None,
        capture_output: bool = False,
    ) -> object:
        """Records `run_command` calls and writes synthetic coverage JSON files.

        Args:
            cmd: Command vector.
            cwd: Working directory.
            env: Optional environment override.
            capture_output: Capture flag.

        Returns:
            Dummy object.
        """
        _ = (cwd, env, capture_output)
        recorded_cmds.append(list(cmd))
        if "llvm-cov" in cmd and "--output-path" in cmd:
            cov_out = Path(cmd[cmd.index("--output-path") + 1])
            cov_out.parent.mkdir(parents=True, exist_ok=True)
            cov_out.write_text(
                '{"data":[{"totals":{"lines":{"count":10,"covered":10,"percent":100.0},'
                '"functions":{"percent":100.0},"branches":{"count":2,"percent":100.0}}}]}',
                encoding="utf-8",
            )
        for arg in cmd:
            if arg.startswith("--cov-report=json:"):
                py_out = Path(arg.split(":", 1)[1])
                py_out.parent.mkdir(parents=True, exist_ok=True)
                py_out.write_text(
                    '{"totals":{"num_statements":5,"covered_lines":5,'
                    '"num_branches":2,"covered_branches":2}}',
                    encoding="utf-8",
                )
        return object()

    def fake_cpp_cov(repo_root: Path, force_run: bool = True) -> float:
        """Returns 100% synthetic C++ coverage.

        Args:
            repo_root: Workspace root directory.
            force_run: Unused force flag.

        Returns:
            `100.0`.
        """
        _ = (repo_root, force_run)
        return 100.0

    monkeypatch.setattr(pc, "run_command", fake_run)
    monkeypatch.setattr(pc, "calculate_cpp_test_coverage", fake_cpp_cov)
    (ws / "cpp" / "build").mkdir(parents=True)
    (ws / "cpp" / "build" / "CMakeCache.txt").write_text("", encoding="utf-8")
    assert pc.hook_test(ws) == 0
    assert pc.calculate_test_coverage(ws, force_run=True) == 100.0
    assert any("--cov=examples" in c for c in recorded_cmds)

    # Empty examples directory without .py/.pyi files branch
    empty_ex_ws = tmp_path / "empty_ex_ws"
    (empty_ex_ws / "examples").mkdir(parents=True)
    assert "examples/" not in pc.get_python_targets(empty_ex_ws)

    # Drift branches in verify_version_anchors
    (ws / "pyproject.toml").write_text('[project]\nname = "libtpu"\n', encoding="utf-8")
    (ws / "crates" / "libtpu-core" / "src" / "lib.rs").write_text(
        "//! No const.\n", encoding="utf-8"
    )
    (ws / "docs" / "reverse_engineering" / "golden_binary_manifest.json").write_text(
        '{"version": "0.0.53.2", "libtpu_so": {"pjrt_api_version_minor": 117}}\n',
        encoding="utf-8",
    )
    (ws / "Cargo.toml").write_text(
        '[workspace.package]\nversion = "0.0.52"\n[workspace.dependencies]\n'
        'libtpu-core = { version = "0.0", path = "crates/libtpu-core" }\n',
        encoding="utf-8",
    )
    drift_errs = pc.verify_version_anchors(ws)
    assert any("Version anchor drift" in e for e in drift_errs)
    assert any("Cargo.toml version" in e for e in drift_errs)
    assert any("Cargo.toml dependency 'libtpu-core'" in e for e in drift_errs)
    assert any("PJRT_Api minor version drift" in e for e in drift_errs)

    # Non-matching Cargo.toml without version line + empty manifest objects branch
    no_ver_ws = tmp_path / "no_ver_ws"
    (no_ver_ws / "docs" / "reverse_engineering").mkdir(parents=True)
    (no_ver_ws / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    (no_ver_ws / "pyproject.toml").write_text('[project]\nversion = "0.0.54"\n', encoding="utf-8")
    (no_ver_ws / "docs" / "reverse_engineering" / "golden_binary_manifest.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (no_ver_ws / "docs" / "reverse_engineering" / "golden_struct_layouts.json").write_text(
        "{}\n", encoding="utf-8"
    )
    assert pc.verify_version_anchors(no_ver_ws) == []


def test_dynamic_symbol_export_manifest_auditor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `is_sanctioned_exported_symbol` and `verify_dynamic_symbol_exports` across OS paths.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
        monkeypatch: Pytest monkeypatch fixture for platform and subprocess overrides.
    """
    dummy_lib = tmp_path / "libtpu.so"
    dummy_lib.write_bytes(b"\x7fELF")

    assert pc.is_sanctioned_exported_symbol("_GetPjrtApi")
    assert pc.is_sanctioned_exported_symbol("GetPjrtApi@@LIBTPU_0.0.54")
    assert pc.is_sanctioned_exported_symbol("libtpu_rs_version")
    assert pc.is_sanctioned_exported_symbol("__bss_start")
    assert not pc.is_sanctioned_exported_symbol("_ZN6libtpu8internal4leakE")
    assert not pc.is_sanctioned_exported_symbol("__RNCNvCs123_6libtpu4leak")

    clean_nm = (
        "0000000000001000 T _GetPjrtApi\n"
        "0000000000001010 T _libtpu_rs_version\n"
        "                 U _memcpy\n"
        "malformed_single_token\n"
    )
    assert pc.verify_dynamic_symbol_exports(dummy_lib, nm_output_override=clean_nm) == []

    leaked_nm = "0000000000001000 T GetPjrtApi\n0000000000002000 T _ZN6libtpu8internal4leakE\n"
    leaked_errs = pc.verify_dynamic_symbol_exports(dummy_lib, nm_output_override=leaked_nm)
    assert len(leaked_errs) == 1
    assert "_ZN6libtpu8internal4leakE" in leaked_errs[0]

    monkeypatch.setattr(sys, "platform", "win32")
    assert pc.verify_dynamic_symbol_exports(dummy_lib) == []

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert pc.verify_dynamic_symbol_exports(dummy_lib) == []

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/nm")

    def fake_nm_fail(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        """Simulates a failing `nm` invocation (`returncode == 1`).

        Args:
            *_args: Ignored positional arguments.
            **_kwargs: Ignored keyword arguments.

        Returns:
            Failed `CompletedProcess`.
        """
        return subprocess.CompletedProcess(["nm"], 1, stdout="", stderr="err")

    monkeypatch.setattr(subprocess, "run", fake_nm_fail)
    assert pc.verify_dynamic_symbol_exports(dummy_lib) == []

    def fake_nm_ok(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        """Simulates a clean `nm` invocation (`returncode == 0`).

        Args:
            *_args: Ignored positional arguments.
            **_kwargs: Ignored keyword arguments.

        Returns:
            Successful `CompletedProcess`.
        """
        return subprocess.CompletedProcess(["nm"], 0, stdout=clean_nm, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_nm_ok)
    assert pc.verify_dynamic_symbol_exports(dummy_lib) == []
    monkeypatch.setattr(sys, "platform", "darwin")
    assert pc.verify_dynamic_symbol_exports(dummy_lib) == []


def test_cpp_root_stray_source_invariant_gate(tmp_path: Path) -> None:
    """Verifies `verify_workspace_ast_invariants` rejects C/C++ sources placed directly in `cpp/`.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    ws = tmp_path / "ws"
    (ws / "cpp" / "src").mkdir(parents=True)
    (ws / "cpp" / "src" / "ok.hpp").write_text("/** @file ok.hpp */\n", encoding="utf-8")
    assert pc.verify_workspace_ast_invariants(ws) == []

    (ws / "cpp" / "stray_root.hpp").write_text("/** @file stray_root.hpp */\n", encoding="utf-8")
    errs = pc.verify_workspace_ast_invariants(ws)
    assert any("stray_root.hpp" in e and "cpp/src/" in e for e in errs)
