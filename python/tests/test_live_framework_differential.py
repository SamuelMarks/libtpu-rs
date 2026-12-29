"""Unit tests for `scripts/live_framework_differential.py` (`100.0%` branch coverage)."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

import libtpu
import scripts.live_framework_differential as lfd


def _make_showcase_payload(
    *,
    loaded_maps: str,
    losses: list[float] | str = [1.0, 0.7, 0.5],  # noqa: B006
    cold_ms: float = 12.0,
    warm_ms: float = 2.0,
    passed: bool = True,
) -> str:
    """Builds a JSON stdout payload matching `ExampleRunMetrics.to_json()`.

    Args:
        loaded_maps: `loaded_maps_library` path string.
        losses: Loss history list (or non-list sentinel for branch testing).
        cold_ms: Cold compile latency in milliseconds.
        warm_ms: Warm step median latency in milliseconds.
        passed: `all_checks_passed` boolean flag.

    Returns:
        Serialized JSON string.
    """
    return json.dumps(
        {
            "framework": "jax",
            "framework_version": "0.12.2",
            "backend_mode": "live",
            "libtpu_version": "0.0.55",
            "libtpu_library_path": loaded_maps,
            "loaded_maps_library": loaded_maps,
            "device_count": 4,
            "device_kind": "TPU v6 lite",
            "loss_history": losses,
            "max_abs_diff_vs_ref": 1e-4,
            "cold_compile_ms": cold_ms,
            "warm_step_median_ms": warm_ms,
            "telemetry_snapshot": {},
            "extra_checks": {"ok": passed},
            "all_checks_passed": passed,
        }
    )


def test_sysfs_ownership_maps_isolation_and_official_discovery(tmp_path: Path) -> None:
    """Tests `read_accel_ownership_snapshot`, `_verify_maps_isolation`, and discovery.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert lfd.read_accel_ownership_snapshot(tmp_path / "missing_sysfs") == {}

    accel_root = tmp_path / "sys_class_accel"
    (accel_root / "accel0" / "device").mkdir(parents=True)
    (accel_root / "accel0" / "device" / "is_device_owned").write_text("0\n", encoding="utf-8")
    (accel_root / "accel1").mkdir(parents=True)
    (accel_root / "accel1" / "is_device_owned").write_text("1\n", encoding="utf-8")
    (accel_root / "accel2").mkdir(parents=True)

    unreadable = accel_root / "accel3" / "is_device_owned"
    unreadable.parent.mkdir(parents=True)
    unreadable.write_text("0\n", encoding="utf-8")
    unreadable.chmod(0)
    try:
        snap = lfd.read_accel_ownership_snapshot(accel_root)
        assert snap["accel0"] == "0"
        assert snap["accel1"] == "1"
        assert "accel2" not in snap
        if os.geteuid() != 0:
            assert snap["accel3"] == "unreadable"
    finally:
        unreadable.chmod(0o644)

    lib_a = tmp_path / "lib_a.so"
    lib_b = tmp_path / "lib_b.so"
    lib_a.write_bytes(b"a")
    lib_b.write_bytes(b"b")
    assert lfd._verify_maps_isolation(str(lib_a), "unavailable")
    assert lfd._verify_maps_isolation(str(lib_a), "unmapped")
    assert lfd._verify_maps_isolation(str(lib_a), str(lib_a))
    assert not lfd._verify_maps_isolation(str(lib_a), str(lib_b))
    assert not lfd._verify_maps_isolation(str(lib_a), "CONFLICT:/a/libtpu.so;/b/libtpu.so")
    assert not lfd._verify_maps_isolation("bad\x00path", "other\x00path")
    assert lfd._lookup_sku_bf16_peak_tflops_per_chip("TPU7x Ironwood") == 4614.0
    assert lfd._lookup_sku_bf16_peak_tflops_per_chip("TPU v6 lite") == 918.0
    assert lfd._lookup_sku_bf16_peak_tflops_per_chip("TPU v5p") == 459.0
    assert lfd._lookup_sku_bf16_peak_tflops_per_chip("TPU v4") == 275.0
    assert lfd._lookup_sku_bf16_peak_tflops_per_chip("TPU v5 lite") == 197.0

    def _ok_probe(
        cmd: Sequence[str],
        env: dict[str, str],
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        """Simulates finding `/opt/venv/lib/libtpu/libtpu.so`.

        Args:
            cmd: Command sequence.
            env: Process environment.
            cwd: Working directory.

        Returns:
            CompletedProcess with discovered path.
        """
        _ = (env, cwd)
        return subprocess.CompletedProcess(list(cmd), 0, "/opt/venv/lib/libtpu/libtpu.so\n", "")

    assert (
        lfd.discover_official_libtpu_for_python("python3", repo_root=tmp_path, runner=_ok_probe)
        == "/opt/venv/lib/libtpu/libtpu.so"
    )

    def _fail_probe(
        cmd: Sequence[str],
        env: dict[str, str],
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        """Simulates missing `libtpu` package in venv.

        Args:
            cmd: Command sequence.
            env: Process environment.
            cwd: Working directory.

        Returns:
            Non-zero CompletedProcess.
        """
        _ = (env, cwd)
        return subprocess.CompletedProcess(list(cmd), 1, "", "not installed")

    with pytest.raises(lfd.FrameworkDifferentialError, match="Could not locate"):
        lfd.discover_official_libtpu_for_python("python3", repo_root=tmp_path, runner=_fail_probe)


def test_single_pass_errors_and_comparison_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises all error branches in `run_single_framework_pass` and `compare_framework_runs`.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    with pytest.raises(lfd.FrameworkDifferentialError, match="Unsupported framework"):
        lfd.run_single_framework_pass(
            framework="unknown_fw",
            label="rs",
            python_bin="python3",
            library_path="/lib.so",
            repo_root=tmp_path,
        )

    monkeypatch.setenv("PYTHONPATH", "/existing/py/path")

    def _nonzero_runner(
        cmd: Sequence[str],
        env: dict[str, str],
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        """Returns exit code 2.

        Args:
            cmd: Command sequence.
            env: Environment dict.
            cwd: Working directory.

        Returns:
            Failed CompletedProcess.
        """
        assert "/existing/py/path" in env["PYTHONPATH"]
        _ = cwd
        return subprocess.CompletedProcess(list(cmd), 2, "", "boom")

    with pytest.raises(lfd.FrameworkDifferentialError, match="exited 2"):
        lfd.run_single_framework_pass(
            framework="jax",
            label="rs",
            python_bin="python3",
            library_path="/lib.so",
            repo_root=tmp_path,
            runner=_nonzero_runner,
        )

    monkeypatch.delenv("PYTHONPATH", raising=False)

    def _no_json_runner(
        cmd: Sequence[str],
        env: dict[str, str],
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        """Returns stdout with no `{`.

        Args:
            cmd: Command sequence.
            env: Environment dict.
            cwd: Working directory.

        Returns:
            CompletedProcess without JSON object.
        """
        _ = (env, cwd)
        return subprocess.CompletedProcess(list(cmd), 0, "plain banner text only", "")

    with pytest.raises(lfd.FrameworkDifferentialError, match="missing JSON"):
        lfd.run_single_framework_pass(
            framework="jax",
            label="rs",
            python_bin="python3",
            library_path="/lib.so",
            repo_root=tmp_path,
            runner=_no_json_runner,
        )

    def _bad_json_runner(
        cmd: Sequence[str],
        env: dict[str, str],
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        """Returns truncated JSON after `{`.

        Args:
            cmd: Command sequence.
            env: Environment dict.
            cwd: Working directory.

        Returns:
            CompletedProcess with invalid JSON.
        """
        _ = (env, cwd)
        return subprocess.CompletedProcess(list(cmd), 0, "banner\n{broken_json", "")

    with pytest.raises(lfd.FrameworkDifferentialError, match="malformed JSON"):
        lfd.run_single_framework_pass(
            framework="jax",
            label="rs",
            python_bin="python3",
            library_path="/lib.so",
            repo_root=tmp_path,
            runner=_bad_json_runner,
        )

    def _nonlist_losses_runner(
        cmd: Sequence[str],
        env: dict[str, str],
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        """Returns JSON with non-list `loss_history` and `0.0` timings.

        Args:
            cmd: Command sequence.
            env: Environment dict.
            cwd: Working directory.

        Returns:
            CompletedProcess with edge-case JSON metrics.
        """
        _ = (env, cwd)
        out = _make_showcase_payload(
            loaded_maps="unmapped", losses="not_a_list", cold_ms=0.0, warm_ms=0.0
        )
        return subprocess.CompletedProcess(list(cmd), 0, out, "")

    edge_rec = lfd.run_single_framework_pass(
        framework="jax",
        label="edge",
        python_bin="python3",
        library_path="/lib.so",
        repo_root=tmp_path,
        runner=_nonlist_losses_runner,
    )
    assert edge_rec.loss_history == ()
    comp_empty = lfd.compare_framework_runs("jax", edge_rec, edge_rec)
    assert not comp_empty.parity_passed
    assert comp_empty.warm_speedup_vs_official == 1.0
    assert comp_empty.cold_speedup_vs_official == 1.0


def test_orchestrator_default_subprocess_runner_and_dunder_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises `run_multi_framework_differential`, `_default_subprocess_runner`, and `__main__`.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    repo_root = Path(__file__).resolve().parents[2]
    rs_lib = libtpu.get_library_path()

    # 1. Mocked multi-framework differential with auto-discovery + output JSON
    def _mock_runner(
        cmd: Sequence[str],
        env: dict[str, str],
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        """Handles both `site-packages` discovery and showcase JSON execution.

        Args:
            cmd: Command argv sequence.
            env: Environment mapping.
            cwd: Working directory.

        Returns:
            Simulated CompletedProcess.
        """
        _ = cwd
        if "-c" in cmd:
            return subprocess.CompletedProcess(list(cmd), 0, f"{rs_lib}\n", "")
        active_lib = env["TPU_LIBRARY_PATH"]
        return subprocess.CompletedProcess(
            list(cmd),
            0,
            _make_showcase_payload(loaded_maps=active_lib),
            "",
        )

    hermetic_sysfs = tmp_path / "sys_accel"
    out_json = tmp_path / "out" / "diff.json"
    rep = lfd.run_multi_framework_differential(
        repo_root=repo_root,
        rs_lib=rs_lib,
        official_lib=None,
        frameworks=("jax", "tensorflow", "torchtpu"),
        output_json=out_json,
        sysfs_accel_root=hermetic_sysfs,
        runner=_mock_runner,
    )
    assert rep["overall_parity_passed"] is True
    assert rep["target_version"] == "0.0.55"
    assert rep["pjrt_api_version"] == "0.120"
    assert out_json.is_file()

    # Also test `output_json=None`, `--llm-hidden-dim` override + error branch, and CLI exit `1`
    observed_hidden_dims: list[str] = []

    def _capturing_mock_runner(
        cmd: Sequence[str],
        env: dict[str, str],
        cwd: Path,
    ) -> subprocess.CompletedProcess[str]:
        """Captures `--hidden-dim` argument passed to showcase scripts while returning JSON.

        Args:
            cmd: Command argv sequence.
            env: Environment mapping.
            cwd: Working directory.

        Returns:
            Simulated CompletedProcess.
        """
        if "--hidden-dim" in cmd:
            idx = list(cmd).index("--hidden-dim")
            observed_hidden_dims.append(cmd[idx + 1])
        return _mock_runner(cmd, env, cwd)

    rep_no_file = lfd.run_multi_framework_differential(
        repo_root=repo_root,
        rs_lib=rs_lib,
        official_lib=rs_lib,
        frameworks=("interop",),
        llm_hidden_dim=8192,
        output_json=None,
        sysfs_accel_root=hermetic_sysfs,
        runner=_capturing_mock_runner,
    )
    assert rep_no_file["overall_parity_passed"] is True
    assert rep_no_file["effective_hidden_dim"] == 8192
    assert rep_no_file["llm_hidden_dim"] == 8192
    assert observed_hidden_dims == ["8192", "8192"]

    with pytest.raises(lfd.FrameworkDifferentialError, match="Unsupported llm_hidden_dim"):
        lfd.run_multi_framework_differential(
            repo_root=repo_root,
            rs_lib=rs_lib,
            official_lib=rs_lib,
            frameworks=("jax",),
            llm_hidden_dim=1024,
            output_json=None,
            sysfs_accel_root=hermetic_sysfs,
            runner=_mock_runner,
        )

    llm_cli_out = tmp_path / "llm_cli_diff.json"
    assert (
        lfd.main(
            [
                "--rs-lib",
                rs_lib,
                "--official-lib",
                rs_lib,
                "--frameworks",
                "jax,tensorflow,torchtpu",
                "--llm-hidden-dim",
                "16384",
                "--sysfs-accel-root",
                str(hermetic_sysfs),
                "--output",
                str(llm_cli_out),
            ],
            runner=_capturing_mock_runner,
        )
        == 0
    )
    assert observed_hidden_dims[-6:] == ["16384"] * 6

    assert (
        lfd.main(
            ["--rs-lib", rs_lib, "--frameworks", "bogus_fw", "--official-lib", rs_lib],
            runner=_mock_runner,
        )
        == 1
    )

    # 2. Real `_default_subprocess_runner` + `runpy` `__main__` against `interop` (`--steps 1`)
    real_out = tmp_path / "real_interop_diff.json"
    cli_argv = [
        "live_framework_differential.py",
        "--rs-lib",
        rs_lib,
        "--official-lib",
        rs_lib,
        "--frameworks",
        "interop",
        "--steps",
        "1",
        "--batch-size",
        "4",
        "--hidden-dim",
        "8",
        "--sysfs-accel-root",
        str(hermetic_sysfs),
        "--output",
        str(real_out),
    ]
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--tpu_driver_mode=simulated")
    monkeypatch.setattr(sys, "argv", cli_argv)
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(Path(lfd.__file__).resolve()), run_name="__main__")
    assert exc_info.value.code == 0
    assert real_out.is_file()


def test_pallas_mosaic_v23_official_lts_compat_fallback_and_reraise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers `LiveJaxBackend._run_pallas_mosaic_check` Mosaic `v23` fallback and re-raise branches.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    from collections.abc import Callable
    from types import ModuleType, SimpleNamespace

    import numpy as np
    import numpy.typing as npt

    from libtpu.examples import as_framework_handle
    from libtpu.examples import jax_tpu_showcase as jts

    fake_jax = ModuleType("jax")
    fake_jnp = ModuleType("jax.numpy")
    fake_jnp.__dict__["float32"] = np.float32
    fake_jnp.__dict__["asarray"] = lambda arr: np.asarray(arr, dtype=np.float32)
    fake_jax.__dict__["ShapeDtypeStruct"] = lambda shape, dtype: SimpleNamespace(
        shape=shape,
        dtype=dtype,
    )
    backend = jts.LiveJaxBackend(fake_jax)
    seed_x = np.ones((4, 8), dtype=np.float64)

    fake_pallas = ModuleType("jax.experimental.pallas")
    mode: dict[str, str] = {"kind": "lts_v22_mismatch"}

    def _fake_pallas_call(
        kernel_fn: Callable[[npt.NDArray[np.float32], npt.NDArray[np.float32]], None],
        *,
        out_shape: SimpleNamespace,
        interpret: bool = False,
    ) -> Callable[[npt.NDArray[np.float32]], npt.NDArray[np.float32]]:
        """Simulates `pallas_call` across LTS `expected <= 22` mismatch and fatal errors.

        Args:
            kernel_fn: Pallas kernel taking `(in_ref, out_ref)`.
            out_shape: Output `ShapeDtypeStruct`.
            interpret: Whether `interpret=True` compatibility fallback was requested.

        Returns:
            Callable invoking `kernel_fn` or raising `RuntimeError`.
        """

        def _invoke(tile_in: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
            """Executes or raises according to `mode['kind']` and `interpret`.

            Args:
                tile_in: Input `(8, 128)` `float32` tile.

            Returns:
                Computed `(8, 128)` `float32` tile when `interpret=True`.

            Raises:
                RuntimeError: Simulated Mosaic `v23` LTS deserialization or hardware fault.
            """
            if not interpret:
                if mode["kind"] == "lts_v22_mismatch":
                    raise RuntimeError("INTERNAL: Unsupported version: expected <= 22 but got 23")
                raise RuntimeError("INTERNAL: unrelated hardware fault")
            out_buf = np.zeros(tuple(out_shape.shape), dtype=np.float32)
            kernel_fn(np.asarray(tile_in, dtype=np.float32), out_buf)
            return out_buf

        return _invoke

    fake_pallas.__dict__["pallas_call"] = _fake_pallas_call
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas", fake_pallas)

    assert backend._run_pallas_mosaic_check(
        as_framework_handle(fake_jax),
        as_framework_handle(fake_jnp),
        seed_x,
    )

    mode["kind"] = "fatal"
    with pytest.raises(RuntimeError, match="unrelated hardware fault"):
        backend._run_pallas_mosaic_check(
            as_framework_handle(fake_jax),
            as_framework_handle(fake_jnp),
            seed_x,
        )
