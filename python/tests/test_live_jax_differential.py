"""100% line and branch unit test suite for `scripts/live_jax_differential.py`."""

from __future__ import annotations

import importlib
import json
import runpy
import sys
import types
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from scripts import live_jax_differential as ljd

_NL = chr(10)


class _ReadyArrayWrapper:
    """Minimal JAX-like array wrapper exposing `block_until_ready`, `shape`, `reshape`, `tolist`."""

    def __init__(self, arr: npt.NDArray[np.float64], bad_tolist: bool = False) -> None:
        """Initializes wrapper around `arr`.

        Args:
            arr: Backing NumPy array.
            bad_tolist: When True, returns a non-list from `tolist()` to exercise fallback branch.
        """
        self._arr = arr
        self._bad_tolist = bad_tolist
        self.shape = arr.shape

    def block_until_ready(self) -> _ReadyArrayWrapper:
        """Simulates `jax.Array.block_until_ready()`.

        Returns:
            Self reference.
        """
        return self

    def tolist(self) -> object:
        """Converts backing array to Python list or scalar (or string when `bad_tolist` is set).

        Returns:
            Python scalar, list, or sentinel string.
        """
        if self._bad_tolist:
            return "not_a_list"
        return self._arr.tolist()


class _NoReshapeArray:
    """Array-like test double with `shape` and `tolist` without `reshape`."""

    def __init__(self, shape: tuple[int, ...], payload: object) -> None:
        """Initializes `_NoReshapeArray`.

        Args:
            shape: Tuple of dimensions.
            payload: Return value of `tolist()`.
        """
        self.shape = shape
        self._payload = payload

    def tolist(self) -> object:
        """Returns configured payload.

        Returns:
            Stored payload object.
        """
        return self._payload


def test_catalog_invariants_and_helpers(tmp_path: Path) -> None:
    """Verifies >=80 unique workloads and core maps/accel/normalization helpers.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert len(ljd.WORKLOAD_CATALOG) >= 80
    assert len(ljd.LLM_SCALE_WORKLOAD_CATALOG) == 7
    assert ljd.get_workload_catalog(False) == ljd.WORKLOAD_CATALOG
    combined_catalog = ljd.get_workload_catalog(True)
    assert len(combined_catalog) == len(ljd.WORKLOAD_CATALOG) + len(ljd.LLM_SCALE_WORKLOAD_CATALOG)
    names = [w["name"] for w in combined_catalog]
    assert len(names) == len(set(names))
    assert all("warm_stmt" in s for s in combined_catalog)
    for spec in combined_catalog:
        compile(spec["stmt"], f"<workload:{spec['name']}>", "exec")
        compile(spec["warm_stmt"], f"<warm:{spec['name']}>", "exec")

    a0 = tmp_path / "accel0"
    a1 = tmp_path / "accel1"
    a0.mkdir()
    a1.mkdir()
    (a0 / "is_device_owned").write_text("0" + _NL, encoding="utf-8")
    owned = ljd.read_accel_ownership(str(tmp_path / "accel*"))
    assert owned == {"accel0": "0"}

    fake_rs = tmp_path / "libtpu.so"
    fake_rs.write_text("elf", encoding="utf-8")
    maps_sample = _NL.join(
        [
            "7f00-7f01 r--p 0000 00:00 0",
            "7f01-7f02 rw-s 10000000 00:05 371 /dev/accel0",
            "7f02-7f03 rw-s 10000000 00:05 374 /dev/accel1",
            f"7f04-7f05 r-xp 0000 08:01 99 {fake_rs}",
            "7f06-7f07 r-xp 0000 08:01 12 /usr/lib/libc.so.6",
        ]
    )
    rep_default = ljd.inspect_proc_maps(maps_sample, expected_lib="default")
    assert rep_default["accel_mapping_count"] == 2
    assert rep_default["maps_isolated"] is True

    rep_exact = ljd.inspect_proc_maps(maps_sample, expected_lib=str(fake_rs))
    assert rep_exact["maps_isolated"] is True

    rep_wrong = ljd.inspect_proc_maps(maps_sample, expected_lib=str(tmp_path / "other_libtpu.so"))
    assert rep_wrong["maps_isolated"] is False
    rep_cpu_clean = ljd.inspect_proc_maps("", expected_lib="cpu")
    assert rep_cpu_clean["maps_isolated"] is True
    rep_cpu_dirty = ljd.inspect_proc_maps(maps_sample, expected_lib="cpu")
    assert rep_cpu_dirty["maps_isolated"] is False
    rep_macos_dylib = ljd.inspect_proc_maps("", expected_lib=str(tmp_path / "libtpu.dylib"))
    assert rep_macos_dylib["maps_isolated"] is True

    assert ljd.normalize_array_output(_ReadyArrayWrapper(np.array(2.5, dtype=np.float64))) == (
        [2.5],
        [],
    )
    assert ljd.normalize_array_output(_NoReshapeArray((), "non_numeric")) == ([0.0], [])
    assert ljd.normalize_array_output(
        _ReadyArrayWrapper(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64))
    ) == ([1.0, 2.0, 3.0, 4.0], [2, 2])
    assert ljd.normalize_array_output(_NoReshapeArray((2,), [5.0, "ignore", 6.0])) == (
        [5.0, 6.0],
        [2],
    )
    assert ljd.normalize_array_output(
        _ReadyArrayWrapper(np.array([1.0, 2.0], dtype=np.float64), bad_tolist=True)
    ) == ([], [])
    assert ljd.normalize_array_output(7) == ([7.0], [])
    assert ljd.normalize_array_output([1, 2.5, True, "skip"]) == ([1.0, 2.5, 1.0], [3])
    assert ljd.normalize_array_output("string_not_seq_of_floats") == ([], [])


def test_compare_execute_and_evaluate_differential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests tolerance comparisons, worker execution, and differential summary evaluation.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    assert ljd.compare_value_lists([1.0], [1.0, 2.0], 1e-5, 1e-5)[0] is False
    assert ljd.compare_value_lists(
        [float("nan"), float("inf"), -float("inf"), 1.0],
        [float("nan"), float("inf"), -float("inf"), 1.0],
        1e-5,
        1e-5,
    ) == (True, 0.0)
    assert ljd.compare_value_lists([float("nan")], [1.0], 1e-5, 1e-5)[0] is False
    assert ljd.compare_value_lists([float("inf")], [-float("inf")], 1e-5, 1e-5)[0] is False
    assert ljd.compare_value_lists([1.0], [2.0], 1e-3, 1e-3)[0] is False

    specs: tuple[ljd.WorkloadSpec, ...] = (
        {
            "name": "w_pass",
            "category": "arith",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": "cold_hits = cold_hits + 1; out = make_ready()",
            "warm_stmt": "warm_hits = warm_hits + 1; out = make_ready()",
        },
        {
            "name": "w_skip",
            "category": "pmap",
            "min_devices": 4,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": "out = [1.0]",
        },
        {
            "name": "w_err",
            "category": "err",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": "raise ValueError('boom')",
        },
    )

    maps_file = tmp_path / "maps"
    maps_file.write_text("", encoding="utf-8")

    ready_counter = {"blocks": 0}

    def _make_ready_arr() -> _ReadyArrayWrapper:
        """Creates a tracked `_ReadyArrayWrapper` counting `.block_until_ready()` invocations.

        Returns:
            Tracked `_ReadyArrayWrapper` wrapping `[1.0, 2.0]`.
        """
        base = _ReadyArrayWrapper(np.array([1.0, 2.0], dtype=np.float64))
        orig_block = base.block_until_ready

        def _counted_block() -> _ReadyArrayWrapper:
            """Increments `ready_counter['blocks']` and delegates to `orig_block`.

            Returns:
                Ready `_ReadyArrayWrapper`.
            """
            ready_counter["blocks"] += 1
            return orig_block()

        base.block_until_ready = _counted_block  # type: ignore[method-assign]
        return base

    def _custom_loader() -> dict[str, object]:
        """Builds a lightweight test execution namespace.

        Returns:
            Mock worker namespace with 1 device and tracked `make_ready`.
        """
        return {
            "devs": ["tpu0"],
            "__jax_version__": "0.6.2",
            "__device_kinds__": ["TPU v4"],
            "cold_hits": 0,
            "warm_hits": 0,
            "make_ready": _make_ready_arr,
        }

    rep1 = ljd.run_worker_pass(
        "og_1",
        expected_lib="default",
        specs=specs,
        proc_maps_path=maps_file,
        sysfs_accel_glob=str(tmp_path / "no_accel*"),
        jax_loader=_custom_loader,
        warm_runs=5,
    )
    assert rep1["workloads"]["w_pass"]["status"] == "OK"
    assert "cold_ms" in rep1["workloads"]["w_pass"]
    assert "warm_median_ms" in rep1["workloads"]["w_pass"]
    # 1 cold + 1 normalize + 1 warmup + 5 timed warm = 8 block_until_ready() calls
    assert ready_counter["blocks"] == 8
    assert rep1["workloads"]["w_skip"]["status"] == "SKIPPED"
    assert rep1["workloads"]["w_err"]["status"] == "ERROR"

    # Default jax_loader=None branch via mocked importlib.import_module + missing maps file
    plain_spec: tuple[ljd.WorkloadSpec, ...] = (
        {
            "name": "w_plain",
            "category": "arith",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": "out = [1.0, 2.0]",
        },
        {
            "name": "w_staged",
            "category": "arith",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": (
                "fn_j = jax.jit(lambda a: a); "
                "fn_p = jax.pmap(lambda a: a); "
                "_ = jax.devices('tpu'); "
                "fn_nolow = jax.jit(lambda a: a, no_lower=True); "
                "fn_badlow = jax.jit(lambda a: a, fail_lower=True); "
                "_ = fn_j(jnp.array([1.0], dtype=jnp.float32)); "
                "_ = fn_j(jnp.array([1.0, 2.0], dtype=jnp.float32)); "
                "_ = fn_p(jnp.array([1.0], dtype=jnp.float32)); "
                "_ = fn_nolow([1.0]); "
                "out = fn_badlow([1.0, 2.0])"
            ),
            "warm_stmt": (
                "_ = fn_j(jnp.array([1.0], dtype=jnp.float32)); out = fn_badlow([1.0, 2.0])"
            ),
        },
    )

    class _StageableFakeFn:
        """Callable double exposing `.lower(...).compile()` or raising on `fail_lower`."""

        def __init__(
            self,
            fn: Callable[..., object],
            *,
            fail_lower: bool = False,
        ) -> None:
            """Stores target callable and `fail_lower` toggle.

            Args:
                fn: Underlying Python callable.
                fail_lower: When True, `.lower()` raises `RuntimeError`.
            """
            self._fn = fn
            self._fail_lower = fail_lower

        def __call__(self, *args: object, **kwargs: object) -> object:
            """Invokes underlying callable directly.

            Args:
                *args: Positional arguments.
                **kwargs: Keyword arguments.

            Returns:
                Callable result.
            """
            return self._fn(*args, **kwargs)

        def lower(self, *args: object, **kwargs: object) -> object:
            """Returns a stage object with `.compile()` or raises `RuntimeError`.

            Args:
                *args: Positional arguments.
                **kwargs: Keyword arguments.

            Returns:
                SimpleNamespace exposing `compile`.

            Raises:
                RuntimeError: When `self._fail_lower` is True.
            """
            _ = (args, kwargs)
            if self._fail_lower:
                raise RuntimeError("synthetic lower failure")
            return types.SimpleNamespace(compile=lambda: self._fn)

    def _fake_stage_decorator(
        fn: Callable[..., object],
        *,
        no_lower: bool = False,
        fail_lower: bool = False,
    ) -> object:
        """Simulates `jax.jit` / `jax.pmap` returning either a plain or `.lower()`-capable fn.

        Args:
            fn: Target function.
            no_lower: When True, returns `fn` without `.lower`.
            fail_lower: When True, `.lower()` raises `RuntimeError`.

        Returns:
            Plain `fn` or `_StageableFakeFn`.
        """
        if no_lower:
            return fn
        return _StageableFakeFn(fn, fail_lower=fail_lower)

    fake_jax = types.SimpleNamespace(
        __version__="0.6.2",
        devices=lambda _backend: [types.SimpleNamespace(device_kind="TPU v4")],
        jit=_fake_stage_decorator,
        pmap=_fake_stage_decorator,
    )
    fake_sharding = types.SimpleNamespace(Mesh=object, NamedSharding=object, PartitionSpec=object)
    fake_modules = {
        "jax": fake_jax,
        "jax.numpy": np,
        "jax.lax": types.SimpleNamespace(),
        "jax.sharding": fake_sharding,
    }
    monkeypatch.setattr(importlib, "import_module", lambda name: fake_modules[name])
    rep_imported = ljd.run_worker_pass(
        "rs_1",
        expected_lib="default",
        specs=plain_spec,
        proc_maps_path=tmp_path / "missing_maps",
        sysfs_accel_glob=str(tmp_path / "no_accel*"),
    )
    assert rep_imported["device_count"] == 1
    assert rep_imported["workloads"]["w_plain"]["status"] == "OK"

    rep_nonseq = ljd.run_worker_pass(
        "nonseq",
        specs=(),
        proc_maps_path=tmp_path / "missing_maps",
        jax_loader=lambda: {"devs": 123, "__device_kinds__": "bad"},
    )
    assert rep_nonseq["device_count"] == 0
    assert rep_nonseq["device_kinds"] == []
    empty_eval = ljd.evaluate_differential_passes([rep_nonseq], [rep_nonseq], [], specs=())
    assert empty_eval["pass_rate_pct"] == 100.0

    # Evaluate PASS, SKIPPED, ERROR, shape mismatch, rerun drift, and value mismatch
    full_specs: tuple[ljd.WorkloadSpec, ...] = (
        *specs,
        {
            "name": "w_shape",
            "category": "shape",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": "",
        },
        {
            "name": "w_nondet",
            "category": "det",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": "",
        },
        {
            "name": "w_val_diff",
            "category": "val",
            "min_devices": 1,
            "atol": 1e-5,
            "rtol": 1e-5,
            "stmt": "",
        },
    )

    def _make_pass(
        lbl: str, val_nondet: float, rs_val: float, rs_shape: list[int]
    ) -> ljd.WorkerPassReport:
        """Constructs a synthetic `WorkerPassReport` for differential branch testing.

        Args:
            lbl: Pass label.
            val_nondet: Value emitted for `w_nondet`.
            rs_val: Value emitted for `w_val_diff`.
            rs_shape: Shape emitted for `w_shape`.

        Returns:
            Synthetic `WorkerPassReport`.
        """
        return {
            "label": lbl,
            "jax_version": "0.6.2",
            "device_count": 1,
            "device_kinds": ["TPU v4"],
            "maps": {"libtpu_paths": [], "accel_mapping_count": 0, "maps_isolated": True},
            "accel_owned_during": {"accel0": "1"},
            "workloads": {
                "w_pass": {
                    "status": "OK",
                    "values": [1.0, 2.0],
                    "shape": [2],
                    "duration_ms": 1.0,
                    "error": "",
                },
                "w_skip": {
                    "status": "SKIPPED",
                    "values": [],
                    "shape": [],
                    "duration_ms": 0.0,
                    "error": "skip",
                },
                "w_err": {
                    "status": "ERROR",
                    "values": [],
                    "shape": [],
                    "duration_ms": 0.5,
                    "error": "boom",
                },
                "w_shape": {
                    "status": "OK",
                    "values": [1.0, 2.0],
                    "shape": rs_shape,
                    "duration_ms": 1.0,
                    "error": "",
                },
                "w_nondet": {
                    "status": "OK",
                    "values": [val_nondet],
                    "shape": [1],
                    "duration_ms": 1.0,
                    "error": "",
                },
                "w_val_diff": {
                    "status": "OK",
                    "values": [rs_val],
                    "shape": [1],
                    "duration_ms": 1.0,
                    "error": "",
                },
            },
        }

    og_p1 = _make_pass("og_1", 1.0, 1.0, [2])
    og_p2 = _make_pass("og_2", 1.0, 1.0, [2])
    rs_p1 = _make_pass("rs_1", 1.0, 9.0, [1, 2])
    rs_p2 = _make_pass("rs_2", 5.0, 9.0, [1, 2])
    summary = ljd.evaluate_differential_passes(
        [og_p1, og_p2],
        [rs_p1, rs_p2],
        [{"before": {"accel0": "0"}, "after": {"accel0": "0"}}],
        specs=full_specs,
    )
    assert summary["passed_workloads"] == 1
    assert summary["skipped_workloads"] == 1
    assert summary["failed_workloads"] == 4


def test_spawn_worker_orchestrator_and_cli_entrypoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests `spawn_isolated_worker`, `run_orchestrator`, `main`, and `__main__` execution.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    fake_worker = tmp_path / "fake_worker_script.py"
    fake_worker.write_text(
        _NL.join(
            [
                "import json, sys",
                "from pathlib import Path",
                "kv = dict(a.lstrip('-').split('=', 1) for a in sys.argv[1:] if '=' in a)",
                "if kv['label'] == 'fail_me':",
                "    sys.exit(2)",
                "Path(kv['worker-json']).write_text(json.dumps({",
                "  'label': kv['label'], 'jax_version': '0.6.2', 'device_count': 4,",
                "  'device_kinds': ['TPU v4'],",
                "  'maps': {'libtpu_paths': [], 'accel_mapping_count': 4, 'maps_isolated': True},",
                "  'accel_owned_during': {'accel0': '1'}, 'workloads': {}",
                "}), encoding='utf-8')",
            ]
        ),
        encoding="utf-8",
    )
    fake_lib = tmp_path / "libtpu.so"
    fake_lib.write_text("so", encoding="utf-8")

    rep_def, _ = ljd.spawn_isolated_worker(
        sys.executable, fake_worker, "og_1", "default", sysfs_accel_glob=str(tmp_path / "none*")
    )
    assert rep_def["label"] == "og_1"
    rep_cpu, _ = ljd.spawn_isolated_worker(
        sys.executable, fake_worker, "og_cpu", "cpu", sysfs_accel_glob=str(tmp_path / "none*")
    )
    assert rep_cpu["label"] == "og_cpu"
    fake_dylib = tmp_path / "libtpu.dylib"
    fake_dylib.write_text("dylib", encoding="utf-8")
    rep_dylib, _ = ljd.spawn_isolated_worker(
        sys.executable,
        fake_worker,
        "rs_dylib",
        str(fake_dylib),
        sysfs_accel_glob=str(tmp_path / "none*"),
    )
    assert rep_dylib["label"] == "rs_dylib"
    rep_lib, _ = ljd.spawn_isolated_worker(
        sys.executable,
        fake_worker,
        "rs_1",
        str(fake_lib),
        sysfs_accel_glob=str(tmp_path / "none*"),
        include_llm_scale=True,
        warm_runs=3,
    )
    assert rep_lib["label"] == "rs_1"
    rep_mx, _ = ljd.spawn_isolated_worker(
        sys.executable,
        fake_worker,
        "rs_mx",
        str(fake_lib),
        sysfs_accel_glob=str(tmp_path / "none*"),
        include_ironwood_mx=True,
    )
    assert rep_mx["label"] == "rs_mx"
    rep_probe_16m, _ = ljd.spawn_isolated_worker(
        sys.executable,
        fake_worker,
        "probe_16m",
        str(fake_lib),
        sysfs_accel_glob=str(tmp_path / "none*"),
        probe_16m_rows=4096,
    )
    assert rep_probe_16m["label"] == "probe_16m"

    with pytest.raises(RuntimeError, match="fail_me"):
        ljd.spawn_isolated_worker(
            sys.executable,
            fake_worker,
            "fail_me",
            None,
            sysfs_accel_glob=str(tmp_path / "none*"),
        )

    sample_pass: ljd.WorkerPassReport = {
        "label": "w",
        "jax_version": "0.6.2",
        "device_count": 4,
        "device_kinds": ["TPU v4"],
        "maps": {"libtpu_paths": [], "accel_mapping_count": 4, "maps_isolated": True},
        "accel_owned_during": {"accel0": "1"},
        "workloads": {
            spec["name"]: {
                "status": "OK",
                "values": [1.0],
                "shape": [1],
                "duration_ms": 0.1,
                "cold_ms": 0.1,
                "warm_median_ms": 0.02,
                "error": "",
            }
            for spec in ljd.get_workload_catalog(True)
        },
    }
    monkeypatch.setattr(ljd, "run_worker_pass", lambda **_kw: sample_pass)
    worker_out = tmp_path / "worker_out.json"
    assert ljd.main(["--worker-json", str(worker_out), "--label", "w"]) == 0
    assert json.loads(worker_out.read_text(encoding="utf-8"))["device_count"] == 4

    out_report = tmp_path / "results" / "jax_differential_report.json"
    monkeypatch.setattr(
        ljd,
        "spawn_isolated_worker",
        lambda _py, _sc, _lbl, _lib, **_kw: (
            sample_pass,
            {"before": {"accel0": "0"}, "after": {"accel0": "0"}},
        ),
    )
    assert (
        ljd.main(
            [
                "--rs-lib",
                str(fake_lib),
                "--rounds",
                "2",
                "--include-llm-scale",
                "--warm-runs",
                "3",
                "--output",
                str(out_report),
            ]
        )
        == 0
    )
    parsed_summary = json.loads(out_report.read_text(encoding="utf-8"))
    assert parsed_summary["failed_workloads"] == 0
    assert parsed_summary["total_workloads"] == len(ljd.get_workload_catalog(True))
    donated_spec = ljd.build_unelided_donated_sparsecore_spec(8192, 16, 3)
    assert donated_spec["name"] == "sparsecore_unelided_donated_adagrad_multistep"
    assert "donate_argnums=(0, 1)" in donated_spec["stmt"]

    sc16m_spec = ljd.build_sparsecore_16m_multi_table_spec(4096, 4)
    assert sc16m_spec["name"] == "sparsecore_16m_multi_table_adagrad"
    assert "warm_stmt" in sc16m_spec
    mx_specs = ljd.get_workload_catalog(include_llm_scale=False, include_ironwood_mx=True)
    assert len(mx_specs) == len(ljd.WORKLOAD_CATALOG) + len(ljd.IRONWOOD_MX_WORKLOAD_CATALOG)
    both_specs = ljd.get_workload_catalog(include_llm_scale=True, include_ironwood_mx=True)
    assert len(both_specs) == (
        len(ljd.WORKLOAD_CATALOG)
        + len(ljd.LLM_SCALE_WORKLOAD_CATALOG)
        + len(ljd.IRONWOOD_MX_WORKLOAD_CATALOG)
    )

    sc16m_ok_pass: ljd.WorkerPassReport = {
        "label": "rs_sc16m",
        "jax_version": "0.12.1",
        "device_count": 4,
        "device_kinds": ["TPU v6 lite"],
        "maps": {"libtpu_paths": [], "accel_mapping_count": 4, "maps_isolated": True},
        "accel_owned_during": {"accel0": "1"},
        "workloads": {
            "sparsecore_16m_multi_table_adagrad": {
                "status": "OK",
                "values": [0.1, 0.2, 0.3, 0.4],
                "shape": [4],
                "duration_ms": 12.0,
                "cold_ms": 12.0,
                "warm_median_ms": 0.312,
                "error": "",
            }
        },
    }
    sc16m_out = tmp_path / "sc16m.json"
    sc16m_rep = ljd.run_sparsecore_16m_differential_probe(
        rs_lib=str(fake_lib),
        sku="v6e-4",
        rows_per_table=4096,
        output_path=sc16m_out,
        spawner=lambda _py, _sc, _lbl, _lib: (
            sc16m_ok_pass,
            {"before": {"accel0": "0"}, "after": {"accel0": "0"}},
        ),
    )
    assert sc16m_rep["parity_passed"] is True
    assert sc16m_rep["rs_warm_ms"] == 0.312

    sc16m_err_pass: ljd.WorkerPassReport = {
        **sc16m_ok_pass,
        "workloads": {},
    }
    sc16m_err_rep = ljd.run_sparsecore_16m_differential_probe(
        rs_lib=str(fake_lib),
        sku="v4-8",
        rows_per_table=4096,
        output_path=sc16m_out,
        spawner=lambda _py, _sc, _lbl, _lib: (
            sc16m_err_pass,
            {"before": {"accel0": "0"}, "after": {"accel0": "0"}},
        ),
    )
    assert sc16m_err_rep["parity_passed"] is False

    # Exercise default `_probe_spawner`, `--worker-probe-16m-rows`, and `--sparsecore-16m-output`
    monkeypatch.setattr(
        ljd,
        "spawn_isolated_worker",
        lambda _py, _sc, _lbl, _lib, **_kw: (
            sc16m_ok_pass,
            {"before": {"accel0": "0"}, "after": {"accel0": "0"}},
        ),
    )
    sc16m_default_spawner = ljd.run_sparsecore_16m_differential_probe(
        rs_lib=str(fake_lib),
        sku="v6e-4",
        rows_per_table=4096,
        output_path=sc16m_out,
    )
    assert sc16m_default_spawner["parity_passed"] is True

    assert (
        ljd.main(
            [
                "--worker-json",
                str(worker_out),
                "--worker-probe-16m-rows",
                "4096",
            ]
        )
        == 0
    )
    assert (
        ljd.main(
            [
                "--worker-json",
                str(worker_out),
                "--include-ironwood-mx",
            ]
        )
        == 0
    )
    monkeypatch.setattr(
        ljd,
        "spawn_isolated_worker",
        lambda _py, _sc, _lbl, _lib, **_kw: (
            {
                **sample_pass,
                "workloads": {**sample_pass["workloads"], **sc16m_ok_pass["workloads"]},
            },
            {"before": {"accel0": "0"}, "after": {"accel0": "0"}},
        ),
    )
    assert (
        ljd.main(
            [
                "--rs-lib",
                str(fake_lib),
                "--output",
                str(out_report),
                "--sparsecore-16m-output",
                str(sc16m_out),
                "--sku",
                "v6e-4",
            ]
        )
        == 0
    )
    monkeypatch.setattr(
        ljd,
        "spawn_isolated_worker",
        lambda _py, _sc, _lbl, _lib, **_kw: (
            sample_pass,
            {"before": {"accel0": "0"}, "after": {"accel0": "0"}},
        ),
    )
    assert (
        ljd.main(
            [
                "--rs-lib",
                str(fake_lib),
                "--output",
                str(out_report),
                "--sparsecore-16m-output",
                str(sc16m_out),
            ]
        )
        == 1
    )

    first_name = ljd.WORKLOAD_CATALOG[0]["name"]
    bad_workloads = dict(sample_pass["workloads"])
    bad_workloads[first_name] = {
        "status": "ERROR",
        "values": [],
        "shape": [],
        "duration_ms": 0.1,
        "error": "err",
    }
    bad_pass: ljd.WorkerPassReport = {
        "label": "rs_1",
        "jax_version": "0.6.2",
        "device_count": 4,
        "device_kinds": ["TPU v4"],
        "maps": {"libtpu_paths": [], "accel_mapping_count": 4, "maps_isolated": True},
        "accel_owned_during": {"accel0": "1"},
        "workloads": bad_workloads,
    }
    assert (
        ljd.run_orchestrator(
            rs_lib=str(fake_lib),
            rounds=1,
            output_path=out_report,
            spawner=lambda _py, _sc, lbl, _lib: (
                bad_pass if lbl.startswith("rs") else sample_pass,
                {"before": {"accel0": "0"}, "after": {"accel0": "0"}},
            ),
        )
        == 1
    )

    monkeypatch.setattr(sys, "argv", ["live_jax_differential.py", "--worker-json", str(worker_out)])
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda _name: types.SimpleNamespace(
            __version__="0.6.2",
            devices=lambda _b: [],
            Mesh=object,
            NamedSharding=object,
            PartitionSpec=object,
        ),
    )
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(Path(ljd.__file__).resolve()), run_name="__main__")
    assert exc_info.value.code == 0
