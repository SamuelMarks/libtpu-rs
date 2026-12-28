"""100% line, function, and branch coverage tests for `scripts/_benchmark_integrity.py` (§6)."""

from __future__ import annotations

import ctypes
import subprocess
import types
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from unittest import mock

import numpy as np
import numpy.typing as npt
import pytest

import libtpu
from scripts import _benchmark_integrity as bi
from scripts import live_framework_differential as lfd
from scripts import live_jax_differential as ljd
from scripts import update_benchmarks as ub
from scripts import virtual_tpu_cpu_benchmarks as vbench


class _FakeCdllOk:
    """Test double implementing `libtpu_rs_query_host_emulator_counters` with `code == 0`."""

    def __init__(self, gemm: int = 12, vm: int = 345) -> None:
        """Initializes fake host counter outputs.

        Args:
            gemm: Fake GEMM worker invocation count.
            vm: Fake host VM bundle execution count.
        """
        self._gemm = gemm
        self._vm = vm

        def _impl(g_ptr: ctypes._CArgObject, v_ptr: ctypes._CArgObject) -> bi._CBenchStatus:
            """Populates `g_ptr` and `v_ptr` via `ctypes` pointer `.contents`.

            Args:
                g_ptr: Pointer argument to `c_uint64` GEMM output.
                v_ptr: Pointer argument to `c_uint64` VM bundle output.

            Returns:
                Zero-status `_CBenchStatus`.
            """
            ctypes.cast(g_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = self._gemm
            ctypes.cast(v_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = self._vm
            return bi._CBenchStatus(code=0, _pad=0, message=None)

        self.libtpu_rs_query_host_emulator_counters = _impl


class _FakeCdllErr:
    """Test double implementing `libtpu_rs_query_host_emulator_counters` with `code != 0`."""

    def __init__(self) -> None:
        """Initializes failing C ABI status callback."""

        def _impl(_g_ptr: object, _v_ptr: object) -> bi._CBenchStatus:
            """Returns non-zero error status.

            Args:
                _g_ptr: Unused GEMM output pointer.
                _v_ptr: Unused VM output pointer.

            Returns:
                Non-zero `_CBenchStatus`.
            """
            return bi._CBenchStatus(code=3, _pad=0, message=None)

        self.libtpu_rs_query_host_emulator_counters = _impl


class _NoGetitemFlat:
    """Reshaped object lacking `__getitem__` to exercise `summarize_large_materialized_tensor`."""


class _NoGetitemLargeTensor:
    """Array-like double with `> 4096` elements whose `.reshape(-1)` lacks `__getitem__`."""

    def __init__(self) -> None:
        """Sets `(65, 65)` shape (`4225 > 4096`)."""
        self.shape = (65, 65)

    def reshape(self, _dim: int) -> _NoGetitemFlat:
        """Returns `_NoGetitemFlat` without `__getitem__`.

        Args:
            _dim: Flattened dimension (`-1`).

        Returns:
            `_NoGetitemFlat` instance.
        """
        return _NoGetitemFlat()


class _WeirdItemElem:
    """Scalar element double whose `.item()` returns a non-numeric string."""

    def item(self) -> str:
        """Returns non-numeric string sentinel.

        Returns:
            String `"nan_str"`.
        """
        return "nan_str"


class _MixedFlatSeq:
    """Indexable flat sequence returning both raw floats and `_WeirdItemElem` instances."""

    def __getitem__(self, idx: int) -> object:
        """Returns a raw `float` on even indices and `_WeirdItemElem` on odd indices.

        Args:
            idx: Flat element index.

        Returns:
            Raw `float` or `_WeirdItemElem`.
        """
        return float(idx) if idx % 2 == 0 else _WeirdItemElem()


class _MixedLargeTensor:
    """Large array double exercising both raw-scalar and non-numeric `.item()` branches."""

    def __init__(self) -> None:
        """Sets `(65, 65)` shape (`4225 > 4096`)."""
        self.shape = (65, 65)

    def reshape(self, _dim: int) -> _MixedFlatSeq:
        """Returns `_MixedFlatSeq`.

        Args:
            _dim: Flattened dimension (`-1`).

        Returns:
            `_MixedFlatSeq` instance.
        """
        return _MixedFlatSeq()


class _NumpyReadyArray:
    """NumPy array wrapper supporting JAX-style `.astype(...)` and `.block_until_ready()`."""

    def __init__(self, arr: npt.NDArray[np.float64]) -> None:
        """Wraps a NumPy ndarray.

        Args:
            arr: Underlying NumPy array.
        """
        self.arr: npt.NDArray[np.float64] = arr
        self.shape = arr.shape
        self.dtype = arr.dtype

    def astype(self, dt: npt.DTypeLike) -> _NumpyReadyArray:
        """Casts backing array to `dt` (`float32` for `bfloat16` stand-in).

        Args:
            dt: Target dtype.

        Returns:
            Wrapped cast array.
        """
        return _NumpyReadyArray(self.arr.astype(dt).astype(np.float64))

    def reshape(self, *dims: int) -> _NumpyReadyArray:
        """Reshapes backing array.

        Args:
            *dims: Target dimensions.

        Returns:
            Wrapped reshaped array.
        """
        return _NumpyReadyArray(self.arr.reshape(*dims))

    def block_until_ready(self) -> _NumpyReadyArray:
        """No-op device synchronization stand-in.

        Returns:
            Self reference.
        """
        return self

    def tolist(self) -> object:
        """Converts backing array to nested Python lists.

        Returns:
            Python list representation.
        """
        return self.arr.tolist()

    def __getitem__(self, idx: int) -> object:
        """Indexes backing array.

        Args:
            idx: Element index.

        Returns:
            Indexed scalar/subarray.
        """
        return self.arr[idx]

    def __add__(self, other: _NumpyReadyArray | float) -> _NumpyReadyArray:
        """Elementwise addition.

        Args:
            other: Scalar or `_NumpyReadyArray`.

        Returns:
            Wrapped sum.
        """
        rhs = other.arr if isinstance(other, _NumpyReadyArray) else other
        return _NumpyReadyArray(self.arr + rhs)

    def __sub__(self, other: _NumpyReadyArray | float) -> _NumpyReadyArray:
        """Elementwise subtraction.

        Args:
            other: Scalar or `_NumpyReadyArray`.

        Returns:
            Wrapped difference.
        """
        rhs = other.arr if isinstance(other, _NumpyReadyArray) else other
        return _NumpyReadyArray(self.arr - rhs)

    def __mul__(self, other: _NumpyReadyArray | float) -> _NumpyReadyArray:
        """Elementwise multiplication.

        Args:
            other: Scalar or `_NumpyReadyArray`.

        Returns:
            Wrapped product.
        """
        rhs = other.arr if isinstance(other, _NumpyReadyArray) else other
        return _NumpyReadyArray(self.arr * rhs)

    def __mod__(self, other: _NumpyReadyArray | float) -> _NumpyReadyArray:
        """Elementwise modulo.

        Args:
            other: Scalar divisor.

        Returns:
            Wrapped remainder.
        """
        rhs = other.arr if isinstance(other, _NumpyReadyArray) else other
        return _NumpyReadyArray(self.arr % rhs)


def test_init_args_sanitization_and_env_enforcement() -> None:
    """Verifies `sanitize_and_enforce_benchmark_init_args` and env memoization checks."""
    for bad_flag in (
        "--xla_tpu_enable_pure_output_memoization",
        "--xla_tpu_enable_pure_output_memoization=true",
        "--xla_tpu_enable_pure_output_memoization=1",
        "--tpu_driver_mode=auto --xla_tpu_enable_pure_output_memoization=TRUE",
    ):
        with pytest.raises(ValueError, match="Benchmark integrity violation"):
            bi.sanitize_and_enforce_benchmark_init_args(bad_flag)

    clean_rs = bi.sanitize_and_enforce_benchmark_init_args(
        "--tpu_driver_mode=auto --xla_tpu_enable_pure_output_memoization=false "
        "--xla_tpu_disable_dead_output_elision=false",
        require_unelided=True,
        is_official_libtpu=False,
    )
    assert clean_rs == (
        "--tpu_driver_mode=auto "
        "--xla_tpu_enable_pure_output_memoization=false "
        "--xla_tpu_disable_dead_output_elision=true"
    )

    clean_keep_elision = bi.sanitize_and_enforce_benchmark_init_args(
        "--xla_tpu_enable_pure_output_memoization=0 --xla_tpu_disable_dead_output_elision=false",
        require_unelided=False,
        is_official_libtpu=False,
    )
    assert clean_keep_elision == (
        "--xla_tpu_disable_dead_output_elision=false --xla_tpu_enable_pure_output_memoization=false"
    )

    clean_og_empty: dict[str, str] = {
        "LIBTPU_INIT_ARGS": "--xla_tpu_enable_pure_output_memoization=false"
    }
    bi.enforce_benchmark_env_no_memoization(
        clean_og_empty, require_unelided=False, is_official_libtpu=True
    )
    assert "LIBTPU_INIT_ARGS" not in clean_og_empty

    clean_og_unelided: dict[str, str] = {
        "LIBTPU_INIT_ARGS": "--xla_tpu_disable_dead_output_elision=true --xla_tpu_spmd_debug=false"
    }
    bi.enforce_benchmark_env_no_memoization(
        clean_og_unelided, require_unelided=True, is_official_libtpu=True
    )
    assert clean_og_unelided["LIBTPU_INIT_ARGS"] == "--xla_tpu_spmd_debug=false"


def test_classification_tflops_counters_and_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies Category A/B classification, TFLOP/s guards, C ABI counters, and `getrusage` deltas.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    assert bi.classify_contraction_workload("chained_8x_matmul_8192x8192_bf16_full") == (
        bi.CATEGORY_A_LABEL
    )
    assert bi.classify_contraction_workload("custom_op", bi.CATEGORY_A_LABEL) == bi.CATEGORY_A_LABEL
    assert bi.classify_contraction_workload("llm_gemm_16384_bf16") == bi.CATEGORY_B_LABEL
    assert bi.classify_contraction_workload("custom_slice", bi.CATEGORY_B_LABEL) == (
        bi.CATEGORY_B_LABEL
    )
    assert bi.classify_contraction_workload("scalar_0d_add_sin") == bi.GENERAL_CATEGORY_LABEL

    # Category B elided workloads must NEVER report full-matrix TFLOP/s
    assert bi.compute_unelided_tflops("llm_gemm_16384_bf16", 1.44, explicit_flops=10**15) == 0.0
    assert bi.compute_unelided_tflops("matmul_8192x8192_bf16_full", 0.0) == 0.0
    assert bi.compute_unelided_tflops("unknown_non_gemm", 10.0) == 0.0
    assert bi.compute_unelided_tflops("chained_8x_matmul_8192x8192_bf16_full", 1000.0) == round(
        float(16 * (8192**3)) / 1.0e12, 4
    )
    assert bi.compute_unelided_tflops("custom_full", 1000.0, explicit_flops=2_000_000_000_000) == (
        2.0
    )

    # Host emulator counter branches
    assert bi.query_host_emulator_counters(cdll_override=_FakeCdllOk(42, 99)) == (42, 99)
    assert bi.query_host_emulator_counters(cdll_override=_FakeCdllErr()) == (0, 0)
    assert bi.query_host_emulator_counters(cdll_override=object()) == (0, 0)

    monkeypatch.delenv("TPU_LIBRARY_PATH", raising=False)
    assert bi.query_host_emulator_counters() == (0, 0)

    bad_so = tmp_path / "not_an_elf.so"
    bad_so.write_text("corrupt", encoding="utf-8")
    monkeypatch.setenv("TPU_LIBRARY_PATH", str(bad_so))
    assert bi.query_host_emulator_counters() == (0, 0)

    real_lib = libtpu.get_library_path()
    monkeypatch.setenv("TPU_LIBRARY_PATH", real_lib)
    gemm_now, vm_now = bi.query_host_emulator_counters()
    assert gemm_now >= 0 and vm_now >= 0

    snap0 = bi.sample_rusage_and_counters(include_children=False, cdll_override=_FakeCdllOk(10, 20))
    snap1 = bi.sample_rusage_and_counters(include_children=True, cdll_override=_FakeCdllOk(15, 50))
    with mock.patch.object(bi, "_RESOURCE_MOD", None):
        snap_nt = bi.sample_rusage_and_counters(
            include_children=False, cdll_override=_FakeCdllOk(20, 60)
        )
    assert len(snap0) == 5 and len(snap1) == 5 and len(snap_nt) == 5

    assert bi.resolve_worker_provenance(is_official_libtpu=True) == (
        "OfficialLibtpuDriver",
        "PhysicalAsicTensorCore",
    )
    pci_rs, comp_rs = bi.resolve_worker_provenance(is_official_libtpu=False)
    assert isinstance(pci_rs, str) and isinstance(comp_rs, str)

    with mock.patch(
        "libtpu.sdk.diagnostics.query_pci_attachment",
        side_effect=RuntimeError("unloaded"),
    ):
        assert bi.resolve_worker_provenance(is_official_libtpu=False) == (
            "OfflineUnattached",
            "HostCpuSimdRuntime",
        )

    delta_cat_a = bi.compute_telemetry_delta(
        (1.0, 0.1, 0.05, 10, 100),
        (2.0, 33.1, 0.05, 18, 260),
        is_official_libtpu=False,
        workload_name="chained_8x_matmul_8192x8192_bf16_full",
        warm_median_ms=1000.0,
    )
    assert delta_cat_a["busy_host_cores"] == 33.0
    assert delta_cat_a["host_gemm_worker_invocations_delta"] == 8
    assert delta_cat_a["host_vm_bundle_executions_delta"] == 160
    assert delta_cat_a["contraction_category"] == bi.CATEGORY_A_LABEL
    assert delta_cat_a["sustained_tflops"] > 8.7

    delta_gen = bi.compute_telemetry_delta(
        (1.0, 0.1, 0.05, 5, 10),
        (1.5, 0.2, 0.05, 5, 10),
        is_official_libtpu=True,
        workload_name="scalar_0d_add_sin",
        warm_median_ms=None,
    )
    assert delta_gen["sustained_tflops"] == 0.0
    assert delta_gen["compute_provenance"] == "PhysicalAsicTensorCore"


def test_large_tensor_digest_and_category_a_catalog_execution() -> None:
    """Verifies `summarize_large_materialized_tensor` and Category A rotating-input execution."""
    assert bi.summarize_large_materialized_tensor(12.5) is None
    assert bi.summarize_large_materialized_tensor(np.array(3.0)) is None
    assert bi.summarize_large_materialized_tensor(np.zeros((16, 16), dtype=np.float32)) is None
    assert bi.summarize_large_materialized_tensor(_NoGetitemLargeTensor()) is None

    mixed_digest = bi.summarize_large_materialized_tensor(_MixedLargeTensor(), sample_points=4)
    assert mixed_digest is not None
    assert mixed_digest[1] == [65, 65]
    assert len(mixed_digest[0]) == 4

    big_np = np.arange(80 * 80, dtype=np.float32).reshape(80, 80)
    vals, shape = ljd.normalize_array_output(big_np)
    assert shape == [80, 80]
    assert len(vals) == 64

    cat_no_chain = bi.build_category_a_unelided_gemm_catalog(
        dims=(8,), include_chained_8x_8192=False
    )
    assert [s["name"] for s in cat_no_chain] == ["matmul_8x8_bf16_full"]

    cat_with_chain = bi.build_category_a_unelided_gemm_catalog(
        dims=(8,), include_chained_8x_8192=True, chained_dim=8
    )
    assert [s["name"] for s in cat_with_chain] == [
        "matmul_8x8_bf16_full",
        "chained_8x_matmul_8x8_bf16_full",
    ]
    default_chain = bi.build_chained_8x_matmul_bf16_full_spec(8192)
    assert default_chain["name"] == "chained_8x_matmul_8192x8192_bf16_full"

    # Execute both specs with a NumPy-backed `jax`/`jnp` namespace across 3 rotating warm steps
    fake_jnp = types.SimpleNamespace(
        int32=np.int32,
        float32=np.float32,
        bfloat16=np.float32,
        arange=lambda n, dtype=np.int32: _NumpyReadyArray(
            np.arange(n, dtype=dtype).astype(np.float64)
        ),
        matmul=lambda a, b, **_kw: _NumpyReadyArray(np.matmul(a.arr, b.arr)),
    )
    fake_jax = types.SimpleNamespace(jit=lambda fn: fn)
    for spec in cat_with_chain:
        out = ljd.execute_workload_spec(
            cast(ljd.WorkloadSpec, spec),
            {"jax": fake_jax, "jnp": fake_jnp},
            device_count=1,
            warm_runs=3,
        )
        assert out["status"] == "OK"
        assert out["shape"] == [8, 8]
        assert "telemetry" in out


def test_benchmark_scripts_reject_memoization_and_forward_full_gemm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies all 4 benchmark scripts reject pure-output memoization and propagate telemetry.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    full_catalog = ljd.get_workload_catalog(include_full_gemm=True)
    assert any(w["name"] == "chained_8x_matmul_8192x8192_bf16_full" for w in full_catalog)

    # Evaluate differential passes with and without `telemetry` keys present
    spec_min: ljd.WorkloadSpec = {
        "name": "s0",
        "category": "arithmetic",
        "min_devices": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
        "stmt": "out = 1.0",
    }
    p_no_tel: ljd.WorkerPassReport = {
        "label": "og_1",
        "jax_version": "0.12.2",
        "device_count": 1,
        "device_kinds": ["TPU v6 lite"],
        "maps": {"libtpu_paths": [], "accel_mapping_count": 0, "maps_isolated": True},
        "accel_owned_during": {},
        "workloads": {
            "s0": {
                "status": "OK",
                "values": [1.0],
                "shape": [],
                "duration_ms": 1.0,
                "error": "",
            }
        },
    }
    summary_no_tel = ljd.evaluate_differential_passes([p_no_tel], [p_no_tel], [], specs=(spec_min,))
    assert "og_telemetry" not in summary_no_tel["comparisons"][0]

    tel_sample = bi.compute_telemetry_delta(
        (0.0, 0.0, 0.0, 0, 0),
        (0.1, 0.05, 0.01, 1, 2),
        is_official_libtpu=False,
        workload_name="s0",
    )
    p_with_tel: ljd.WorkerPassReport = {
        "label": "rs_1",
        "jax_version": "0.12.2",
        "device_count": 1,
        "device_kinds": ["TPU v6 lite"],
        "maps": {"libtpu_paths": [], "accel_mapping_count": 0, "maps_isolated": True},
        "accel_owned_during": {},
        "workloads": {
            "s0": {
                "status": "OK",
                "values": [1.0],
                "shape": [],
                "duration_ms": 1.0,
                "telemetry": tel_sample,
                "error": "",
            }
        },
    }
    summary_with_tel = ljd.evaluate_differential_passes(
        [p_with_tel], [p_with_tel], [], specs=(spec_min,)
    )
    comp0 = summary_with_tel["comparisons"][0]
    assert comp0["og_telemetry"]["host_vm_bundle_executions_delta"] == 2
    assert comp0["rs_telemetry"]["host_gemm_worker_invocations_delta"] == 1

    # Verify `spawn_isolated_worker` forwards `--include-full-gemm`
    fake_rs = tmp_path / "libtpu.so"
    fake_rs.write_text("elf", encoding="utf-8")

    def _fake_subproc_run(
        cmd: Sequence[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        """Writes minimal WorkerPassReport JSON when `--include-full-gemm` is present.

        Args:
            cmd: Worker command line.
            **kwargs: Subprocess keyword options including `env`.

        Returns:
            Zero-exit `CompletedProcess`.
        """
        assert "--include-full-gemm" in cmd
        child_env = kwargs.get("env")
        assert isinstance(child_env, dict)
        assert "--xla_tpu_disable_dead_output_elision=true" in child_env["LIBTPU_INIT_ARGS"]
        for tok in cmd:
            if tok.startswith("--worker-json="):
                Path(tok.split("=", 1)[1]).write_text(
                    '{"label":"rs_1","jax_version":"0.12.2","device_count":1,'
                    '"device_kinds":["TPU"],"maps":{"libtpu_paths":[],"accel_mapping_count":0,'
                    '"maps_isolated":true},"accel_owned_during":{},"workloads":{}}',
                    encoding="utf-8",
                )
        return subprocess.CompletedProcess(list(cmd), 0, "", "")

    with mock.patch("scripts.live_jax_differential.subprocess.run", side_effect=_fake_subproc_run):
        rep_full, _ = ljd.spawn_isolated_worker(
            "python3",
            Path(ljd.__file__),
            "rs_1",
            str(fake_rs),
            sysfs_accel_glob=str(tmp_path / "no_accel*"),
            include_full_gemm=True,
        )
        assert rep_full["jax_version"] == "0.12.2"

    # `SubprocessRunRecord` `to_dict()` without telemetry (`telemetry=None`)
    bare_rec = lfd.SubprocessRunRecord(
        label="rs",
        library_path="/lib.so",
        loaded_maps_library="unmapped",
        maps_isolated=True,
        owned_before={},
        owned_after={},
        ownership_released_cleanly=True,
        framework_version="0.12.2",
        backend_mode="live",
        device_count=1,
        device_kind="TPU",
        loss_history=(1.0,),
        max_abs_diff_vs_ref=0.0,
        cold_compile_ms=1.0,
        warm_step_median_ms=0.5,
        all_checks_passed=True,
        telemetry=None,
    )
    assert "telemetry" not in bare_rec.to_dict()

    # Now set forbidden memoization flag and verify all 4 scripts reject it!
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_enable_pure_output_memoization=true")

    with pytest.raises(ValueError, match="Benchmark integrity violation"):
        ljd.spawn_isolated_worker("python3", Path(ljd.__file__), "rs_1", str(fake_rs))

    with pytest.raises(lfd.FrameworkDifferentialError, match="Benchmark integrity violation"):
        lfd.run_single_framework_pass(
            framework="jax",
            label="libtpu_rs_0_0_54",
            python_bin="python3",
            library_path=str(fake_rs),
            repo_root=tmp_path,
        )

    with pytest.raises(ValueError, match="Benchmark integrity violation"):
        vbench.build_isolated_child_env(backend="emulated_tpu")

    with pytest.raises(ub.BenchmarkUpdateError, match="Benchmark integrity violation"):
        ub.run_local_microbenchmarks(iterations=1, warmup=0)

    assert ub.main(["--run-emulated-tpu-local", "--iterations", "1"]) == 1


def test_provenance_normalization_and_chained_8x8192_summary_helpers() -> None:
    """Covers `normalize_compute_provenance_label`, telemetry extraction, and 8x8192 summaries."""
    assert bi.normalize_compute_provenance_label("PhysicalAsicTensorCore") == "physical_tpu_asic"
    assert bi.normalize_compute_provenance_label("physical_tpu_asic") == "physical_tpu_asic"
    assert bi.normalize_compute_provenance_label("WgpuComputeShader") == "wgpu_compute_shader"
    assert bi.normalize_compute_provenance_label("ExternalPjrtPluginProxy") == "external_pjrt_proxy"
    assert bi.normalize_compute_provenance_label("HostCpuSimdRuntime") == "host_cpu_simd"
    assert bi.normalize_compute_provenance_label("physical_mxu_asic") == "host_cpu_simd"
    assert bi.normalize_compute_provenance_label("") == "host_cpu_simd"

    assert bi.extract_workload_telemetry_summary({"name": "scalar_add"}) == {}
    elided_summary = bi.extract_workload_telemetry_summary(
        {
            "name": "llm_gemm_16384_bf16",
            "category": "llm_scale",
            "og_telemetry": {
                "compute_provenance": "PhysicalAsicTensorCore",
                "busy_host_cores": 1.825,
                "sustained_tflops": 999.0,
            },
            "rs_telemetry": None,
        }
    )
    assert elided_summary["og_compute_provenance"] == "physical_tpu_asic"
    assert elided_summary["rs_compute_provenance"] == "host_cpu_simd"
    assert elided_summary["og_busy_host_cores"] == 1.82
    assert elided_summary["rs_busy_host_cores"] == 0.0
    assert elided_summary["og_tflops"] == 0.0
    assert elided_summary["rs_tflops"] == 0.0

    cat_a_summary = bi.extract_workload_telemetry_summary(
        {
            "name": "chained_8x_matmul_8192x8192_bf16_full",
            "category": bi.CATEGORY_A_LABEL,
            "og_telemetry": None,
            "rs_telemetry": {
                "compute_provenance": "HostCpuSimdRuntime",
                "busy_host_cores": 33.412,
                "sustained_tflops": 1.3512,
                "flag": True,
            },
        }
    )
    assert cat_a_summary["rs_busy_host_cores"] == 33.41
    assert cat_a_summary["rs_tflops"] == 1.3512
    assert bi._num_from_mapping({"flag": True}, "flag") == 0.0

    assert bi.summarize_chained_8x8192_comparison([{"name": "other"}]) == {}
    chain_from_warm = bi.summarize_chained_8x8192_comparison(
        [
            {"name": "scalar_add", "og_duration_ms": 10.0, "rs_duration_ms": 2.0},
            {
                "name": "chained_8x_matmul_8192x8192_bf16_full",
                "og_duration_ms": 30.0,
                "rs_duration_ms": 6000.0,
                "og_warm_median_ms": 27.23,
                "rs_warm_median_ms": 6515.0,
                "og_busy_host_cores": 1.92,
                "rs_busy_host_cores": 33.15,
            },
        ]
    )
    assert chain_from_warm["og_chained_8x8192_tflops"] > 300.0
    assert 1.0 < chain_from_warm["rs_chained_8x8192_tflops"] < 2.0
    assert chain_from_warm["og_chained_8x8192_busy_cores"] == 1.92
    assert chain_from_warm["rs_chained_8x8192_busy_cores"] == 33.15

    cold_only_tbl = bi.format_workload_comparison_markdown_table(
        [
            {
                "name": "fast_op",
                "category": "arithmetic",
                "status": "PASS",
                "og_duration_ms": 20.0,
                "rs_duration_ms": 4.0,
                "max_abs_diff": 0.0,
            },
            {
                "name": "slow_op",
                "category": "arithmetic",
                "status": "PASS",
                "og_duration_ms": 4.0,
                "rs_duration_ms": 20.0,
                "max_abs_diff": 1.0e-7,
            },
        ]
    )
    assert "**5.00x**" in cold_only_tbl and "0.20x" in cold_only_tbl

    warm_no_tel_tbl = bi.format_workload_comparison_markdown_table(
        [
            {
                "name": "fallback_cold_dur",
                "category": "math",
                "status": "PASS",
                "og_duration_ms": 30.0,
                "rs_duration_ms": 5.0,
                "og_warm_median_ms": 2.0,
                "rs_warm_median_ms": 0.5,
                "max_abs_diff": 0.0,
            }
        ]
    )
    assert "**6.00x**" in warm_no_tel_tbl and "**4.00x**" in warm_no_tel_tbl

    warm_with_tel_tbl = bi.format_workload_comparison_markdown_table(
        [
            {
                "name": "scalar_0d_add_sin",
                "category": "arithmetic",
                "status": "PASS",
                "og_duration_ms": 28.0,
                "rs_duration_ms": 3.0,
                "og_cold_ms": 28.0,
                "rs_cold_ms": 3.0,
                "og_warm_median_ms": 0.20,
                "rs_warm_median_ms": 0.08,
                "og_compute_provenance": "physical_tpu_asic",
                "rs_compute_provenance": "host_cpu_simd",
                "og_busy_host_cores": 0.05,
                "rs_busy_host_cores": 1.10,
                "og_tflops": 0.0,
                "rs_tflops": 0.0,
                "max_abs_diff": 0.0,
            },
            {
                "name": "chained_8x_matmul_8192x8192_bf16_full",
                "category": bi.CATEGORY_A_LABEL,
                "status": "PASS",
                "og_duration_ms": 20.0,
                "rs_duration_ms": 80.0,
                "og_cold_ms": 800.0,
                "rs_cold_ms": 8.0,
                "og_warm_median_ms": 20.716,
                "rs_warm_median_ms": 906.552,
                "og_compute_provenance": "physical_tpu_asic",
                "rs_compute_provenance": "host_cpu_simd",
                "og_busy_host_cores": 0.03,
                "rs_busy_host_cores": 49.67,
                "og_tflops": 424.6038,
                "rs_tflops": 9.7028,
                "max_abs_diff": 0.0,
            },
        ]
    )
    assert "`physical_tpu_asic -> host_cpu_simd`" in warm_with_tel_tbl
    assert "| `—` |" in warm_with_tel_tbl
    assert "**424.60** / 9.70" in warm_with_tel_tbl

    mat_tbl_offline = bi.format_matrix_generations_markdown_table(
        [
            {
                "generation": "v5p-8",
                "hardware": "Google Cloud TPU (4x TPU v5p)",
                "total_workloads": 113,
                "passed_workloads": 113,
                "cold_geomean_speedup": 11.55,
                "warm_geomean_speedup": 1.74,
                "max_abs_diff": 7.2e-7,
                "og_chained_8x8192_tflops": 424.60,
                "og_chained_8x8192_busy_cores": 0.03,
                "rs_chained_8x8192_tflops": 9.70,
                "rs_chained_8x8192_busy_cores": 49.67,
                "h2d_gibs": 162.13,
                "ici_gbs": 125.20,
                "dispatch_provenance": "invalid_non_mapping",
                "og_accel_vmas": 32,
                "rs_accel_vmas": 8,
                "device_owned_handoff_clean": True,
            },
            {
                "generation": "v4-8",
                "hardware": "Google Cloud TPU (4x TPU v4)",
                "total_workloads": 107,
                "passed_workloads": 106,
                "cold_wins": 105,
                "warm_wins": 104,
                "cold_geomean_speedup": 8.53,
                "warm_geomean_speedup": 6.74,
                "max_abs_diff": 9.5e-7,
                "unelided_tflops": 1.38,
                "h2d_gibs": 0.0,
                "ici_gbs": 0.0,
                "dispatch_provenance": {"dispatch_mode": "host_cpu_simd"},
                "og_accel_vmas": 32,
                "rs_accel_vmas": 8,
                "device_owned_handoff_clean": False,
            },
        ],
        1.5698,
    )
    assert "**424.60** (`0.03`c)" in mat_tbl_offline
    assert "9.70 (`49.67`c)" in mat_tbl_offline
    assert "`106/107`" in mat_tbl_offline and "`FAIL`" in mat_tbl_offline
    assert "`v7x-offline`" in mat_tbl_offline

    mat_tbl_live_v7x = bi.format_matrix_generations_markdown_table(
        [
            {
                "generation": "tpu7x-8",
                "hardware": "Google Cloud TPU (4x TPU7x)",
                "total_workloads": 113,
                "passed_workloads": 113,
                "cold_wins": 113,
                "warm_wins": 113,
                "cold_geomean_speedup": 10.0,
                "warm_geomean_speedup": 2.0,
                "max_abs_diff": 0.0,
                "unelided_tflops": 8.0,
                "h2d_gibs": 200.0,
                "ici_gbs": 2000.0,
                "og_accel_vmas": 32,
                "rs_accel_vmas": 8,
                "device_owned_handoff_clean": True,
            }
        ],
        1.5698,
    )
    assert "`tpu7x-8`" in mat_tbl_live_v7x and "`v7x-offline`" not in mat_tbl_live_v7x
