"""Unit tests for Phase 2 CLI (`_cli_env`, `__main__`), SIMD diagnostics, and showcases."""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import runpy
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import numpy.typing as npt
import pytest

import examples.keras_tpu_showcase as root_keras_cli
import examples.llm_serving_tpu_showcase as root_serving_cli
import libtpu
import libtpu.__main__ as libtpu_main_mod
from libtpu import _cli_env
from libtpu.examples import ExampleRunConfig
from libtpu.examples import keras_tpu_showcase as keras_sc
from libtpu.examples import llm_serving_tpu_showcase as serving_sc
from libtpu.sdk import _simd_diagnostics as simd_diag
from libtpu.sdk import diagnostics

F32Array = npt.NDArray[np.float32]
I32Array = npt.NDArray[np.int32]


@pytest.fixture(autouse=True)
def _isolate_process_env_and_init_args() -> Iterator[None]:
    """Snapshots and restores `os.environ` and `libtpu` init args around every showcase test.

    Yields:
        `None` after snapshotting process environment state.
    """
    saved_init_args = libtpu.get_init_args()
    with mock.patch.dict(os.environ, clear=False):
        yield
    libtpu.set_init_args(saved_init_args)


class _CallableSimdQueryFn:
    """Typed callable stand-in mimicking a `ctypes` function pointer with `.argtypes`/`.restype`."""

    def __init__(
        self,
        handler: Callable[[object], simd_diag._CLibTpuCStatus],
    ) -> None:
        """Binds `handler` and exposes writable `argtypes` / `restype` attributes.

        Args:
            handler: Callback accepting an output struct pointer and returning `_CLibTpuCStatus`.
        """
        self.argtypes: object = None
        self.restype: object = None
        self._handler = handler

    def __call__(self, out_ptr: object) -> simd_diag._CLibTpuCStatus:
        """Invokes the bound C ABI callback stand-in.

        Args:
            out_ptr: Output `_CHostSimdCapabilities` pointer argument.

        Returns:
            Populated `_CLibTpuCStatus` return structure.
        """
        return self._handler(out_ptr)


class _FakeCdllSuccess:
    """Mock CDLL exposing `libtpu_rs_query_host_simd_capabilities` returning `code == 0`."""

    def __init__(self, *, backend_code: int = 2) -> None:
        """Initializes fake CDLL with configurable `execution_backend_code`.

        Args:
            backend_code: `1` for physical silicon or `2` for virtual emulator.
        """
        self._backend_code = backend_code
        self.libtpu_rs_query_host_simd_capabilities = _CallableSimdQueryFn(self._populate)

    def _populate(self, out_ptr: object) -> simd_diag._CLibTpuCStatus:
        """Populates `out_ptr` with deterministic capability fields.

        Args:
            out_ptr: `ctypes.byref(_CHostSimdCapabilities)` pointer.

        Returns:
            `_CLibTpuCStatus` with `code = 0`.
        """
        c_arg = ctypes.cast(
            _cast_void_ptr(out_ptr),
            ctypes.POINTER(simd_diag._CHostSimdCapabilities),
        )
        target = c_arg.contents
        target.simd_isa_level = 2
        target.physical_simd_isa_level = 2
        target.active_gemm_workers = 12
        target.virtual_chip_count = 4
        target.subteam_threads_per_chip = 3
        target.packed_panel_cache_entries = 8
        target.packed_panel_cache_hits = 64
        target.packed_panel_cache_misses = 4
        target.emulated_hbm_quota_bytes = 32 * 1024**3
        target.emulated_hbm_peak_bytes = 128 * 1024**2
        target.execution_backend_code = self._backend_code
        target.uses_fused_bf16_pair_gemm = 1
        return simd_diag._CLibTpuCStatus(code=0, _pad=0, message=None)


class _FakeCdllFailure:
    """Mock CDLL whose `libtpu_rs_query_host_simd_capabilities` returns non-zero status."""

    def __init__(self) -> None:
        """Binds failing callback."""
        self.libtpu_rs_query_host_simd_capabilities = _CallableSimdQueryFn(self._fail)

    def _fail(self, _out_ptr: object) -> simd_diag._CLibTpuCStatus:
        """Returns non-zero status to exercise fallback path.

        Args:
            _out_ptr: Unused output pointer.

        Returns:
            `_CLibTpuCStatus` with `code = 3`.
        """
        return simd_diag._CLibTpuCStatus(code=3, _pad=0, message=None)


def _cast_void_ptr(out_ptr: object) -> ctypes.c_void_p:
    """Converts a `ctypes.byref(...)` argument object into `ctypes.c_void_p` without `type: ignore`.

    Args:
        out_ptr: Pointer-like object created by `ctypes.byref`.

    Returns:
        Equivalent `ctypes.c_void_p` address wrapper.
    """
    ptr_fn = ctypes.pythonapi.PyObject_AsReadBuffer
    _ = ptr_fn
    arr = (ctypes.c_void_p * 1)()
    fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda addr: arr.__setitem__(0, addr))
    fn(out_ptr)
    return ctypes.c_void_p(arr[0])


def test_simd_diagnostics_ffi_and_fallback_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Covers `_simd_diagnostics.py` across FFI hit, FFI failure, `OSError`, and architectures.

    Args:
        monkeypatch: Pytest environment/attribute patcher.
    """
    assert simd_diag.infer_fallback_simd_isa_level(
        "arm64",
        "--xla_tpu_host_isa=scalar_portable",
    ) == (0, 2)
    assert simd_diag.infer_fallback_simd_isa_level("x86_64", "--other=1") == (3, 3)
    assert simd_diag.infer_fallback_simd_isa_level(
        "riscv64",
        "--xla_tpu_host_isa=unknown",
    ) == (0, 0)

    gen, topo, quota = simd_diag.parse_init_args_topology_and_quota(
        "--tpu_generation=v5e --tpu_chips_per_host_bounds=2,2,1 "
        "--xla_tpu_emulated_hbm_limit_mib=512 --unrelated_flag=true"
    )
    assert (gen, topo, quota) == ("v5e", (2, 2, 1), 512 * 1024 * 1024)
    gen2, topo2, quota2 = simd_diag.parse_init_args_topology_and_quota(
        "--tpu_generation=unknown --tpu_chips_per_host_bounds=bad "
        "--xla_tpu_emulated_hbm_limit_mib=0"
    )
    assert (gen2, topo2, quota2) == ("v6e", (1, 1, 1), 32 * 1024**3)

    emu_caps = diagnostics.get_host_simd_capabilities(
        cdll_override=_FakeCdllSuccess(backend_code=2),
    )
    assert emu_caps["execution_backend"] == "EmulatedTpuCpuSimd"
    assert emu_caps["simd_isa_name"] == "aarch64_neon_bf16"
    assert emu_caps["packed_panel_cache_hits"] == 64

    phys_caps = diagnostics.get_host_simd_capabilities(
        cdll_override=_FakeCdllSuccess(backend_code=1),
    )
    assert phys_caps["execution_backend"] == "PhysicalTpuSilicon"

    fallback_caps = diagnostics.get_host_simd_capabilities(cdll_override=_FakeCdllFailure())
    assert fallback_caps["execution_backend"] == "EmulatedTpuCpuSimd"
    assert fallback_caps["virtual_chip_count"] >= 1

    # Default `cdll_override=None` loading real `libtpu` shared library
    monkeypatch.delenv("TPU_LIBRARY_PATH", raising=False)
    live_cdll_caps = diagnostics.get_host_simd_capabilities()
    assert live_cdll_caps["active_gemm_workers"] >= 1

    # `OSError` fallback when `TPU_LIBRARY_PATH` points to missing binary
    monkeypatch.setenv("TPU_LIBRARY_PATH", "/nonexistent/libtpu_missing.so")
    os_err_caps = diagnostics.get_host_simd_capabilities()
    assert os_err_caps["active_gemm_workers"] >= 1


def test_cli_env_validation_exports_formatting_and_main(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Covers `_cli_env.py`, `__main__.py`, and `libtpu.configure_library_path` new kwargs.

    Args:
        monkeypatch: Pytest environment patcher.
        capsys: Pytest stdout/stderr capture fixture.
    """
    assert _cli_env.validate_topology_string("2, 2, 1") == (2, 2, 1)
    with pytest.raises(ValueError, match="topology"):
        _cli_env.validate_topology_string("2,2")
    with pytest.raises(ValueError, match="topology"):
        _cli_env.validate_topology_string("2,0,1")

    merged = _cli_env.merge_libtpu_init_flags(
        "--keep_flag=true --tpu_generation=v4",
        generation="v6e",
        topology="2,2,1",
        emulated_hbm_limit_mib=256,
        virtual_chip_threads="auto",
        host_isa="scalar_portable",
    )
    assert "--keep_flag=true" in merged
    assert "--tpu_generation=v6e" in merged
    assert "--tpu_chips_per_host_bounds=2,2,1" in merged
    assert "--xla_tpu_emulated_hbm_limit_mib=256" in merged
    assert "--xla_tpu_virtual_chip_threads=auto" in merged
    assert "--xla_tpu_host_isa=scalar_portable" in merged
    assert "4" in _cli_env.merge_libtpu_init_flags("", virtual_chip_threads="4")

    with pytest.raises(ValueError, match="Unsupported TPU generation"):
        _cli_env.merge_libtpu_init_flags("", generation="v99")
    with pytest.raises(ValueError, match="emulated_hbm_limit_mib"):
        _cli_env.merge_libtpu_init_flags("", emulated_hbm_limit_mib=0)
    with pytest.raises(ValueError, match="virtual_chip_threads"):
        _cli_env.merge_libtpu_init_flags("", virtual_chip_threads="999")
    with pytest.raises(ValueError, match="Unsupported host_isa"):
        _cli_env.merge_libtpu_init_flags("", host_isa="sse2")

    preset_env = {"LIBTPU_PJRT_API_MINOR_VERSION": "99"}
    _cli_env.negotiate_jaxlib_pjrt_minor_in_env(preset_env)
    assert preset_env["LIBTPU_PJRT_API_MINOR_VERSION"] == "99"

    empty_env: dict[str, str] = {}
    with mock.patch(
        "importlib.metadata.version",
        side_effect=importlib.metadata.PackageNotFoundError("jaxlib"),
    ):
        _cli_env.negotiate_jaxlib_pjrt_minor_in_env(empty_env)
    assert "LIBTPU_PJRT_API_MINOR_VERSION" not in empty_env

    with mock.patch("importlib.metadata.version", return_value="0.4.30"):
        _cli_env.negotiate_jaxlib_pjrt_minor_in_env(empty_env)
    assert empty_env["LIBTPU_PJRT_API_MINOR_VERSION"] == "54"

    modern_env: dict[str, str] = {}
    with mock.patch("importlib.metadata.version", return_value="0.5.0"):
        _cli_env.negotiate_jaxlib_pjrt_minor_in_env(modern_env)
    assert "LIBTPU_PJRT_API_MINOR_VERSION" not in modern_env

    with pytest.raises(ValueError, match="Unsupported --for"):
        _cli_env.build_framework_env_exports(lambda: "/opt/libtpu.so", framework="caffe")

    with mock.patch("importlib.metadata.version", return_value="0.4.30"):
        keras_exports = _cli_env.build_framework_env_exports(
            lambda: "/opt/libtpu.so",
            framework="keras",
            generation="v6e",
            topology="2,2,1",
            base_env={"PJRT_TPU_LIBRARY_PATH": "/stale"},
        )
    assert keras_exports["KERAS_BACKEND"] == "jax"
    assert keras_exports["JAX_PLATFORMS"] == "tpu"
    assert keras_exports["LIBTPU_PJRT_API_MINOR_VERSION"] == "54"
    assert "--tpu_generation=v6e" in keras_exports["LIBTPU_INIT_ARGS"]

    tf_exports = _cli_env.build_framework_env_exports(
        lambda: "/opt/libtpu.so",
        framework="tensorflow",
        base_env={},
    )
    assert tf_exports["TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH"] == "/opt/libtpu.so"

    existing_tp_env: dict[str, str] = {"TPU_LIBRARY_PATH": "/existing/libtpu.dylib"}
    assert (
        _cli_env.apply_library_env_configuration(existing_tp_env, lambda: "/unused")
        == "/existing/libtpu.dylib"
    )

    for shell_name in ("sh", "fish", "powershell", "cmd", "json"):
        rendered = _cli_env.format_env_exports(keras_exports, shell=shell_name)
        assert "TPU_LIBRARY_PATH" in rendered
    with pytest.raises(ValueError, match="Unsupported --shell"):
        _cli_env.format_env_exports(keras_exports, shell="csh")

    monkeypatch.delenv("TPU_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("KERAS_BACKEND", raising=False)
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    cfg_path = libtpu.configure_library_path(
        for_keras=True,
        generation="v6e",
        topology="2,2,1",
        emulated_hbm_limit_mib=512,
        host_isa="auto",
    )
    assert os.path.basename(cfg_path).startswith(("libtpu", "tpu"))
    assert os.environ["KERAS_BACKEND"] == "jax"
    assert "--xla_tpu_emulated_hbm_limit_mib=512" in os.environ["LIBTPU_INIT_ARGS"]

    assert (
        _cli_env.main(
            ["--print-env", "--for=sglang-jax", "--generation=v6e", "--shell=json"],
            resolve_library_path=lambda: "/opt/libtpu.so",
        )
        == 0
    )
    parsed_env = json.loads(capsys.readouterr().out)
    assert parsed_env["JAX_PLATFORMS"] == "tpu"

    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    assert (
        _cli_env.main(
            ["--info-json", "--generation=v5e"],
            resolve_library_path=lambda: "/opt/libtpu.so",
        )
        == 0
    )
    info_json = json.loads(capsys.readouterr().out)
    assert info_json["pjrt_api_version"] == "0.119"
    assert info_json["pci_attachment"] in (
        "OfflineUnattached",
        "LinuxVfioPci",
        "LinuxGasketAccel",
    )
    assert info_json["compute_provenance"] in (
        "HostCpuSimdRuntime",
        "WgpuComputeShader",
        "ExternalPjrtPluginProxy",
        "PhysicalAsicTensorCore",
    )
    assert "LIBTPU_INIT_ARGS" not in os.environ

    # Verify `collect_runtime_info` fallback branch when `LIBTPU_REQUIRE_REAL_HARDWARE` is invalid:
    monkeypatch.setenv("LIBTPU_REQUIRE_REAL_HARDWARE", "bad_bool_for_info")
    fallback_info = _cli_env.collect_runtime_info(lambda: "/opt/libtpu.so", "0.0.54")
    assert fallback_info["pci_attachment"] == "OfflineUnattached"
    assert fallback_info["compute_provenance"] == "HostCpuSimdRuntime"
    monkeypatch.delenv("LIBTPU_REQUIRE_REAL_HARDWARE", raising=False)

    # Also test `--info` when `"LIBTPU_INIT_ARGS"` is NOT in `exports` (`prev_init is None`)
    assert _cli_env.main(["--info"], resolve_library_path=lambda: "/opt/libtpu.so") == 0
    assert "libtpu-rs v" in capsys.readouterr().out

    # And `--info` when `LIBTPU_INIT_ARGS` WAS set in `os.environ` (`prev_init is not None`)
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--tpu_generation=v6e")
    assert _cli_env.main(["--info"]) == 0
    assert "libtpu-rs v" in capsys.readouterr().out
    assert os.environ["LIBTPU_INIT_ARGS"] == "--tpu_generation=v6e"

    assert _cli_env.main(["--exec"], resolve_library_path=lambda: "/opt/libtpu.so") == 2
    _ = capsys.readouterr()
    child_check = "import os, sys; sys.exit(0 if 'TPU_LIBRARY_PATH' in os.environ else 5)"
    assert (
        _cli_env.main(
            ["--exec", "--", sys.executable, "-c", child_check],
            resolve_library_path=lambda: "/opt/libtpu.so",
        )
        == 0
    )
    assert (
        _cli_env.main(
            ["--exec", sys.executable, "-c", child_check],
            resolve_library_path=lambda: "/opt/libtpu.so",
        )
        == 0
    )

    main_file = Path(libtpu_main_mod.__file__).resolve()
    with (
        mock.patch.object(sys, "argv", ["libtpu", "--info-json"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        runpy.run_path(str(main_file), run_name="__main__")
    assert exc_info.value.code == 0
    _ = capsys.readouterr()


def _build_mock_keras_module(hidden_dim: int, *, empty_devices: bool = False) -> ModuleType:
    """Constructs a lightweight mock `keras` (`3.x`) module exercising `LiveKerasBackend`.

    Args:
        hidden_dim: Hidden dimension used by the test configuration.
        empty_devices: When `True`, returns `[]` from `distribution.list_devices()`.

    Returns:
        Synthetic `ModuleType` emulating `keras.mixed_precision`, `distribution`, and `Model`.
    """
    mod = ModuleType("keras")
    policy_state = {"policy": "float32"}
    weight_state: dict[str, npt.NDArray[np.float64]] = {
        "wg": np.zeros((hidden_dim, hidden_dim * 2), dtype=np.float64),
        "wu": np.zeros((hidden_dim, hidden_dim * 2), dtype=np.float64),
        "wd": np.zeros((hidden_dim * 2, hidden_dim), dtype=np.float64),
    }

    class _Policy:
        """Mock `keras.mixed_precision.Policy` object."""

        name = "float32"

    class _Scope:
        """Mock `keras.distribution.ModelParallel.scope()` context manager."""

        def __enter__(self) -> _Scope:
            """Enters mock distribution scope."""
            return self

        def __exit__(self, *_args: object) -> None:
            """Exits mock distribution scope.

            Args:
                *_args: Exception triple passed by `with` statement.
            """

    class _Dense:
        """Mock `keras.layers.Dense` layer tracking assigned master weights."""

        def __init__(self, _units: int, **_kw: object) -> None:
            """Initializes mock Dense layer.

            Args:
                _units: Output projection units.
                **_kw: Keyword options including `name`.
            """
            self._name = str(_kw.get("name", ""))

        def __call__(self, x: object) -> object:
            """Applies symbolic Dense call.

            Args:
                x: Symbolic input tensor token.
            """
            return x

        def set_weights(self, weights: list[F32Array]) -> None:
            """Stores master weights into `weight_state`.

            Args:
                weights: Single-element kernel weight list.
            """
            key = {"gate_proj": "wg", "up_proj": "wu", "down_proj": "wd"}[self._name]
            weight_state[key] = weights[0].astype(np.float64)

    class _Combiner:
        """Mock `keras.layers.Multiply` / `Add` symbolic combiner layer."""

        def __call__(self, xs: list[object]) -> object:
            """Combines symbolic inputs.

            Args:
                xs: List of symbolic tensor tokens.
            """
            return xs[0]

    class _Model:
        """Mock `keras.Model` evaluating the `bfloat16` SwiGLU reference."""

        def __init__(self, **_kw: object) -> None:
            """Initializes mock Keras model.

            Args:
                **_kw: Symbolic `inputs`, `outputs`, and `name`.
            """
            self._step = 0

        def compile(self, **_kw: object) -> None:
            """No-op mock `model.compile(...)`.

            Args:
                **_kw: Optimizer and loss keyword arguments.
            """

        def __call__(self, x_arr: F32Array, **_kw: object) -> F32Array:
            """Evaluates deterministic `bfloat16` SwiGLU forward pass.

            Args:
                x_arr: Input `float32` activation batch.
                **_kw: Optional `training` flag.
            """
            out = keras_sc.numpy_reference_keras_swiglu_block(
                x_arr.astype(np.float64),
                weight_state["wg"],
                weight_state["wu"],
                weight_state["wd"],
            )
            return out.astype(np.float32)

        def train_on_batch(self, _x: object, _y: object) -> float:
            """Simulates one decreasing-loss training step.

            Args:
                _x: Input batch array.
                _y: Target batch array.
            """
            self._step += 1
            return 0.5 / float(self._step)

    dev_list: list[str] = [] if empty_devices else ["tpu:0", "tpu:1", "tpu:2", "tpu:3"]
    mod.__dict__.update(
        {
            "__version__": "3.8.0",
            "mixed_precision": SimpleNamespace(
                dtype_policy=lambda: _Policy(),
                set_global_policy=lambda p: policy_state.__setitem__("policy", str(p)),
            ),
            "distribution": SimpleNamespace(
                list_devices=lambda: dev_list,
                DeviceMesh=lambda **_kw: object(),
                LayoutMap=lambda _mesh: {},
                ModelParallel=lambda **_kw: SimpleNamespace(scope=lambda: _Scope()),
            ),
            "Input": lambda **_kw: object(),
            "layers": SimpleNamespace(Dense=_Dense, Multiply=_Combiner, Add=_Combiner),
            "Model": _Model,
            "optimizers": SimpleNamespace(AdamW=lambda **_kw: object()),
        }
    )
    return mod


def test_keras_tpu_showcase_pjrt_fallback_live_mock_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Covers `keras_tpu_showcase.py` and `examples/keras_tpu_showcase.py` at 100% branch coverage.

    Args:
        tmp_path: Temporary directory for `.xplane.pb` trace output.
        capsys: Pytest stdout capture fixture.
    """
    cfg = ExampleRunConfig(
        steps=2,
        batch_size=4,
        hidden_dim=8,
        learning_rate=0.02,
        prefer_live_framework=False,
        configure_env=True,
        trace_dir=tmp_path / "keras_trace",
    )
    fb_metrics = keras_sc.run_keras_tpu_showcase(cfg)
    assert fb_metrics.backend_mode == "libtpu_pjrt_fallback"
    assert fb_metrics.all_checks_passed()

    cfg_1step = ExampleRunConfig(
        steps=1,
        batch_size=4,
        hidden_dim=8,
        prefer_live_framework=False,
        configure_env=False,
    )
    assert keras_sc.run_keras_tpu_showcase(cfg_1step).all_checks_passed()

    def _raise_import(_name: str) -> ModuleType:
        """Simulates missing `keras` package.

        Args:
            _name: Requested module name.
        """
        raise ImportError("no keras")

    assert isinstance(
        keras_sc.resolve_keras_backend(prefer_live=True, importer=_raise_import),
        keras_sc.NativePjrtKerasBackend,
    )
    assert isinstance(
        keras_sc.resolve_keras_backend(prefer_live=True, importer=lambda _n: ModuleType("keras")),
        keras_sc.NativePjrtKerasBackend,
    )
    mock_keras = _build_mock_keras_module(8)
    live_be = keras_sc.resolve_keras_backend(prefer_live=True, importer=lambda _n: mock_keras)
    assert isinstance(live_be, keras_sc.LiveKerasBackend)
    live_metrics = keras_sc.run_keras_tpu_showcase(cfg_1step, backend=live_be)
    assert live_metrics.backend_mode == "live"
    assert live_metrics.all_checks_passed()

    # Default `config=None` + `empty_devices=True`
    mock_keras_default = _build_mock_keras_module(16, empty_devices=True)
    assert keras_sc.run_keras_tpu_showcase(
        None,
        backend=keras_sc.LiveKerasBackend(mock_keras_default),
    ).all_checks_passed()

    cli_args = ["--steps=2", "--batch-size=4", "--hidden-dim=8", "--fallback-only", "--json"]
    assert root_keras_cli.main(cli_args) == 0
    out_obj = json.loads(capsys.readouterr().out)
    assert out_obj["framework"] == "keras3"

    for script_path in (Path(keras_sc.__file__), Path(root_keras_cli.__file__)):
        with (
            mock.patch.object(sys, "argv", [str(script_path), *cli_args]),
            pytest.raises(SystemExit) as exc_info,
        ):
            runpy.run_path(str(script_path.resolve()), run_name="__main__")
        assert exc_info.value.code == 0
        _ = capsys.readouterr()


def _build_mock_jax_and_pallas_modules(
    *,
    empty_devices: bool = False,
) -> tuple[ModuleType, ModuleType]:
    """Constructs deterministic NumPy-backed mock `jax` and `jax.experimental.pallas` modules.

    Args:
        empty_devices: When `True`, `jax.devices()` returns `[]`.

    Returns:
        Tuple of `(mock_jax_module, mock_pallas_module)`.
    """
    jax_mod = ModuleType("jax")

    class _JnpNamespace:
        """NumPy-backed `jax.numpy` mock namespace."""

        bfloat16 = np.float32
        float8_e4m3fn = np.float32
        float32 = np.float32

        @staticmethod
        def asarray(x: object) -> npt.NDArray[np.generic]:
            """Converts `x` to a NumPy `ndarray`.

            Args:
                x: Array-like input object.
            """
            return np.asarray(x)

        @staticmethod
        def matmul(a: F32Array, b: F32Array) -> F32Array:
            """Computes `float32` matrix product `a @ b`.

            Args:
                a: Left-hand array.
                b: Right-hand array.
            """
            return np.asarray(np.matmul(a, b), dtype=np.float32)

        @staticmethod
        def maximum(a: I32Array, b: int) -> I32Array:
            """Computes elementwise `max(a, b)`.

            Args:
                a: Integer array.
                b: Scalar lower bound.
            """
            return np.asarray(np.maximum(a, b), dtype=np.int32)

        @staticmethod
        def repeat(a: F32Array, repeats: int, axis: int) -> F32Array:
            """Repeats elements of `a` along `axis`.

            Args:
                a: Source array.
                repeats: Repeat factor.
                axis: Axis index.
            """
            return np.asarray(np.repeat(a, repeats=repeats, axis=axis), dtype=np.float32)

        @staticmethod
        def einsum(subscripts: str, a: F32Array, b: F32Array) -> F32Array:
            """Evaluates Einstein summation over `a` and `b`.

            Args:
                subscripts: Einsum subscript expression.
                a: First operand array.
                b: Second operand array.
            """
            return np.asarray(np.einsum(subscripts, a, b), dtype=np.float32)

        @staticmethod
        def arange(n: int) -> I32Array:
            """Creates `[0, ..., n - 1]` `int32` range.

            Args:
                n: Exclusive upper bound.
            """
            return np.arange(n, dtype=np.int32)

        @staticmethod
        def less(a: I32Array, b: I32Array) -> npt.NDArray[np.bool_]:
            """Computes elementwise `a < b`.

            Args:
                a: Left-hand integer array.
                b: Right-hand integer array.
            """
            return np.asarray(np.less(a, b), dtype=np.bool_)

        @staticmethod
        def where(cond: npt.NDArray[np.bool_], x: F32Array, y: float) -> F32Array:
            """Selects `x` where `cond` holds, else scalar `y`.

            Args:
                cond: Boolean mask array.
                x: True-branch array.
                y: False-branch scalar fill value.
            """
            return np.asarray(np.where(cond, x, y), dtype=np.float32)

    def _softmax(x: F32Array, axis: int = -1) -> F32Array:
        """Computes numerically stable softmax along `axis`.

        Args:
            x: Logit tensor.
            axis: Reduction axis.
        """
        shifted = x - np.max(x, axis=axis, keepdims=True)
        ex = np.exp(shifted)
        return np.asarray(ex / np.sum(ex, axis=axis, keepdims=True), dtype=np.float32)

    devs: list[object] = [] if empty_devices else [SimpleNamespace(device_kind="TPU v6 lite")]
    jax_mod.__dict__.update(
        {
            "__version__": "0.12.1",
            "numpy": _JnpNamespace(),
            "nn": SimpleNamespace(
                sigmoid=lambda x: 1.0 / (1.0 + np.exp(-x)),
                softmax=_softmax,
            ),
            "devices": lambda: devs,
            "jit": lambda fn: fn,
            "ShapeDtypeStruct": lambda shape, dtype: SimpleNamespace(shape=shape, dtype=dtype),
        }
    )

    pallas_mod = ModuleType("jax.experimental.pallas")

    def _pallas_call(
        kernel_fn: Callable[[F32Array, F32Array], None],
        *,
        out_shape: SimpleNamespace,
        interpret: bool = False,
    ) -> Callable[[F32Array], F32Array]:
        """Mock `pallas.pallas_call` verifying `interpret=False` and running `kernel_fn`.

        Args:
            kernel_fn: Mosaic VMEM kernel function `(in_ref, out_ref)`.
            out_shape: Output shape/dtype descriptor.
            interpret: Pallas interpret flag (asserted `False`).
        """
        assert interpret is False

        def _runner(x_in: F32Array) -> F32Array:
            """Allocates output buffer and executes `kernel_fn`.

            Args:
                x_in: Input query buffer.
            """
            out_buf = np.zeros(out_shape.shape, dtype=np.float32)
            kernel_fn(x_in, out_buf)
            return out_buf

        return _runner

    pallas_mod.__dict__["pallas_call"] = _pallas_call
    return (jax_mod, pallas_mod)


def test_llm_serving_tpu_showcase_radix_pjrt_live_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Covers `llm_serving_tpu_showcase.py` and root wrapper at 100% branch coverage.

    Args:
        tmp_path: Temporary directory for `.xplane.pb` trace artifacts.
        capsys: Pytest stdout capture fixture.
    """
    with pytest.raises(ValueError, match="Invalid batch_size"):
        serving_sc.allocate_radix_prefix_block_table(0, 16, [])
    with pytest.raises(ValueError, match="prefix_tokens"):
        serving_sc.allocate_radix_prefix_block_table(2, 20, [8, 8])
    with pytest.raises(ValueError, match="suffix_tokens_per_req"):
        serving_sc.allocate_radix_prefix_block_table(2, 16, [8])

    rt = serving_sc.allocate_radix_prefix_block_table(3, 32, [16, 20, 8], page_size=16)
    assert rt.shared_prefix_pages == 2
    assert rt.unshared_pages_equivalent > rt.num_physical_pages

    cfg = ExampleRunConfig(
        steps=2,
        batch_size=2,
        hidden_dim=16,
        prefer_live_framework=False,
        configure_env=True,
        trace_dir=tmp_path / "serving_trace",
    )
    pjrt_metrics = serving_sc.run_llm_serving_tpu_showcase(cfg)
    assert pjrt_metrics.backend_mode == "libtpu_pjrt_fallback"
    assert pjrt_metrics.all_checks_passed()

    cfg_notrace = ExampleRunConfig(
        steps=2,
        batch_size=2,
        hidden_dim=16,
        prefer_live_framework=False,
        configure_env=False,
    )
    assert serving_sc.run_llm_serving_tpu_showcase(cfg_notrace).all_checks_passed()

    def _no_jax(_name: str) -> ModuleType:
        """Simulates missing `jax` package.

        Args:
            _name: Requested module name.
        """
        raise ImportError("no jax")

    assert isinstance(
        serving_sc.resolve_llm_serving_backend(prefer_live=True, importer=_no_jax),
        serving_sc.NativePjrtLlmServingBackend,
    )

    mock_jax, mock_pallas = _build_mock_jax_and_pallas_modules()
    mod_table = {"jax": mock_jax, "jax.experimental.pallas": mock_pallas}
    live_serving_be = serving_sc.resolve_llm_serving_backend(
        prefer_live=True,
        importer=lambda name: mod_table[name],
    )
    assert isinstance(live_serving_be, serving_sc.LiveJaxLlmServingBackend)
    with mock.patch.dict(sys.modules, mod_table):
        live_serving_metrics = serving_sc.run_llm_serving_tpu_showcase(
            cfg_notrace,
            backend=live_serving_be,
        )
    assert live_serving_metrics.backend_mode == "live"
    assert live_serving_metrics.all_checks_passed()

    # Default `config=None` + `empty_devices=True`
    mock_jax_empty, mock_pallas_empty = _build_mock_jax_and_pallas_modules(empty_devices=True)
    with mock.patch.dict(
        sys.modules,
        {"jax": mock_jax_empty, "jax.experimental.pallas": mock_pallas_empty},
    ):
        assert serving_sc.run_llm_serving_tpu_showcase(
            None,
            backend=serving_sc.LiveJaxLlmServingBackend(mock_jax_empty),
        ).all_checks_passed()

    cli_args = ["--steps=2", "--batch-size=2", "--hidden-dim=16", "--fallback-only", "--json"]
    assert root_serving_cli.main(cli_args) == 0
    out_obj = json.loads(capsys.readouterr().out)
    assert out_obj["framework"] == "llm_serving_tpu"
    assert float(out_obj["telemetry_snapshot"]["prefill_tokens_per_sec"]) > 0.0

    for script_path in (Path(serving_sc.__file__), Path(root_serving_cli.__file__)):
        with (
            mock.patch.object(sys, "argv", [str(script_path), *cli_args]),
            pytest.raises(SystemExit) as exc_info,
        ):
            runpy.run_path(str(script_path.resolve()), run_name="__main__")
        assert exc_info.value.code == 0
        _ = capsys.readouterr()
