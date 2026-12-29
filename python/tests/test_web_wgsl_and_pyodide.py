"""Tests for `Pyodide`, async `WebGPU` + `WGSL` Python bridge, Wasm pre-commit, & benchmark tables.

Achieves 100.00% statement, branch, and function coverage across:
- `python/libtpu/_webgpu_bridge.py`
- `scripts/_pre_commit_wasm.py`
- `scripts/web_wgsl_benchmark_tables.py`
- Pyodide / `wasm32-unknown-emscripten` packaging paths in `scripts/maturin_backend.py`
"""

from __future__ import annotations

import asyncio
import copy
import ctypes
import json
import sys
import types
import zipfile
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import libtpu
from libtpu import _webgpu_bridge as wb
from scripts import _pre_commit_wasm as pcw
from scripts import maturin_backend as mb
from scripts import web_wgsl_benchmark_tables as wbt

SIMPLE_ADD_MLIR = """
module @web_pyodide_add {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %x, %y : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
"""

SIMPLE_ADD_I32_MLIR = """
module @web_pyodide_add_i32 {
  func.func @main(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %0 = stablehlo.add %x, %y : tensor<4xi32>
    return %0 : tensor<4xi32>
  }
}
"""


class _MockWebGpuBuffer:
    """Mock `JsWebGpuBufferBridge` implementation for protocol conformance testing."""

    def __init__(self, payload: bytes) -> None:
        """Initializes `_MockWebGpuBuffer`.

        Args:
            payload: Raw buffer byte payload.
        """
        self._payload = payload

    async def to_bytes_async(self) -> bytes:
        """Returns the stored byte payload asynchronously."""
        return self._payload


class _MockWebGpuClient:
    """Mock `JsWebGpuClientBridge` simulating browser `navigator.gpu` execution."""

    async def execute_program_bytes_async(
        self,
        source_bytes: bytes,
        inputs: Sequence[bytes],
        input_shapes: Sequence[Sequence[int]],
        dtype: str,
    ) -> list[bytes]:
        """Simulates async WebGPU program execution.

        Args:
            source_bytes: Program bytes.
            inputs: Raw input byte slices.
            input_shapes: Input tensor shapes.
            dtype: OpenXLA element type string.
        """
        assert source_bytes
        assert len(inputs) == len(input_shapes)
        assert dtype
        arr_a = np.frombuffer(inputs[0], dtype=np.float32)
        arr_b = np.frombuffer(inputs[1], dtype=np.float32)
        buf = _MockWebGpuBuffer((arr_a + arr_b).astype(np.float32).tobytes())
        assert isinstance(buf, wb.JsWebGpuBufferBridge)
        return [await buf.to_bytes_async()]

    async def execute_raw_vliw_bytes_async(
        self,
        generation: str,
        imem_bytes: bytes,
        sc_imem_bytes: bytes,
        inputs: Sequence[bytes],
        output_byte_lengths: Sequence[int],
    ) -> tuple[list[bytes], str]:
        """Simulates async in-WGSL raw VLIW bitstream execution.

        Args:
            generation: Target Cloud TPU generation.
            imem_bytes: Raw TensorCore IMEM bytes.
            sc_imem_bytes: Raw SparseCore IMEM bytes.
            inputs: Input byte buffers.
            output_byte_lengths: Output buffer byte sizes.
        """
        assert generation == "v6e"
        assert len(imem_bytes) == 64
        _ = sc_imem_bytes
        first = inputs[0] if inputs else b"\x00" * 16
        outs = [first[:ln] for ln in output_byte_lengths]
        return outs, json.dumps({"tcBundlesRetired": 1, "trapCode": 0})


def test_pyodide_detection_and_init_args_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies `is_pyodide_runtime` and `configure_pyodide_default_init_args` branches.

    Args:
        monkeypatch: Pytest environment & attribute monkeypatch fixture.
    """
    assert wb.is_pyodide_runtime(platform="emscripten") is True
    assert wb.is_pyodide_runtime(platform="wasi") is True
    assert wb.is_pyodide_runtime(platform="darwin") is False
    assert isinstance(wb.is_pyodide_runtime(), bool)

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--tpu_generation=v6e")
    assert wb.configure_pyodide_default_init_args(platform="linux") == "--tpu_generation=v6e"

    updated = wb.configure_pyodide_default_init_args(platform="emscripten")
    assert updated == "--tpu_generation=v6e --xla_tpu_wgsl_mode=wasm_simd128"
    # Second invocation detects `--xla_tpu_wgsl_mode=` already present
    assert wb.configure_pyodide_default_init_args(platform="emscripten") == updated


def test_lower_hlo_to_wgsl_bundle_proto_validation_and_ffi_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies all validation, two-call FFI buffer sizing, and error branches of WGSL lowering.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    with pytest.raises(libtpu.TpuError, match="Unsupported Cloud TPU generation"):
        wb.lower_hlo_to_wgsl_bundle_proto(SIMPLE_ADD_MLIR, generation="v99")

    with pytest.raises(libtpu.TpuError, match="Unsupported wgsl_mode"):
        wb.lower_hlo_to_wgsl_bundle_proto(SIMPLE_ADD_MLIR, wgsl_mode="bad_mode")

    with pytest.raises(libtpu.TpuError, match="non-empty"):
        wb.lower_hlo_to_wgsl_bundle_proto(b"")

    freed_codes: list[int] = []

    class _FakeFn:
        """Callable `ctypes._FuncPtr` stand-in accepting `.argtypes` and `.restype`."""

        def __init__(self, impl: object) -> None:
            """Initializes `_FakeFn`.

            Args:
                impl: Underlying callable implementation.
            """
            self._impl = impl
            self.argtypes: object = None
            self.restype: object = None

        def __call__(self, *args: object) -> object:
            """Dispatches to `self._impl`.

            Args:
                *args: Positional FFI arguments.
            """
            return self._impl(*args)  # type: ignore[operator]

    class _FakeCdll:
        """Mock `ctypes.CDLL` exercising all `lower_hlo_to_wgsl_bundle_proto` status paths."""

        def __init__(self, mode: str) -> None:
            """Initializes `_FakeCdll`.

            Args:
                mode: Fault/success injection mode.
            """
            self._mode = mode
            self.calls = 0
            self.libtpu_rs_lower_hlo_to_wgsl_bundle_proto = _FakeFn(self._lower)
            self.libtpu_rs_status_free = _FakeFn(self._free)

        def _lower(self, args_ptr: object) -> object:
            """Mock `libtpu_rs_lower_hlo_to_wgsl_bundle_proto` FFI entrypoint.

            Args:
                args_ptr: `ctypes.byref` pointer to `_LibTpuLowerWgslBundleArgs`.
            """
            self.calls += 1
            args_obj = ctypes.cast(
                ctypes.c_void_p(ctypes.addressof(args_ptr._obj)),  # type: ignore[attr-defined]
                ctypes.POINTER(wb._LibTpuLowerWgslBundleArgs),
            ).contents
            if self._mode == "fail_first_with_msg":
                return wb._LibTpuCStatusBridge(3, b"bad mlir syntax")
            if self._mode == "fail_first_null_msg":
                return wb._LibTpuCStatusBridge(13, None)
            payload = b"\x08\x07\x12\x04auto"
            args_obj.actual_out_len[0] = len(payload)
            if self.calls == 2:
                if self._mode == "fail_second_with_msg":
                    return wb._LibTpuCStatusBridge(13, b"copy fault")
                if self._mode == "fail_second_null_msg":
                    return wb._LibTpuCStatusBridge(13, None)
                ctypes.memmove(args_obj.out_bytes, payload, len(payload))
            return wb._LibTpuCStatusBridge(0, None)

        def _free(self, st: wb._LibTpuCStatusBridge) -> None:
            """Mock `libtpu_rs_status_free` FFI status releaser.

            Args:
                st: Status struct returned by the mock entrypoint.
            """
            freed_codes.append(int(st.code))

    monkeypatch.setattr(libtpu, "get_library_path", lambda: "/mock/libtpu.so")

    monkeypatch.setattr(ctypes, "CDLL", lambda _p: _FakeCdll("ok"))
    res = wb.lower_hlo_to_wgsl_bundle_proto(
        SIMPLE_ADD_MLIR,
        generation="v7x",
        wgsl_mode="fused_kernels",
        adapter_feature_mask=1,
        num_shards=4,
    )
    assert res == b"\x08\x07\x12\x04auto"

    for fail_mode, expected_substr in (
        ("fail_first_with_msg", "bad mlir syntax"),
        ("fail_first_null_msg", "WGSL lowering failed"),
        ("fail_second_with_msg", "copy fault"),
        ("fail_second_null_msg", "WGSL buffer copy failed"),
    ):
        monkeypatch.setattr(ctypes, "CDLL", lambda _p, m=fail_mode: _FakeCdll(m))
        with pytest.raises(libtpu.TpuError, match=expected_substr):
            wb.lower_hlo_to_wgsl_bundle_proto(SIMPLE_ADD_MLIR.encode("utf-8"))
    assert freed_codes == [3, 13, 13, 13]


def test_live_c_api_lower_hlo_to_wgsl_bundle_proto_when_exported() -> None:
    """Exercises live `libtpu_rs_lower_hlo_to_wgsl_bundle_proto` when compiled into `libtpu`."""
    cdll = ctypes.CDLL(libtpu.get_library_path())
    if hasattr(cdll, "libtpu_rs_lower_hlo_to_wgsl_bundle_proto"):
        wire = wb.lower_hlo_to_wgsl_bundle_proto(
            SIMPLE_ADD_MLIR,
            generation="v6e",
            wgsl_mode="fused_kernels",
            adapter_feature_mask=1,
            num_shards=1,
        )
        assert len(wire) > 32
        assert b"@compute" in wire


def test_webgpu_execute_async_and_raw_vliw_async_all_branches() -> None:
    """Verifies async WebGPU bridge delegation AND `wasm32_simd128` / `TpuClient` fallbacks."""
    a_bytes = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).tobytes()
    b_bytes = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32).tobytes()

    async def _run_all() -> None:
        """Runs all async `webgpu_execute_async` and `webgpu_execute_raw_vliw_async` scenarios."""
        with pytest.raises(libtpu.TpuError, match="identical lengths"):
            await wb.webgpu_execute_async(
                SIMPLE_ADD_MLIR,
                [a_bytes],
                input_shapes=[[4], [4]],
            )

        with pytest.raises(libtpu.TpuError, match="Unsupported Cloud TPU generation"):
            await wb.webgpu_execute_async(
                SIMPLE_ADD_MLIR,
                [a_bytes, b_bytes],
                input_shapes=[[4], [4]],
                generation="invalid_gen",
            )

        mock_client = _MockWebGpuClient()
        assert isinstance(mock_client, wb.JsWebGpuClientBridge)

        async def _some_factory(_gen: str, _mode: str) -> wb.JsWebGpuClientBridge | None:
            """Returns a live mock `JsWebGpuClientBridge`.

            Args:
                _gen: Requested TPU generation.
                _mode: Requested WGSL mode.
            """
            return mock_client

        async def _none_factory(_gen: str, _mode: str) -> wb.JsWebGpuClientBridge | None:
            """Simulates an environment without `navigator.gpu` (`None`).

            Args:
                _gen: Requested TPU generation.
                _mode: Requested WGSL mode.
            """
            return None

        # 1. Browser WebGPU bridge active
        gpu_outs = await wb.webgpu_execute_async(
            SIMPLE_ADD_MLIR,
            [a_bytes, b_bytes],
            input_shapes=[[4], [4]],
            js_web_client_factory=_some_factory,
        )
        np.testing.assert_allclose(
            np.frombuffer(gpu_outs[0], dtype=np.float32),
            np.array([11.0, 22.0, 33.0, 44.0], dtype=np.float32),
        )

        # 2. Factory returns None -> falls back to TpuClient
        fb_outs = await wb.webgpu_execute_async(
            SIMPLE_ADD_MLIR.encode("utf-8"),
            [a_bytes, b_bytes],
            input_shapes=[[4], [4]],
            js_web_client_factory=_none_factory,
        )
        np.testing.assert_allclose(
            np.frombuffer(fb_outs[0], dtype=np.float32),
            np.array([11.0, 22.0, 33.0, 44.0], dtype=np.float32),
        )

        # 3. wgsl_mode="wasm_simd128" bypasses JS WebGPU factory + S32 dtype path
        i32_a = np.array([3, 4, 5, 6], dtype=np.int32).tobytes()
        i32_b = np.array([7, 8, 9, 10], dtype=np.int32).tobytes()
        simd_outs = await wb.webgpu_execute_async(
            SIMPLE_ADD_I32_MLIR,
            [i32_a, i32_b],
            input_shapes=[[4], [4]],
            dtype="S32",
            wgsl_mode="wasm_simd128",
            js_web_client_factory=_some_factory,
        )
        assert list(np.frombuffer(simd_outs[0], dtype=np.int32)) == [10, 12, 14, 16]

        # 4. Raw VLIW async execution: error & fallback & bridge branches
        with pytest.raises(libtpu.TpuError, match="Unsupported Cloud TPU generation"):
            await wb.webgpu_execute_raw_vliw_async("bad_gen", b"\x66" * 64, [], [16])

        valid_gfc = b"\x66" + b"\x00" * 63
        br_outs, br_json = await wb.webgpu_execute_raw_vliw_async(
            "v6e",
            valid_gfc,
            [a_bytes],
            [16],
            js_web_client_factory=_some_factory,
        )
        assert len(br_outs) == 1 and '"trapCode": 0' in br_json

        # Factory returns None -> host fallback validation
        with pytest.raises(libtpu.TpuError, match="Misaligned IMEM length"):
            await wb.webgpu_execute_raw_vliw_async(
                "v6e",
                b"\x66" * 10,
                [],
                [16],
                js_web_client_factory=_none_factory,
            )

        with pytest.raises(libtpu.TpuError, match="Invalid VLIW magic"):
            await wb.webgpu_execute_raw_vliw_async("v6e", b"\x22" + b"\x00" * 63, [], [16])

        with pytest.raises(libtpu.TpuError, match="Invalid SparseCore magic"):
            await wb.webgpu_execute_raw_vliw_async(
                "v6e",
                valid_gfc,
                [],
                [16],
                sc_imem_bytes=b"\x99" + b"\x00" * 15,
            )

        with pytest.raises(libtpu.TpuError, match="Misaligned SparseCore IMEM"):
            await wb.webgpu_execute_raw_vliw_async(
                "v6e",
                valid_gfc,
                [],
                [16],
                sc_imem_bytes=b"\x53" + b"\x00" * 15,
            )

        sc_v3 = b"\x53" + b"\x00" * 23
        raw_outs, summary_str = await wb.webgpu_execute_raw_vliw_async(
            "v6e",
            valid_gfc,
            [a_bytes],
            [16],
            sc_imem_bytes=sc_v3,
            js_web_client_factory=_none_factory,
        )
        summary = json.loads(summary_str)
        assert len(raw_outs) == 1
        assert summary["tcBundlesRetired"] == 1
        assert summary["scInstructionsRetired"] == 1

        no_sc_outs, _ = await wb.webgpu_execute_raw_vliw_async("v6e", valid_gfc, [], [8])
        assert no_sc_outs == [b"\x00" * 8]

        empty_outs, _ = await wb.webgpu_execute_raw_vliw_async(
            "v4",
            b"\x44" + b"\x00" * 39,
            [],
            [],
            sc_imem_bytes=b"\x52" + b"\x00" * 15,
        )
        assert empty_outs == []

    asyncio.run(_run_all())


def test_maturin_backend_pyodide_emscripten_wheel_packaging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies Pyodide (`wasm32-unknown-emscripten`) detection & wheel packaging in maturin.

    Args:
        tmp_path: Temporary test directory.
        monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.delenv("PYODIDE_PACKAGE_ABI", raising=False)
    monkeypatch.delenv("CARGO_BUILD_TARGET", raising=False)
    monkeypatch.delenv("_PYTHON_HOST_PLATFORM", raising=False)
    monkeypatch.delenv("LIBTPU_WHEEL_COMPATIBILITY", raising=False)
    monkeypatch.setattr(mb, "_is_free_threaded_python", lambda: False)

    assert mb._is_pyodide_emscripten_target(None) is False
    assert mb._is_pyodide_emscripten_target({"other": "1"}) is False
    assert (
        mb._is_pyodide_emscripten_target({"build-args": "--target wasm32-unknown-emscripten"})
        is True
    )
    assert (
        mb._is_pyodide_emscripten_target({"build-args": ["--target", "wasm32-unknown-emscripten"]})
        is True
    )

    monkeypatch.setenv("CARGO_BUILD_TARGET", "wasm32-unknown-emscripten")
    assert mb._is_pyodide_emscripten_target(None) is True
    eff = mb._effective_config_settings(None)
    assert eff == {"build-args": ["--no-default-features", "--features=extension-module"]}

    monkeypatch.delenv("CARGO_BUILD_TARGET")
    monkeypatch.setenv("PYODIDE_PACKAGE_ABI", "1")
    assert mb._is_pyodide_emscripten_target(None) is True

    em_wheel = tmp_path / "libtpu-0.0.55-cp312-cp312-emscripten_3_1_58_wasm32.whl"
    assert mb._is_emscripten_wheel_path(em_wheel) is True
    assert mb._is_emscripten_wheel_path(tmp_path / "libtpu-0.0.55-py3-none-any.whl") is False

    with zipfile.ZipFile(em_wheel, "w") as zf:
        zf.writestr("libtpu/__init__.py", b"# pyodide")
        zf.writestr("libtpu/_C.cpython-312-wasm32-emscripten.so", b"\x00asm\x01\x00\x00\x00")
        zf.writestr("libtpu-0.0.55.dist-info/RECORD", b"")

    mb.inject_dropin_binaries_into_wheel(em_wheel, tmp_path)
    stats = mb.verify_built_wheel_release_budgets(em_wheel)
    assert stats["shared_lib_bytes"] == 0
    assert stats["sdk_bytes"] == 8


def test_pre_commit_wasm_gates_all_branches(tmp_path: Path) -> None:
    """Verifies 100% of branches in `scripts/_pre_commit_wasm.py`.

    Args:
        tmp_path: Temporary directory fixture.
    """
    with pytest.raises(ValueError, match="empty .wasm"):
        pcw.compress_wasm_brotli11(b"")

    fake_brotli_ok = tmp_path / "fake_brotli_ok.sh"
    fake_brotli_ok.write_text('#!/bin/sh\nprintf "BR11" > "$7"\n', encoding="utf-8")
    fake_brotli_ok.chmod(0o755)
    assert pcw.compress_wasm_brotli11(b"\x00asm", str(fake_brotli_ok)) == b"BR11"

    fake_brotli_fail = tmp_path / "fake_brotli_fail.sh"
    fake_brotli_fail.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    fake_brotli_fail.chmod(0o755)
    with pytest.raises(RuntimeError, match="brotli CLI failed"):
        pcw.compress_wasm_brotli11(b"\x00asm", str(fake_brotli_fail))

    # Python `brotli` module fallback branches (`brotli_bin_override=""`)
    fake_mod_ok = types.ModuleType("brotli")
    fake_mod_ok.compress = lambda data, **_kwargs: b"PYBR" + data[:2]  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"brotli": fake_mod_ok}):
        assert pcw.compress_wasm_brotli11(b"\x00asm", "") == b"PYBR\x00a"

    fake_mod_bad = types.ModuleType("brotli")
    fake_mod_bad.compress = lambda *_args, **_kwargs: 123  # type: ignore[attr-defined]
    with (
        mock.patch.dict(sys.modules, {"brotli": fake_mod_bad}),
        pytest.raises(RuntimeError, match="non-bytes"),
    ):
        pcw.compress_wasm_brotli11(b"\x00asm", "")

    with (
        mock.patch("importlib.import_module", side_effect=ModuleNotFoundError("no brotli")),
        pytest.raises(RuntimeError, match="Neither `brotli` CLI nor Python"),
    ):
        pcw.compress_wasm_brotli11(b"\x00asm", "")

    # verify_wasm_brotli_budget branches
    missing_wasm = tmp_path / "missing.wasm"
    with pytest.raises(FileNotFoundError):
        pcw.verify_wasm_brotli_budget(missing_wasm)

    empty_wasm = tmp_path / "empty.wasm"
    empty_wasm.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        pcw.verify_wasm_brotli_budget(empty_wasm)

    valid_wasm = pcw.resolve_release_web_wasm_path(tmp_path)
    valid_wasm.parent.mkdir(parents=True, exist_ok=True)
    valid_wasm.write_bytes(b"\x00asm\x01\x00\x00\x00" * 16)

    with pytest.raises(ValueError, match="violated"):
        pcw.verify_wasm_brotli_budget(valid_wasm, max_brotli_bytes=4, compressor=lambda b: b)

    raw_sz, br_sz = pcw.verify_wasm_brotli_budget(
        valid_wasm,
        max_brotli_bytes=1024,
        compressor=lambda b: b[:12],
    )
    assert raw_sz == 128 and br_sz == 12
    assert (
        valid_wasm.with_name("libtpu_web.wasm.br").read_bytes()
        == (b"\x00asm\x01\x00\x00\x00" * 2)[:12]
    )

    # probe_rust_target_installed branches
    libdir = tmp_path / "rustlib"
    libdir.mkdir()
    (libdir / "libcore.rlib").write_bytes(b"rlib")
    with mock.patch(
        "subprocess.run",
        return_value=mock.Mock(returncode=0, stdout=f"{libdir}\n"),
    ):
        assert pcw.probe_rust_target_installed("wasm32-unknown-unknown", {}) is True

    with mock.patch("subprocess.run", return_value=mock.Mock(returncode=1, stdout="")):
        assert pcw.probe_rust_target_installed("wasm32-unknown-unknown", {}) is False

    # build_wasm_clippy_commands & run_pre_commit_wasm_gates branches
    assert len(pcw.build_wasm_clippy_commands(False, True, True)) == 4
    assert len(pcw.build_wasm_clippy_commands(True, False, False)) == 2

    recorded_cmds: list[list[str]] = []

    def _runner(cmd: list[str], _cwd: Path, _env: dict[str, str]) -> None:
        """Records invoked `cargo` subcommands without spawning processes.

        Args:
            cmd: Command argv list.
            _cwd: Working directory.
            _env: Environment dictionary.
        """
        recorded_cmds.append(cmd)

    # 1. Missing crates/libtpu-web/Cargo.toml skips wasm gates
    assert pcw.run_pre_commit_wasm_gates(
        tmp_path,
        tmp_path,
        {},
        _runner,
        compressor=lambda b: b[:8],
        target_probe=lambda _t, _e: True,
    ) == (0, 0)

    web_crate_dir = tmp_path / "crates" / "libtpu-web"
    web_crate_dir.mkdir(parents=True, exist_ok=True)
    (web_crate_dir / "Cargo.toml").write_text("[package]\nname = 'libtpu-web'\n", encoding="utf-8")

    # 2. Target probe returning False skips wasm gates
    assert pcw.run_pre_commit_wasm_gates(
        tmp_path,
        tmp_path,
        {},
        _runner,
        compressor=lambda b: b[:8],
        target_probe=lambda _t, _e: False,
    ) == (0, 0)
    assert not recorded_cmds

    r_len, b_len = pcw.run_pre_commit_wasm_gates(
        tmp_path,
        tmp_path,
        {"LIBTPU_WASM_THREADS_ATOMICS_STD": "1"},
        _runner,
        compressor=lambda b: b[:8],
        target_probe=lambda t, _e: (
            t in ("wasm32-unknown-unknown", "wasm32-wasip1", "wasm32-wasip2")
        ),
    )
    assert (r_len, b_len) == (128, 8)
    assert len(recorded_cmds) == 5


def test_web_wgsl_benchmark_tables_all_branches(tmp_path: Path) -> None:
    """Verifies 100% of branches in `scripts/web_wgsl_benchmark_tables.py`.

    Args:
        tmp_path: Temporary directory fixture.
    """
    base = wbt.default_web_wgsl_benchmark_section()
    wbt.assert_web_wgsl_budgets(base)
    rendered = wbt.render_web_wgsl_section(base)
    assert "Table 5.10A" in rendered
    assert "Table 5.10B" in rendered
    assert "`1:1 PASS`" in rendered

    # Render FAIL branches in Table 5.10B
    fail_render = copy.deepcopy(base)
    fail_render["vliw_codec_rows"][0]["highway_tag_trap_verified"] = False
    fail_render["vliw_codec_rows"][0]["summary_parity_1to1"] = False
    rendered_fail = wbt.render_web_wgsl_section(fail_render)
    assert "`FAIL`" in rendered_fail

    # Report file parser branches
    with pytest.raises(ValueError, match="not found"):
        wbt.parse_web_wgsl_report_file(tmp_path / "absent.json")

    bad_root = tmp_path / "bad_root.json"
    bad_root.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        wbt.parse_web_wgsl_report_file(bad_root)

    good_file = tmp_path / "good.json"
    good_file.write_text(json.dumps(base), encoding="utf-8")
    parsed = wbt.parse_web_wgsl_report_file(good_file)
    assert parsed["proto_descriptor_count"] == 745

    # Budget violation branches
    bad_size = copy.deepcopy(base)
    bad_size["wasm_brotli_bytes"] = wbt.MAX_WEB_WASM_BROTLI_BYTES + 1
    with pytest.raises(ValueError, match="libtpu_web.wasm.br size"):
        wbt.assert_web_wgsl_budgets(bad_size)

    bad_protos = copy.deepcopy(base)
    bad_protos["proto_descriptor_count"] = 700
    with pytest.raises(ValueError, match=".proto descriptors"):
        wbt.assert_web_wgsl_budgets(bad_protos)

    bad_csrs = copy.deepcopy(base)
    bad_csrs["csr_descriptor_count"] = 100
    with pytest.raises(ValueError, match="CSR descriptors"):
        wbt.assert_web_wgsl_budgets(bad_csrs)

    too_few = copy.deepcopy(base)
    too_few["workload_rows"] = too_few["workload_rows"][:2]
    with pytest.raises(ValueError, match="workload rows"):
        wbt.assert_web_wgsl_budgets(too_few)

    bad_diff = copy.deepcopy(base)
    bad_diff["workload_rows"][0]["max_abs_diff_4way"] = 1.0e-3
    with pytest.raises(ValueError, match="failed parity/speedup"):
        wbt.assert_web_wgsl_budgets(bad_diff)

    missing_codec = copy.deepcopy(base)
    missing_codec["vliw_codec_rows"] = missing_codec["vliw_codec_rows"][1:]
    with pytest.raises(ValueError, match="Missing VLIW codec"):
        wbt.assert_web_wgsl_budgets(missing_codec)

    with pytest.raises(ValueError, match="failed trap or 1:1 summary"):
        wbt.assert_web_wgsl_budgets(fail_render)

    # Also exercise `update_benchmarks.py` integration branches for `web_wgsl`
    import scripts.update_benchmarks as ub

    real_md = (Path(__file__).resolve().parents[2] / "BENCHMARKS.md").read_text(encoding="utf-8")
    manifest = ub.extract_embedded_manifest(real_md)
    manifest_no_web = copy.deepcopy(manifest)
    manifest_no_web.pop("web_wgsl", None)
    copied_no_web = ub._copy_optional_manifest_sections(
        manifest_no_web, copy.deepcopy(manifest_no_web)
    )
    assert "web_wgsl" not in copied_no_web

    manifest_with_web = copy.deepcopy(manifest_no_web)
    manifest_with_web["web_wgsl"] = base
    copied_with_web = ub._copy_optional_manifest_sections(
        manifest_with_web, copy.deepcopy(manifest_no_web)
    )
    assert "web_wgsl" in copied_with_web

    ub.verify_all_benchmark_budgets(manifest_with_web)
    bad_manifest = copy.deepcopy(manifest_with_web)
    bad_manifest["web_wgsl"]["wasm_brotli_bytes"] = wbt.MAX_WEB_WASM_BROTLI_BYTES + 10
    with pytest.raises(ub.BenchmarkUpdateError, match="libtpu_web.wasm.br size"):
        ub.verify_all_benchmark_budgets(bad_manifest)

    md_with_marker = real_md
    if wbt.BEGIN_WEB_WGSL_MARKER not in md_with_marker:
        md_with_marker = (
            f"{md_with_marker}\n{wbt.BEGIN_WEB_WGSL_MARKER}\n\n{wbt.END_WEB_WGSL_MARKER}\n"
        )
    tmp_md = tmp_path / "BENCHMARKS_test.md"
    tmp_md.write_text(md_with_marker, encoding="utf-8")
    assert (
        ub.main(
            [
                f"--benchmarks-md={tmp_md}",
                f"--ingest-web-wgsl-report={good_file}",
                "--assert-budgets",
            ]
        )
        == 0
    )
    assert "Table 5.10A" in tmp_md.read_text(encoding="utf-8")
    assert (
        ub.main(
            [
                f"--benchmarks-md={tmp_md}",
                f"--ingest-web-wgsl-report={bad_root}",
            ]
        )
        == 1
    )
