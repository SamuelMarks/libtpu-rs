"""Unit and branch-complete tests for Phase 11.1/11.2 (`PyO3`, `ml_dtypes`, PEP 3118, `DLPack`)."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import subprocess
import zipfile
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import ml_dtypes
import numpy as np
import pytest

import libtpu
import libtpu._interop as interop
import libtpu.examples
import libtpu.sdk
import scripts.maturin_backend as mb


def test_native_pyo3_c_and_sdk_modules() -> None:
    """Verifies live `PyO3` (`abi3`) `libtpu._C` and `libtpu/sdk.so` modules and error mapping."""
    interop._NATIVE_EXT_CACHE.clear()
    c_mod = libtpu.load_native_c_module()
    assert c_mod is libtpu.load_native_c_module()
    golden_proto_cnt = int(
        json.loads(
            (
                Path(__file__).resolve().parents[2]
                / "docs"
                / "reverse_engineering"
                / "golden_proto_descriptors.json"
            ).read_text(encoding="utf-8")
        )["proto_files_count"]
    )
    assert libtpu.__version__ == "0.0.55"
    assert libtpu.sdk.__version__ == "0.0.55"
    assert libtpu.examples.__version__ == "0.0.55"
    assert c_mod.__version__ == "0.0.55"
    assert c_mod.__version__ == libtpu.__version__
    assert c_mod.pjrt_api_version() == (0, 120)
    assert c_mod.protodesc_cold_count() == golden_proto_cnt

    sdk_mod = libtpu.sdk.load_native_sdk_module()
    assert sdk_mod is libtpu.load_native_sdk_module()
    assert sdk_mod.__version__ == "0.0.55"
    metrics = sdk_mod.list_supported_metrics()
    assert "tpu.runtime.hbm.usage_bytes" in metrics
    desc, vals = sdk_mod.get_metric("tpu.runtime.hbm.usage_bytes", "v5e")
    assert len(desc) > 0
    assert len(vals) > 0

    with pytest.raises(libtpu.TpuError) as exc_info:
        interop.call_native_c("parse_init_args", "--tpu_generation=invalid")
    assert exc_info.value.code != 0

    with (
        patch.object(Path, "is_file", return_value=False),
        pytest.raises(FileNotFoundError),
    ):
        interop._resolve_pyo3_extension_path(prefer_sdk=False)

    with (
        patch.dict(interop._NATIVE_EXT_CACHE, {}, clear=True),
        patch.object(importlib.util, "spec_from_loader", return_value=None),
        pytest.raises(ImportError),
    ):
        interop._load_extension_symbol("libtpu._broken", "_C", prefer_sdk=False)


def test_tpu_device_and_topology_wrappers() -> None:
    """Verifies `TpuDevice`, `TpuTopology`, and `TpuClient` device/topology queries."""
    interop._INTEROP_CDLL_CACHE.clear()
    with libtpu.TpuTopology.create("v5e-2x2") as topo:
        assert topo.platform_name() == "tpu"
        assert len(topo.platform_version()) > 0
        assert topo.device_count() == 4
        ser = topo.serialize()
        assert len(ser) > 0

    with libtpu.TpuTopology.deserialize(ser) as topo2:
        assert topo2.device_count() == 4
    topo2.close()

    cdll = interop._load_interop_cdll()
    bad_args = interop._PjrtTopologyDeserializeArgs(8, 0, 0, 0, 0)
    raw_err = cdll.PJRT_TopologyDescription_Deserialize(ctypes.byref(bad_args))
    with pytest.raises(libtpu.TpuError):
        interop._check_interop_pjrt_error(cdll, raw_err)

    with libtpu.TpuClient() as client:
        all_devs = client.devices()
        addr_devs = client.addressable_devices()
        assert len(all_devs) == 4
        assert len(addr_devs) == 4

        dev0 = client.lookup_device(0)
        assert dev0.id() == 0
        assert dev0.process_index() == 0
        assert "TPU" in dev0.device_kind()
        assert len(dev0.debug_string()) > 0
        assert "TpuDevice" in dev0.to_string()
        assert "TpuDevice" in repr(dev0)
        assert dev0.is_addressable() is True
        assert dev0.local_hardware_id() == 0
        assert dev0.coords() == (0, 0, 0)
        assert dev0.core_on_chip() == 0

        # Empty attribute table fallback branch on `coords()` and `core_on_chip()`.
        empty_dev = interop.TpuDevice(interop._load_interop_cdll(), ctypes.c_void_p(0))
        assert empty_dev.coords() == (0, 0, 0)
        assert empty_dev.core_on_chip() == 0

        with pytest.raises(libtpu.TpuError):
            client.lookup_device(99)

        with client.topology() as client_topo:
            assert client_topo.device_count() == 4
            assert client_topo.platform_name() == "tpu"


def test_pep3118_numpy_ml_dtypes_and_dlpack_roundtrip() -> None:
    """Verifies PEP 3118 `__buffer__`, `ml_dtypes` NumPy interop, and `DLPack` round-trips."""
    with libtpu.TpuClient() as client:
        # 1. bfloat16 round-trip via `buffer_from_numpy`, `to_numpy()`, and `np.asarray()`.
        bf16_in = np.array([[1.5, -2.5], [3.25, -4.0]], dtype=ml_dtypes.bfloat16)
        with client.buffer_from_numpy(0, bf16_in) as bf16_buf:
            assert bf16_buf.dtype() == libtpu.DataType.BF16
            assert bf16_buf.shape() == (2, 2)
            assert bytes(bf16_buf.__buffer__(0)) == bf16_in.tobytes()
            assert bytes(bf16_buf.to_memoryview()) == bf16_in.tobytes()
            bf16_out = bf16_buf.to_numpy()
            assert bf16_out.dtype == np.dtype(ml_dtypes.bfloat16)
            np.testing.assert_array_equal(bf16_out, bf16_in)
            as_f64 = bf16_buf.__array__(dtype=np.float64)
            assert as_f64.dtype == np.float64
            np.testing.assert_array_equal(as_f64, bf16_in.astype(np.float64))
            assert np.allclose(as_f64.tolist(), bf16_in.astype(np.float64).tolist())
            with pytest.raises(ValueError, match="copy"):
                bf16_buf.__array__(copy=False)

        # 2. float8 (`float8_e4m3fn`, `float8_e5m2`) and `float4_e2m1fn` round-trips.
        for f_dtype, expected_tpu_dt in (
            (ml_dtypes.float8_e4m3fn, libtpu.DataType.F8E4M3FN),
            (ml_dtypes.float8_e5m2, libtpu.DataType.F8E5M2),
            (ml_dtypes.float4_e2m1fn, libtpu.DataType.F4E2M1FN),
        ):
            fp_arr = np.array([1.0, -1.5, 2.0, 0.5], dtype=f_dtype)
            with client.buffer_from_numpy(0, fp_arr) as fp_buf:
                assert fp_buf.dtype() == expected_tpu_dt
                np.testing.assert_array_equal(fp_buf.to_numpy(), fp_arr)
                np.testing.assert_array_equal(fp_buf.__array__(), fp_arr)

        # 3. Signed & unsigned sub-byte `int4`/`uint4`/`int2`/`uint2` round-trips.
        s4_arr = np.array([-8, -3, 0, 7], dtype=ml_dtypes.int4)
        with client.buffer_from_numpy(0, s4_arr) as s4_buf:
            assert s4_buf.dtype() == libtpu.DataType.S4
            assert s4_buf.byte_size() == 2
            ai = s4_buf.__array_interface__
            assert ai["shape"] == (4,)
            assert isinstance(ai["data"], bytes)
            assert len(ai["data"]) == 4
            s4_out = s4_buf.to_numpy()
            assert s4_out.dtype == np.dtype(ml_dtypes.int4)
            np.testing.assert_array_equal(s4_out.astype(np.int32), np.array([-8, -3, 0, 7]))

        u4_arr = np.array([0, 5, 10, 15], dtype=ml_dtypes.uint4)
        with client.buffer_from_numpy(0, u4_arr) as u4_buf:
            assert u4_buf.dtype() == libtpu.DataType.U4
            u4_data = u4_buf.__array_interface__["data"]
            assert isinstance(u4_data, bytes)
            assert len(u4_data) == 4
            np.testing.assert_array_equal(u4_buf.to_numpy().astype(np.int32), [0, 5, 10, 15])

        s2_arr = np.array([-2, -1, 0, 1], dtype=ml_dtypes.int2)
        with client.buffer_from_numpy(0, s2_arr) as s2_buf:
            assert s2_buf.dtype() == libtpu.DataType.S2
            np.testing.assert_array_equal(s2_buf.to_numpy().astype(np.int32), [-2, -1, 0, 1])

        u2_arr = np.array([0, 1, 2, 3], dtype=ml_dtypes.uint2)
        with client.buffer_from_numpy(0, u2_arr) as u2_buf:
            assert u2_buf.dtype() == libtpu.DataType.U2
            np.testing.assert_array_equal(u2_buf.to_numpy().astype(np.int32), [0, 1, 2, 3])

        # Unsupported NumPy dtype & missing `ml_dtypes` fallback.
        import sys
        from unittest.mock import patch

        with pytest.raises(libtpu.TpuError):
            client.buffer_from_numpy(0, np.array(["abc", "def"]))
        with patch.dict(sys.modules, {"ml_dtypes": None}):
            with client.buffer_from_numpy(0, np.array([1.0, 2.0], dtype=np.float32)) as f32_no_ml:
                assert f32_no_ml.dtype() == libtpu.DataType.F32
            with pytest.raises(libtpu.TpuError):
                client.buffer_from_numpy(0, np.array(["abc", "def"]))
        with (
            client.buffer_from_bytes(0, libtpu.DataType.TOKEN, b"", [1]) as tok_buf,
            pytest.raises(libtpu.TpuError),
        ):
            tok_buf.to_numpy()

        # 4. DLPack (`__dlpack__`, `__dlpack_device__`, `from_dlpack`, and `np.from_dlpack`).
        np_src = np.array([[1.25, 2.5], [3.75, 5.0]], dtype=np.float32)
        with libtpu.from_dlpack(np_src, client=client, device_id=0) as dl_buf:
            assert dl_buf.__dlpack_device__() == (14, 0)
            np.testing.assert_array_equal(dl_buf.to_numpy(), np_src)

            # Copy to device 1 preserves device_id in `__dlpack_device__()`.
            with client.copy_buffer_to_device(dl_buf, 1) as dl_buf_dev1:
                assert dl_buf_dev1.__dlpack_device__() == (14, 1)

            # Cross-device copy=False must raise BufferError; same-device copy=False succeeds.
            with pytest.raises(BufferError):
                dl_buf.__dlpack__(dl_device=(1, 0), copy=False)
            same_cap = dl_buf.__dlpack__(dl_device=(14, 0), copy=False)
            with libtpu.from_dlpack(same_cap, client=client) as round_buf:
                np.testing.assert_array_equal(round_buf.to_numpy(), np_src)
            # Re-consuming an already-used `"used_dltensor"` capsule must raise `TpuError`!
            with pytest.raises(libtpu.TpuError):
                libtpu.from_dlpack(same_cap, client=client)

            # Export to CPU `(1, 0)` and consume via `np.from_dlpack` via a lightweight CPU proxy.
            class _CpuDlPackView:
                """CPU DLPack adapter delegating to `TpuBuffer.__dlpack__` on CPU `(1, 0)`."""

                def __dlpack_device__(self) -> tuple[int, int]:
                    """Returns the `(kDLCPU, 0)` DLPack device tuple."""
                    return (1, 0)

                def __dlpack__(self, stream: int | None = None) -> interop.PyCapsule:
                    """Exports a CPU-staged DLPack v1.0 PyCapsule.

                    Args:
                        stream: Optional stream identifier.

                    Returns:
                        `"dltensor"` `PyCapsule` on CPU `(1, 0)`.
                    """
                    return dl_buf.__dlpack__(stream=stream, dl_device=(1, 0), copy=True)

            np_zero_copy = np.from_dlpack(_CpuDlPackView())
            np.testing.assert_array_equal(np_zero_copy, np_src)

        # Default `client=None` path on `from_dlpack` + unsupported DLPack `(code, bits)` error.
        with libtpu.from_dlpack(np.array([10, 20], dtype=np.int32)) as auto_buf:
            assert auto_buf.to_int_list() == [10, 20]

        bad_cap = cast(
            interop.PyCapsule,
            interop.call_native_c("export_dlpack", b"\x00\x00\x00", [1], 7, 24, 1, 0),
        )
        with pytest.raises(libtpu.TpuError):
            libtpu.from_dlpack(bad_cap, client=client)


def test_phase6_live_telemetry_raw_buffer_multislice_xla_transform_and_embedding(
    tmp_path: Path,
) -> None:
    """Verifies live telemetry, `RawBuffer`, `MultiSliceConfig`, and `EmbeddingEngine`.

    Args:
        tmp_path: Temporary directory fixture for packaged wheel path resolution tests.
    """
    import scripts.pre_commit as pc
    from libtpu.sdk import tpumonitoring, tpuz

    def _metric_sum(name: str) -> float:
        """Sums numeric string entries of `tpumonitoring.get_metric(name)`.

        Args:
            name: Runtime metric name.

        Returns:
            Sum of parsed `float` values across cores/chips.
        """
        return sum(float(v) for v in tpumonitoring.get_metric(name).data())

    # Packaged wheel binary & CARGO_TARGET_DIR resolution branches
    fake_pkg = tmp_path / "python" / "libtpu"
    fake_pkg.mkdir(parents=True)
    with patch.dict("os.environ", {"CARGO_TARGET_DIR": ""}):
        assert tmp_path / "target" in libtpu._cargo_target_roots(tmp_path)
    with patch.dict("os.environ", {"CARGO_TARGET_DIR": str(tmp_path / "custom_target")}):
        assert tmp_path / "custom_target" in libtpu._cargo_target_roots(tmp_path)
        assert pc.resolve_compiled_cdylib(pc.get_repo_root()) is not None
    with (
        patch.object(libtpu, "__file__", str(fake_pkg / "__init__.py")),
        patch.object(libtpu, "_cargo_target_roots", return_value=[tmp_path / "empty_target"]),
    ):
        assert libtpu.get_library_path().endswith("libtpu.dylib")
    populated_target = tmp_path / "populated_target"
    (populated_target / "debug").mkdir(parents=True)
    fake_cargo_cdylib = populated_target / "debug" / "libtpu.so"
    fake_cargo_pyo3 = populated_target / "debug" / "liblibtpu_py.so"
    fake_cargo_cdylib.write_bytes(b"CARGO_CDYLIB")
    fake_cargo_pyo3.write_bytes(b"CARGO_PYO3")
    with (
        patch.object(libtpu, "__file__", str(fake_pkg / "__init__.py")),
        patch.object(interop, "__file__", str(fake_pkg / "_interop.py")),
        patch.object(libtpu, "_cargo_target_roots", return_value=[populated_target]),
    ):
        assert libtpu.get_library_path() == str(fake_cargo_cdylib)
        assert interop._resolve_pyo3_extension_path(False) == fake_cargo_pyo3
    (fake_pkg / "libtpu.dylib").write_bytes(b"WHEEL_DYLIB")
    (fake_pkg / "sdk.so").write_bytes(b"WHEEL_SDK")
    with patch.object(libtpu, "__file__", str(fake_pkg / "__init__.py")):
        assert libtpu.get_library_path() == str(fake_pkg / "libtpu.dylib")
    with patch.object(interop, "__file__", str(fake_pkg / "_interop.py")):
        assert interop._resolve_pyo3_extension_path(True) == fake_pkg / "sdk.so"
    # Verify `_interop` loads cleanly even in a zero-dependency venv without `numpy` installed.
    no_np_spec = importlib.util.spec_from_file_location("libtpu._interop_no_np", interop.__file__)
    assert no_np_spec is not None and no_np_spec.loader is not None
    no_np_mod = importlib.util.module_from_spec(no_np_spec)
    with patch.dict("sys.modules", {"numpy": None, "numpy.typing": None}):
        no_np_spec.loader.exec_module(no_np_mod)

    # Ensure both `libtpu._C` and `sdk` are loaded and test `set_init_args` sync to `_C`.
    _ = libtpu.load_native_c_module()
    sdk_mod = libtpu.sdk.load_native_sdk_module()
    libtpu.set_init_args("--tpu_generation=v5e")

    hbm_before = _metric_sum("tpu.runtime.hbm.usage_bytes")
    _, sdk_vals_before = sdk_mod.get_metric("tpu.runtime.hbm.usage_bytes", "v5e")
    comp_before = _metric_sum("tpu.runtime.compile.count")
    exec_before = _metric_sum("tpu.runtime.execute.count")

    with (
        libtpu.TpuClient() as client,
        client.buffer_from_floats(0, [1.0, 2.0, 3.0, 4.0]) as buf,
    ):
        hbm_during = _metric_sum("tpu.runtime.hbm.usage_bytes")
        _, sdk_vals_during = sdk_mod.get_metric("tpu.runtime.hbm.usage_bytes", "v5e")
        assert hbm_during > hbm_before
        assert sum(sdk_vals_during) > sum(sdk_vals_before)

        # RawBuffer offset H2D/D2H and out-of-bounds error
        with libtpu.RawBuffer.from_buffer(buf) as rb:
            assert rb.host_pointer() != 0
            assert rb.on_device_size_bytes() == 256
            assert rb.memory_space() != 0
            patch_bytes = np.array([77.0, 88.0], dtype=np.float32).tobytes()
            rb.copy_raw_host_to_device(patch_bytes, offset=4)
            readback = np.frombuffer(rb.copy_raw_device_to_host(16, offset=0), dtype=np.float32)
            np.testing.assert_array_equal(readback, np.array([1.0, 77.0, 88.0, 4.0]))
            with pytest.raises(libtpu.TpuError):
                rb.copy_raw_device_to_host(8, offset=252)
        rb.close()

        with (
            client.compile("module @phase6_add { stablehlo.add }", fmt="mlir") as ex,
            ex.execute(0, [buf, buf]) as out_b,
        ):
            assert out_b.to_float_list() == [2.0, 154.0, 176.0, 8.0]

    assert _metric_sum("tpu.runtime.compile.count") > comp_before
    assert _metric_sum("tpu.runtime.execute.count") > exec_before
    summary = tpuz.get_core_state_summary(include_hlo_info=True)
    assert "state=READY" in summary and "last_program=" in summary
    xspace_bytes = tpuz.collect_xspace()
    assert b"/device:TPU:0" in xspace_bytes
    libtpu.set_init_args()

    # MultiSliceConfig RAII
    with libtpu.MultiSliceConfig() as msc:
        assert msc.num_slices() >= 1
        assert msc.num_devices_per_slice() >= 1
        assert msc.slice_id() == 0
        assert len(msc.serialize()) > 0
    msc.close()

    # XlaTransform register / list / unregister
    base_transforms = libtpu.list_xla_transforms()
    libtpu.register_xla_transform("py_phase6_custom_pass", pass_id=42)
    assert "py_phase6_custom_pass" in libtpu.list_xla_transforms()
    libtpu.unregister_xla_transform("py_phase6_custom_pass")
    assert libtpu.list_xla_transforms() == base_transforms

    # TpuEmbeddingEngine binary 0x00 / 0xFF protobuf roundtrips + error branches
    bin_seed = b"\x00\xff\x80\xfe\x00\x01\x7f\xff"
    with libtpu.EmbeddingEngine() as emb:
        part_out = emb.execute_partitioner(bin_seed)
        assert len(part_out) > 0
        mem_cfg = emb.configure_memory(bin_seed, num_inputs=2)
        assert len(mem_cfg) > 0
        collated = emb.collate_memory([mem_cfg, mem_cfg])
        assert len(collated) > 0
        with pytest.raises(libtpu.TpuError):
            emb.execute_partitioner(b"")
        with pytest.raises(libtpu.TpuError):
            emb.configure_memory(b"")
        with pytest.raises(libtpu.TpuError):
            emb.collate_memory([b""])
    emb.close()


def test_maturin_backend_hooks_and_wheel_injection(tmp_path: Path) -> None:
    """Verifies 100% of `scripts/maturin_backend.py` PEP 517 hooks and wheel `RECORD` logic.

    Args:
        tmp_path: Temporary workspace directory fixture.
    """
    assert mb._urlsafe_sha256_digest(b"abc").startswith("sha256=")

    with patch.dict("os.environ", {"CARGO_TARGET_DIR": str(tmp_path / "env_target")}):
        assert mb._resolve_cargo_target_dir(tmp_path) == tmp_path / "env_target"

    fake_meta = json.dumps({"target_directory": str(tmp_path / "meta_target")})
    with (
        patch.dict("os.environ", {"CARGO_TARGET_DIR": ""}),
        patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cargo"], 0, stdout=fake_meta, stderr=""),
        ),
    ):
        assert mb._resolve_cargo_target_dir(tmp_path) == tmp_path / "meta_target"

    empty_meta = json.dumps({"target_directory": ""})
    with (
        patch.dict("os.environ", {"CARGO_TARGET_DIR": ""}),
        patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cargo"], 0, stdout=empty_meta, stderr=""),
        ),
    ):
        assert mb._resolve_cargo_target_dir(tmp_path) == tmp_path / "target"

    with (
        patch.dict("os.environ", {"CARGO_TARGET_DIR": ""}),
        patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cargo"], 1, stdout="", stderr="err"),
        ),
    ):
        assert mb._resolve_cargo_target_dir(tmp_path) == tmp_path / "target"

    # `_find_or_build_pjrt_cdylib`: existing file vs cargo build vs failure.
    pre_dir = tmp_path / "python" / "libtpu"
    pre_dir.mkdir(parents=True)
    (pre_dir / "libtpu.dylib").write_bytes(b"PJRT_DYLIB")
    assert mb._find_or_build_pjrt_cdylib(tmp_path) == ("libtpu.dylib", b"PJRT_DYLIB")
    (pre_dir / "libtpu.dylib").unlink()

    def _populate_release(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        """Simulates `cargo build --release` populating `target/release/libtpu.so`.

        Args:
            *_args: Ignored `subprocess.run` positional arguments.
            **_kwargs: Ignored `subprocess.run` keyword arguments.

        Returns:
            Mock zero-exit `CompletedProcess`.
        """
        rel = tmp_path / "target" / "release"
        rel.mkdir(parents=True, exist_ok=True)
        (rel / "libtpu.so").write_bytes(b"BUILT_SO")
        return subprocess.CompletedProcess(["cargo"], 0, stdout="", stderr="")

    with (
        patch.object(mb, "_resolve_cargo_target_dir", return_value=tmp_path / "target"),
        patch.object(subprocess, "run", side_effect=_populate_release),
    ):
        assert mb._find_or_build_pjrt_cdylib(tmp_path) == ("libtpu.so", b"BUILT_SO")
    (tmp_path / "target" / "release" / "libtpu.so").unlink()

    with (
        patch.object(mb, "_resolve_cargo_target_dir", return_value=tmp_path / "target"),
        patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess(["cargo"], 0, stdout="", stderr=""),
        ),
        pytest.raises(RuntimeError, match="Failed to locate"),
    ):
        mb._find_or_build_pjrt_cdylib(tmp_path)

    # `inject_dropin_binaries_into_wheel`: missing RECORD/_C, injection, and idempotent re-run.
    no_rec_whl = tmp_path / "no_record.whl"
    with zipfile.ZipFile(no_rec_whl, "w") as zf:
        zf.writestr("libtpu/__init__.py", b"")
    with pytest.raises(RuntimeError, match="RECORD"):
        mb.inject_dropin_binaries_into_wheel(no_rec_whl, tmp_path)

    no_c_whl = tmp_path / "no_c.whl"
    with zipfile.ZipFile(no_c_whl, "w") as zf:
        zf.writestr("libtpu-0.0.54.dist-info/RECORD", b"")
    with pytest.raises(RuntimeError, match="_C"):
        mb.inject_dropin_binaries_into_wheel(no_c_whl, tmp_path)

    (pre_dir / "libtpu.dylib").write_bytes(b"PJRT_BIN")
    valid_whl = tmp_path / "libtpu-0.0.54-cp39-abi3-any.whl"
    with zipfile.ZipFile(valid_whl, "w") as zf:
        zf.writestr("libtpu/_C.abi3.so", b"PYO3_EXT")
        zf.writestr("libtpu-0.0.54.dist-info/RECORD", b"")

    mb.inject_dropin_binaries_into_wheel(valid_whl, tmp_path)
    # Second pass exercises already-present `sdk.so` and `libtpu.so` branches!
    mb.inject_dropin_binaries_into_wheel(valid_whl, tmp_path)
    with zipfile.ZipFile(valid_whl, "r") as zf:
        names = set(zf.namelist())
        assert {
            "libtpu/_C.abi3.so",
            "libtpu/sdk.so",
            "libtpu/libtpu.so",
            "libtpu/libtpu.dylib",
        } <= names

    (pre_dir / "libtpu.dylib").unlink()
    (pre_dir / "libtpu.so").write_bytes(b"PJRT_LINUX_SO")
    linux_whl = tmp_path / "libtpu-0.0.54-cp39-abi3-linux.whl"
    with zipfile.ZipFile(linux_whl, "w") as zf:
        zf.writestr("libtpu/_C.abi3.so", b"PYO3_EXT")
        zf.writestr("libtpu-0.0.54.dist-info/RECORD", b"")
    mb.inject_dropin_binaries_into_wheel(linux_whl, tmp_path)

    # Standard GIL vs free-threaded (`Py_GIL_DISABLED == 1`) + `LIBTPU_WHEEL_COMPATIBILITY` tag.
    with (
        patch.dict("os.environ", {"LIBTPU_WHEEL_COMPATIBILITY": ""}, clear=False),
        patch("sysconfig.get_config_var", return_value=0),
    ):
        assert mb._is_free_threaded_python() is False
        assert mb._effective_config_settings(None) is None
        assert mb._effective_config_settings({"build-args": "--locked"}) == {
            "build-args": "--locked"
        }
    with (
        patch.dict("os.environ", {"LIBTPU_WHEEL_COMPATIBILITY": "manylinux_2_28"}, clear=False),
        patch("sysconfig.get_config_var", return_value=0),
    ):
        assert mb._effective_config_settings(None) == {
            "build-args": ["--compatibility", "manylinux_2_28"]
        }
    with (
        patch.dict("os.environ", {"LIBTPU_WHEEL_COMPATIBILITY": ""}, clear=False),
        patch("sysconfig.get_config_var", return_value=1),
    ):
        assert mb._is_free_threaded_python() is True
        eff_none = mb._effective_config_settings(None)
        assert eff_none == {
            "build-args": [
                "--no-default-features",
                "--features=extension-module,freethreaded",
            ]
        }
        eff_str = mb._effective_config_settings({"build-args": "--locked"})
        assert eff_str == {
            "build-args": "--locked --no-default-features --features=extension-module,freethreaded"
        }
        eff_list = mb._effective_config_settings({"build-args": ["--locked"]})
        assert eff_list == {
            "build-args": [
                "--locked",
                "--no-default-features",
                "--features=extension-module,freethreaded",
            ]
        }

    # Verify `verify_built_wheel_release_budgets` across valid and all failure branches.
    budget_report = mb.verify_built_wheel_release_budgets(valid_whl)
    assert budget_report["wheel_bytes"] > 0
    assert budget_report["shared_lib_bytes"] == len(b"PJRT_BIN")
    with pytest.raises(RuntimeError, match="does not exist"):
        mb.verify_built_wheel_release_budgets(tmp_path / "missing.whl")
    with pytest.raises(RuntimeError, match="exceeds budget"):
        mb.verify_built_wheel_release_budgets(valid_whl, max_wheel_bytes=1)
    with pytest.raises(RuntimeError, match="RECORD"):
        mb.verify_built_wheel_release_budgets(no_rec_whl)
    with pytest.raises(RuntimeError, match="missing libtpu/libtpu.so"):
        mb.verify_built_wheel_release_budgets(no_c_whl)
    with pytest.raises(RuntimeError, match="Bundled libtpu/libtpu.so"):
        mb.verify_built_wheel_release_budgets(valid_whl, max_shared_lib_bytes=1)

    corrupt_rec_whl = tmp_path / "corrupt_record.whl"
    with zipfile.ZipFile(corrupt_rec_whl, "w") as zf:
        zf.writestr("libtpu/libtpu.so", b"SO")
        zf.writestr("libtpu/sdk.so", b"SDK")
        zf.writestr(
            "libtpu-0.0.54.dist-info/RECORD",
            "\nlibtpu/libtpu.so,sha256=BAD_DIGEST,2\nlibtpu-0.0.54.dist-info/RECORD,,\n",
        )
    with pytest.raises(RuntimeError, match="RECORD digest/size mismatch"):
        mb.verify_built_wheel_release_budgets(corrupt_rec_whl)

    # PEP 517 wrapper pass-throughs.
    mock_maturin = MagicMock()
    mock_maturin.get_requires_for_build_wheel.return_value = ["a"]
    mock_maturin.get_requires_for_build_sdist.return_value = ["b"]
    mock_maturin.get_requires_for_build_editable.return_value = ["c"]
    mock_maturin.prepare_metadata_for_build_wheel.return_value = "meta.dist-info"
    mock_maturin.prepare_metadata_for_build_editable.return_value = "edit.dist-info"
    mock_maturin.build_wheel.return_value = valid_whl.name
    mock_maturin.build_editable.return_value = "editable.whl"
    mock_maturin.build_sdist.return_value = "src.tar.gz"
    with patch.object(mb, "maturin", mock_maturin):
        assert mb.get_requires_for_build_wheel() == ["a"]
        assert mb.get_requires_for_build_sdist() == ["b"]
        assert mb.get_requires_for_build_editable() == ["c"]
        assert mb.prepare_metadata_for_build_wheel(str(tmp_path)) == "meta.dist-info"
        assert mb.prepare_metadata_for_build_editable(str(tmp_path)) == "edit.dist-info"
        assert mb.build_wheel(str(tmp_path)) == valid_whl.name
        assert mb.build_editable(str(tmp_path)) == "editable.whl"
        assert mb.build_sdist(str(tmp_path)) == "src.tar.gz"


def test_0_0_54_tcmalloc_configure_and_megascale_error_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifies `0.0.55` TCMalloc helpers, `configure_library_path`, and `sdk.debug` digest events.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest environment monkeypatch fixture.
        capsys: Pytest stdout/stderr capture fixture.
    """
    import libtpu.sdk.debug as sdk_debug

    maps_with_tc = tmp_path / "maps_tc"
    maps_with_tc.write_text(
        "7f0000000000-7f0000010000 r-xp 00000000 08:01 123 /usr/lib/libtcmalloc.so.4\n",
        encoding="utf-8",
    )
    maps_without_tc = tmp_path / "maps_plain"
    maps_without_tc.write_text(
        "7f0000000000-7f0000010000 r-xp 00000000 08:01 123 /usr/lib/libc.so.6\n",
        encoding="utf-8",
    )
    missing_maps = tmp_path / "no_such_maps"

    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.delenv("LIBTPU_WARN_TCMALLOC", raising=False)

    # _has_tcmalloc branches: LD_PRELOAD, non-linux, linux OSError, linux with/without tcmalloc
    assert libtpu._has_tcmalloc(maps_path=maps_with_tc, platform="darwin") is False
    assert libtpu._has_tcmalloc(maps_path=missing_maps, platform="linux") is False
    assert libtpu._has_tcmalloc(maps_path=maps_without_tc, platform="linux") is False
    assert libtpu._has_tcmalloc(maps_path=maps_with_tc, platform="linux") is True
    monkeypatch.setenv("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4")
    assert libtpu._has_tcmalloc(maps_path=missing_maps, platform="darwin") is True
    monkeypatch.delenv("LD_PRELOAD", raising=False)

    # _suggest_tcmalloc_preload: default off, non-linux, linux+tc, stderr=None, stderr tip
    import sys as _sys

    _ = capsys.readouterr()
    libtpu._suggest_tcmalloc_preload(maps_path=maps_without_tc, platform="linux")
    libtpu._suggest_tcmalloc_preload(
        maps_path=maps_without_tc,
        platform="darwin",
        force_check=True,
    )
    libtpu._suggest_tcmalloc_preload(
        maps_path=maps_with_tc,
        platform="linux",
        force_check=True,
    )
    assert capsys.readouterr().err == ""
    with monkeypatch.context() as mp_stderr:
        mp_stderr.setattr(_sys, "stderr", None)
        libtpu._suggest_tcmalloc_preload(
            maps_path=maps_without_tc,
            platform="linux",
            force_check=True,
        )
    libtpu._suggest_tcmalloc_preload(
        maps_path=maps_without_tc,
        platform="linux",
        force_check=True,
    )
    assert (
        capsys.readouterr().err == "Tip: For better libtpu host performance, consider installing "
        "google-perftools and preloading libtcmalloc via LD_PRELOAD.\n"
    )

    # configure_library_path for_jax / for_torchtpu / for_tensorflow
    monkeypatch.delenv("TPU_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH", raising=False)
    monkeypatch.setenv("PJRT_TPU_LIBRARY_PATH", "/stale/proxy.so")
    resolved_tf = libtpu.configure_library_path(for_tensorflow=True)
    assert resolved_tf != ""
    assert "PJRT_TPU_LIBRARY_PATH" not in os.environ
    assert os.environ.get("TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH") == resolved_tf
    monkeypatch.setenv("PJRT_TPU_LIBRARY_PATH", "/stale/proxy2.so")
    assert libtpu.configure_library_path(for_torchtpu=True) == resolved_tf
    assert "PJRT_TPU_LIBRARY_PATH" not in os.environ

    # MegascaleErrorDigestEvent full + sparse + listener callback + core_info None branch
    received: list[sdk_debug.MegascaleErrorDigestEvent] = []
    digest_cb_id = sdk_debug.register_megascale_digest_callback(received.append)
    sdk_debug._trigger_debug_callback_for_test(is_megascale_error_digest=True)
    assert len(received) == 1
    full_ev = received[0]
    assert sdk_debug.get_last_triggered_megascale_digest() == full_ev
    assert full_ev.metadata.first_error_type == "HANG_DETECTED"
    assert full_ev.payload.potential_cause == "BAD_TPU_CHIP"
    assert len(full_ev.payload.potential_culprit_workers) == 1
    assert full_ev.payload.potential_culprit_workers[0].worker_id == "slice1-task0"
    assert full_ev.payload.potential_culprit_workers[0].core_info is not None
    assert full_ev.payload.potential_culprit_workers[0].core_info.chip_id == 1
    assert full_ev.payload.faulty_network_links[0].src_worker_id == "slice0-task1"
    assert full_ev.payload.error_messages[0].error_message == "Send RPC timeout"

    sdk_debug._trigger_debug_callback_for_test(is_megascale_error_digest_sparse=True)
    assert len(received) == 2
    sparse_ev = received[1]
    assert sparse_ev.payload.potential_culprit_workers == ()
    assert sparse_ev.payload.faulty_network_links == ()
    assert sparse_ev.payload.error_messages == ()

    # Cover core_info is None branch in decode_megascale_error_digest via mocked raw tuple
    with patch.object(
        libtpu.sdk.load_native_sdk_module(),
        "decode_megascale_error_digest",
        return_value=(
            "HANG_DETECTED",
            "BAD_TPU_CHIP",
            [("w0", "h0", False, -1, -1, "")],
            [],
            [],
            0,
            "",
            "summary",
        ),
    ):
        no_ci_ev = sdk_debug.decode_megascale_error_digest(b"stub")
        assert no_ci_ev.payload.potential_culprit_workers[0].core_info is None

    sdk_debug.unregister_debug_callback(digest_cb_id)
    sdk_debug._trigger_debug_callback_for_test(is_megascale_error_digest=True)
    assert len(received) == 2


def test_phase6_pmu_telemetry_vfio_bar2_stepwatch_and_megascale_stall(tmp_path: Path) -> None:
    """Verifies `PmuTelemetrySnapshot`, `VfioBar2PinningStats`, `Stepwatch` PMU, and `sdk.debug`.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    import libtpu.sdk.debug as sdk_debug
    import libtpu.sdk.diagnostics as sdk_diag
    from libtpu.sdk import tpumonitoring, tpuz

    pmu0 = tpumonitoring.get_pmu_telemetry_snapshot(0)
    assert pmu0.device_id == 0
    assert pmu0.total_step_cycles >= 1_000
    assert pmu0.pll_frequency_khz >= 700_000
    assert pmu0.ring_overflow_count >= 0
    assert pmu0.calibrated_wall_duration_ns > 0
    assert isinstance(pmu0.ptp_clock_offset_ns, int)
    assert pmu0.ocs_sync_epoch >= 1
    assert 0.0 <= pmu0.mxu_utilization_pct() <= 100.0
    assert 0.0 <= pmu0.hbm_occupancy_pct() <= 100.0
    assert pmu0.hbm_bw_gbps() > 0.0
    assert pmu0.sc_dedup_ratio() >= 1.0

    # Cover active `sc_unique_ids > 0` branch on `sc_dedup_ratio()`
    active_sc_pmu = tpuz.PmuTelemetrySnapshot(
        device_id=0,
        mxu_utilization_bps=9850,
        hbm_occupancy_bps=7500,
        mxu_busy_cycles=9850,
        vpu_busy_cycles=2500,
        total_step_cycles=10000,
        hbm_read_bytes=65536,
        hbm_write_bytes=65536,
        hbm_bw_gbps_x100=120000,
        vmem_bank_conflict_stalls=25_000,
        vmem_peak_bytes=1_048_576,
        sc_unique_ids=128,
        sc_coalesced_updates=512,
        sc_spmem_dma_cycles=600,
        ici_tx_bytes=262_144,
        ici_rx_bytes=262_144,
        ici_credit_stall_cycles=30_000,
        ici_fec_corrected=1,
        h2d_pinned_bytes=16_777_216,
        h2d_zero_copy_hits=2,
        h2d_hugepage_arena_hits=4,
    )
    assert active_sc_pmu.sc_dedup_ratio() == 4.0

    with pytest.raises(libtpu.TpuError):
        tpumonitoring.get_pmu_telemetry_snapshot(-1)
    with pytest.raises(libtpu.TpuError):
        tpuz.get_pmu_telemetry_snapshot(64)

    bar2 = tpuz.get_vfio_bar2_stats()
    assert bar2.within_vma_budget(2) is True

    # Stepwatch PMU stall trigger evaluation: healthy vs VMEM vs ICI credit stalls
    healthy_pmu = tpumonitoring.PmuTelemetrySnapshot(
        device_id=0,
        mxu_utilization_bps=9500,
        hbm_occupancy_bps=5000,
        mxu_busy_cycles=9500,
        vpu_busy_cycles=2000,
        total_step_cycles=10000,
        hbm_read_bytes=4096,
        hbm_write_bytes=4096,
        hbm_bw_gbps_x100=10000,
        vmem_bank_conflict_stalls=0,
        vmem_peak_bytes=65536,
        sc_unique_ids=0,
        sc_coalesced_updates=0,
        sc_spmem_dma_cycles=0,
        ici_tx_bytes=0,
        ici_rx_bytes=0,
        ici_credit_stall_cycles=0,
        ici_fec_corrected=0,
        h2d_pinned_bytes=0,
        h2d_zero_copy_hits=0,
        h2d_hugepage_arena_hits=0,
    )
    assert sdk_diag.evaluate_stepwatch_pmu_stall_triggers(healthy_pmu) == []
    both_trigs = sdk_diag.evaluate_stepwatch_pmu_stall_triggers(active_sc_pmu)
    assert len(both_trigs) == 2

    stall_pb_no_meta = tmp_path / "stall_empty.pb"
    stall_pb_no_meta.write_bytes(b"")
    # 1. `include_live_pmu_triggers=True` with healthy PMU -> no `artifact_metadata` synthesized
    with patch.object(sdk_diag, "get_pmu_telemetry_snapshot", return_value=healthy_pmu):
        rep_healthy = sdk_diag.read_stall_summaries(
            stall_pb_no_meta, include_live_pmu_triggers=True
        )
        assert "artifact_metadata" not in rep_healthy
    # 2. `include_live_pmu_triggers=True` with stalled PMU and no prior metadata -> synthesizes it
    with patch.object(sdk_diag, "get_pmu_telemetry_snapshot", return_value=active_sc_pmu):
        rep_synth = sdk_diag.read_stall_summaries(stall_pb_no_meta, include_live_pmu_triggers=True)
        assert "artifact_metadata" in rep_synth
        assert len(rep_synth["artifact_metadata"]["triggers"]) == 2
    # 3. `include_live_pmu_triggers=True` with stalled PMU and existing metadata -> extends triggers
    stall_pb_with_meta = tmp_path / "stall_with_meta.pb"
    # Field 2 (wire type 2) -> empty StallArtifactMetadata submessage `b"\x12\x02\x08\x01"`
    stall_pb_with_meta.write_bytes(b"\x12\x02\x08\x01")
    with patch.object(sdk_diag, "get_pmu_telemetry_snapshot", return_value=active_sc_pmu):
        rep_ext = sdk_diag.read_stall_summaries(stall_pb_with_meta, include_live_pmu_triggers=True)
        assert "artifact_metadata" in rep_ext
        assert len(rep_ext["artifact_metadata"]["triggers"]) == 2

    # MegascaleErrorDigestEvent PMU stall synthesis: healthy (None), ICI stall, and VMEM stall
    with patch.object(sdk_debug, "get_pmu_telemetry_snapshot", return_value=healthy_pmu):
        assert sdk_debug.synthesize_pmu_stall_megascale_digest() is None
    ici_digest = sdk_debug.synthesize_pmu_stall_megascale_digest(active_sc_pmu)
    assert ici_digest is not None
    assert ici_digest.payload.potential_cause == "PMU_ICI_CREDIT_BACKPRESSURE"
    vmem_only_pmu = tpumonitoring.PmuTelemetrySnapshot(
        **{**healthy_pmu.__dict__, "vmem_bank_conflict_stalls": 25_000}
    )
    vmem_digest = sdk_debug.synthesize_pmu_stall_megascale_digest(vmem_only_pmu)
    assert vmem_digest is not None
    assert vmem_digest.payload.potential_cause == "PMU_VMEM_BANK_CONFLICT_STALL"


def test_query_execution_backend_provenance_all_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `libtpu.sdk.diagnostics.query_execution_backend` across all target modes.

    Args:
        tmp_path: Temporary pytest directory for synthetic `sysfs` and `/dev` trees.
        monkeypatch: Pytest environment and attribute patcher.
    """
    from libtpu import TpuError
    from libtpu.sdk import diagnostics as sdk_diag

    monkeypatch.delenv("LIBTPU_REQUIRE_REAL_HARDWARE", raising=False)
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)

    missing_pci = tmp_path / "no_sysfs"
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()

    # 1. Non-existent sysfs in auto mode -> VirtualEmulator
    rep_none = sdk_diag.query_execution_backend(sysfs_pci_dir=missing_pci, dev_root=dev_dir)
    assert rep_none["backend"] == "VirtualEmulator"
    assert rep_none["is_emulated"] is True
    assert rep_none["is_physical_silicon"] is False
    assert rep_none["target_mode"] == "PhysicalSiliconOrOfflineEmulator"
    assert rep_none["pci_devices_detected"] == 0

    # 2. Synthetic sysfs entries (non-directory/missing vendor, non-0x1ae0, missing dev node,
    #    regular-file dev node with require_char_device=True vs False)
    pci_dir = tmp_path / "pci"
    pci_dir.mkdir()
    (pci_dir / "0000:00:00.0").mkdir()  # no vendor file
    other_dev = pci_dir / "0000:00:01.0"
    other_dev.mkdir()
    (other_dev / "vendor").write_text("0x8086\n", encoding="utf-8")
    gve_nic = pci_dir / "0000:00:05.0"
    gve_nic.mkdir()
    (gve_nic / "vendor").write_text("0x1ae0\n", encoding="utf-8")
    (gve_nic / "device").write_text("0x0042\n", encoding="utf-8")
    tpu_dev = pci_dir / "0000:00:08.0"
    tpu_dev.mkdir()
    (tpu_dev / "vendor").write_text("0x1ae0\n", encoding="utf-8")
    (tpu_dev / "device").write_text("0x006f\n", encoding="utf-8")
    tpu_no_devfile = pci_dir / "0000:00:09.0"
    tpu_no_devfile.mkdir()
    (tpu_no_devfile / "vendor").write_text("0x1ae0\n", encoding="utf-8")

    # Missing /dev/vfio/vfio and /dev/accel* -> 0 detected
    rep_no_dev = sdk_diag.query_execution_backend(sysfs_pci_dir=pci_dir, dev_root=dev_dir)
    assert rep_no_dev["pci_devices_detected"] == 0

    vfio_dir = dev_dir / "vfio"
    vfio_dir.mkdir()
    (vfio_dir / "vfio").write_bytes(b"")
    # Regular file rejected when require_char_device=True in auto mode
    rep_reg = sdk_diag.query_execution_backend(
        sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=True
    )
    assert rep_reg["backend"] == "VirtualEmulator"
    # Accepted when require_char_device=False -> auto-activates physical silicon!
    rep_phys = sdk_diag.query_execution_backend(
        sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
    )
    assert rep_phys["backend"] == "PhysicalTpuSilicon"
    assert rep_phys["pci_attachment"] == "LinuxVfioPci"
    assert rep_phys["compute_provenance"] == "PhysicalAsicTensorCore"
    assert rep_phys["is_physical_silicon"] is True
    assert rep_phys["pci_devices_detected"] == 2

    # Gasket `/dev/accel0`, `--xla_tpu_hw_dispatch=false`, `pci_attached_cpu`, & external proxy
    (dev_dir / "accel0").write_bytes(b"")
    rep_gasket = sdk_diag.query_execution_backend(
        sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
    )
    assert rep_gasket["pci_attachment"] == "LinuxGasketAccel"
    assert rep_gasket["compute_provenance"] == "PhysicalAsicTensorCore"

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_hw_dispatch=false")
    rep_hw_off = sdk_diag.query_execution_backend(
        sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
    )
    assert rep_hw_off["compute_provenance"] == "HostCpuSimdRuntime"

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--tpu_driver_mode=pci_attached_cpu")
    rep_pci_cpu = sdk_diag.query_execution_backend(
        sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
    )
    assert rep_pci_cpu["target_mode"] == "PciAttachedHostCpu"
    assert rep_pci_cpu["pci_attachment"] == "LinuxGasketAccel"
    assert rep_pci_cpu["compute_provenance"] == "HostCpuSimdRuntime"

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_hw_dispatch=true")
    rep_hw_disp = sdk_diag.query_execution_backend(
        sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
    )
    assert rep_hw_disp["compute_provenance"] == "PhysicalAsicTensorCore"

    monkeypatch.setenv("PJRT_TPU_LIBRARY_PATH", "/opt/official/libtpu.so")
    rep_proxy = sdk_diag.query_execution_backend(
        sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
    )
    assert rep_proxy["compute_provenance"] == "ExternalPjrtPluginProxy"
    assert (
        sdk_diag.query_pci_attachment(
            sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
        )
        == "LinuxGasketAccel"
    )
    assert (
        sdk_diag.query_compute_provenance(
            sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
        )
        == "ExternalPjrtPluginProxy"
    )
    monkeypatch.delenv("PJRT_TPU_LIBRARY_PATH", raising=False)

    # Exercise C FFI `cdll_override` success and non-zero fallback branches
    import ctypes as _ct

    class _FakeCdllOk:
        """Fake CDLL double returning zero status for provenance queries."""

        @staticmethod
        def libtpu_rs_query_pci_attachment(_cli: object, out_ptr: _ct._CArgObject) -> object:
            """Populates `out_ptr` with `LinuxVfioPci` (`1`) and returns `code=0`.

            Args:
                _cli: Unused client handle.
                out_ptr: Output pointer to `c_uint8`.
            """
            from libtpu.sdk._simd_diagnostics import _CLibTpuCStatus

            _ct.cast(out_ptr, _ct.POINTER(_ct.c_uint8)).contents.value = 1
            return _CLibTpuCStatus(0, 0, None)

        @staticmethod
        def libtpu_rs_query_compute_provenance(
            _cli: object, _dev: object, out_ptr: _ct._CArgObject
        ) -> object:
            """Populates `out_ptr` with `PhysicalAsicTensorCore` (`3`) and returns `code=0`.

            Args:
                _cli: Unused client handle.
                _dev: Unused device ordinal.
                out_ptr: Output pointer to `c_uint8`.
            """
            from libtpu.sdk._simd_diagnostics import _CLibTpuCStatus

            _ct.cast(out_ptr, _ct.POINTER(_ct.c_uint8)).contents.value = 3
            return _CLibTpuCStatus(0, 0, None)

    class _FakeCdllErr:
        """Fake CDLL double returning non-zero status (`code=14`) for provenance queries."""

        @staticmethod
        def libtpu_rs_query_pci_attachment(_cli: object, _out_ptr: object) -> object:
            """Simulates a failing `libtpu_rs_query_pci_attachment` C ABI call.

            Args:
                _cli: Unused client handle.
                _out_ptr: Unused output pointer.
            """
            from libtpu.sdk._simd_diagnostics import _CLibTpuCStatus

            return _CLibTpuCStatus(14, 0, None)

        @staticmethod
        def libtpu_rs_query_compute_provenance(
            _cli: object, _dev: object, _out_ptr: object
        ) -> object:
            """Simulates a failing `libtpu_rs_query_compute_provenance` C ABI call.

            Args:
                _cli: Unused client handle.
                _dev: Unused device ordinal.
                _out_ptr: Unused output pointer.
            """
            from libtpu.sdk._simd_diagnostics import _CLibTpuCStatus

            return _CLibTpuCStatus(14, 0, None)

    assert sdk_diag.query_pci_attachment(cdll_override=_FakeCdllOk()) == "LinuxVfioPci"
    assert (
        sdk_diag.query_compute_provenance(device_id=0, cdll_override=_FakeCdllOk())
        == "PhysicalAsicTensorCore"
    )
    assert (
        sdk_diag.query_pci_attachment(
            cdll_override=_FakeCdllErr(),
            sysfs_pci_dir=pci_dir,
            dev_root=dev_dir,
            require_char_device=False,
        )
        == "LinuxGasketAccel"
    )
    assert (
        sdk_diag.query_compute_provenance(
            cdll_override=_FakeCdllErr(),
            sysfs_pci_dir=pci_dir,
            dev_root=dev_dir,
            require_char_device=False,
        )
        == "PhysicalAsicTensorCore"
    )
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)

    # 3. VirtualEmulatorOnly mode (`--tpu_driver_mode=simulated`)
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--tpu_driver_mode=simulated --xla_tpu_other=1")
    rep_sim = sdk_diag.query_execution_backend(
        sysfs_pci_dir=pci_dir, dev_root=dev_dir, require_char_device=False
    )
    assert rep_sim["backend"] == "VirtualEmulator"
    assert rep_sim["target_mode"] == "VirtualEmulatorOnly"

    # 4. Conflict between LIBTPU_REQUIRE_REAL_HARDWARE=1 and --tpu_driver_mode=simulated
    monkeypatch.setenv("LIBTPU_REQUIRE_REAL_HARDWARE", "1")
    with pytest.raises(TpuError):
        sdk_diag.query_execution_backend(sysfs_pci_dir=pci_dir, dev_root=dev_dir)

    # 5. PhysicalSiliconStrict failure on empty sysfs -> VfioContainerAttachError TpuError
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--tpu_driver_mode=hardware")
    with pytest.raises(TpuError) as exc_info:
        sdk_diag.query_execution_backend(sysfs_pci_dir=missing_pci, dev_root=dev_dir)
    assert exc_info.value.silicon_variant_tag() == "VfioContainerAttachError"

    # 6. PhysicalSiliconStrict success on populated 0x1ae0 sysfs + flag toggles
    monkeypatch.setenv("LIBTPU_REQUIRE_REAL_HARDWARE", "0")
    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        "--tpu_require_real_hardware=false --tpu_require_real_hardware=true",
    )
    rep_strict_ok = sdk_diag.query_execution_backend(sysfs_pci_dir=pci_dir, dev_root=dev_dir)
    assert rep_strict_ok["backend"] == "PhysicalTpuSilicon"
    assert rep_strict_ok["target_mode"] == "PhysicalSiliconStrict"

    # 7. Malformed env / flag errors
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--tpu_driver_mode=bogus")
    with pytest.raises(TpuError):
        sdk_diag.query_execution_backend(sysfs_pci_dir=missing_pci, dev_root=dev_dir)

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--tpu_require_real_hardware=maybe")
    with pytest.raises(TpuError):
        sdk_diag.query_execution_backend(sysfs_pci_dir=missing_pci, dev_root=dev_dir)

    monkeypatch.setenv("LIBTPU_REQUIRE_REAL_HARDWARE", "bad_bool")
    with pytest.raises(TpuError):
        sdk_diag.query_execution_backend(sysfs_pci_dir=missing_pci, dev_root=dev_dir)
