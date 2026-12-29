"""Unit test suite for the `libtpu` and `libtpu.sdk` Python packages achieving 100% coverage."""

from __future__ import annotations

import ast
import ctypes
import importlib.metadata
import json
import os
import struct
from pathlib import Path
from unittest import mock

import pytest

import libtpu
import libtpu.sdk
import libtpu.sdk.slice as sdk_slice
from libtpu.sdk import debug, diagnostics, tpumonitoring, tpuz


def test_library_path_and_init_args(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies `get_library_path`, `configure_library_path`, and `set_init_args` / `get_init_args`.

    Args:
        monkeypatch: Pytest fixture for environment and attribute patching.
    """
    path = libtpu.get_library_path()
    assert Path(path).exists()

    with mock.patch.object(Path, "exists", return_value=False):
        fallback = libtpu.get_library_path()
        assert fallback.endswith("libtpu.dylib")

    monkeypatch.delenv("TPU_LIBRARY_PATH", raising=False)
    configured = libtpu.configure_library_path()
    assert configured == path
    assert os.environ["TPU_LIBRARY_PATH"] == path

    monkeypatch.setenv("TPU_LIBRARY_PATH", "/custom/libtpu.so")
    assert libtpu.configure_library_path() == "/custom/libtpu.so"
    assert libtpu.configure_library_path(for_jax=False) == "/custom/libtpu.so"

    monkeypatch.setenv("LIBTPU_PJRT_API_MINOR_VERSION", "120")
    monkeypatch.delenv("LIBTPU_PJRT_API_MINOR_VERSION", raising=False)
    with mock.patch(
        "importlib.metadata.version",
        side_effect=importlib.metadata.PackageNotFoundError("jaxlib"),
    ):
        libtpu.configure_library_path(for_jax=True)
        assert "LIBTPU_PJRT_API_MINOR_VERSION" not in os.environ

    with mock.patch("importlib.metadata.version", return_value="0.4.38"):
        libtpu.configure_library_path(for_jax=True)
        assert os.environ["LIBTPU_PJRT_API_MINOR_VERSION"] == "54"
        # Pre-set minor version is preserved
        libtpu.configure_library_path(for_jax=True)
        assert os.environ["LIBTPU_PJRT_API_MINOR_VERSION"] == "54"

    monkeypatch.delenv("LIBTPU_PJRT_API_MINOR_VERSION", raising=False)
    with mock.patch("importlib.metadata.version", return_value="0.6.2"):
        libtpu.configure_library_path(for_jax=True)
        assert "LIBTPU_PJRT_API_MINOR_VERSION" not in os.environ

    monkeypatch.delenv("LIBTPU_PJRT_API_MINOR_VERSION", raising=False)
    with mock.patch("importlib.metadata.version", return_value="0.9.0"):
        libtpu.configure_library_path(for_jax=True)
        assert "LIBTPU_PJRT_API_MINOR_VERSION" not in os.environ

    monkeypatch.setenv("LIBTPU_INIT_ARGS", "")
    monkeypatch.delenv("LIBTPU_INIT_ARGS")
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "")
    monkeypatch.delenv("TPU_ACCELERATOR_TYPE")
    libtpu.set_init_args()
    assert libtpu.get_init_args() == []
    libtpu.set_init_args(["--tpu_generation=v6e", "--xla_tpu_allow_async_allocations=true"])
    assert libtpu.get_init_args() == [
        "--tpu_generation=v6e",
        "--xla_tpu_allow_async_allocations=true",
    ]
    libtpu.set_init_args("--tpu_generation=v6e", "--chips_per_host=1,1,1")
    assert libtpu.get_init_args() == ["--tpu_generation=v6e", "--chips_per_host=1,1,1"]
    with libtpu.TpuClient() as env_client:
        assert env_client.device_count() == 1
        assert "v6" in env_client.devices()[0].device_kind().lower()
    with pytest.raises(TypeError):
        libtpu.set_init_args([123])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        libtpu.set_init_args("--tpu_generation=v6e", ["--bad"])  # type: ignore[call-overload]
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "---")
    with pytest.raises(libtpu.TpuError):
        libtpu.TpuClient()
    libtpu.set_init_args("--tpu_generation=v4")
    assert libtpu.get_init_args() == ["--tpu_generation=v4"]
    assert libtpu.initialize() == "/custom/libtpu.so"
    assert libtpu.initialize(["--tpu_generation=v5p"]) == "/custom/libtpu.so"
    assert libtpu.get_init_args() == ["--tpu_generation=v5p"]
    assert libtpu.Client is libtpu.TpuClient
    assert libtpu.DeviceBuffer is libtpu.TpuBuffer
    assert libtpu.LoadedExecutable is libtpu.TpuExecutable
    assert libtpu.TpuGeneration.V6E.value == 7
    assert libtpu.DataType.F32.value == 11

    coord = libtpu.DistributedCoordinatorClient()
    coord.put_key_value("topo/0", b"local_topo")
    assert coord.get_key_value("topo/0") == b"local_topo"
    assert coord.try_get_key_value("topo/0") == b"local_topo"
    assert coord.try_get_key_value("missing") is None
    assert coord.get_key_value_dir("topo/") == {"topo/0": b"local_topo"}
    with pytest.raises(libtpu.TpuError):
        coord.get_key_value("missing")
    assert coord.wait_at_barrier(1) == 1
    assert coord.wait_at_barrier(1) == 2
    assert coord.cancel_barrier(1) is True
    assert coord.cancel_barrier(1) is False


def test_client_buffer_executable_and_profiler() -> None:
    """Verifies `TpuClient`, `TpuBuffer`, `TpuExecutable`, `TpuProfiler`, and `TpuError`."""
    client = libtpu.TpuClient()
    assert client.device_count() == 4

    b0 = client.buffer_from_floats(0, [1.5, 2.5, 3.5, 4.5])
    b1 = client.buffer_from_floats(0, [10.0, 20.0, 30.0, 40.0])

    with pytest.raises(libtpu.TpuError) as exc_info:
        client.buffer_from_floats(99, [1.0, 2.0, 3.0, 4.0])
    assert exc_info.value.code == 5
    assert exc_info.value.error_code() == libtpu.ErrorCode.NOT_FOUND
    assert libtpu.TpuError(999, "oob").error_code() == libtpu.ErrorCode.UNKNOWN
    assert libtpu.TpuError(-1, "neg").error_code() == libtpu.ErrorCode.UNKNOWN

    with pytest.raises(libtpu.TpuError):
        client.compile("SYNTAX_ERROR", fmt="mlir")

    executable = client.compile("module @add { stablehlo.add }", fmt="mlir")
    assert len(executable.fingerprint()) == 32
    assert executable.flops() >= 4.0
    assert b"stablehlo.add" in executable.optimized_program_bytes()
    ser_bytes = executable.serialize()
    with (
        client.deserialize_executable(ser_bytes) as deser_exec,
        client.copy_buffer_to_device(b0, 1) as copied_b0,
        client.copy_buffer_to_device(b1, 1) as copied_b1,
        deser_exec.execute(1, [copied_b0, copied_b1]) as out_buf,
    ):
        assert copied_b0.to_float_list() == [1.5, 2.5, 3.5, 4.5]
        assert out_buf.shape() == (4,)
        assert out_buf.dtype() == libtpu.DataType.F32
        assert out_buf.tile_count() == 1
        assert out_buf.to_float_list() == [11.5, 22.5, 33.5, 44.5]

    with pytest.raises(libtpu.TpuError):
        executable.execute(99, [b0, b1])

    multi_outs = executable.execute_multi(0, [b0, b1], num_outputs=1)
    assert len(multi_outs) == 1
    assert multi_outs[0].to_float_list() == [11.5, 22.5, 33.5, 44.5]
    multi_outs[0].close()

    sharded_outs = executable.execute_sharded([[b0, b1]], num_outputs=1)
    assert len(sharded_outs) == 1
    assert sharded_outs[0][0].to_float_list() == [11.5, 22.5, 33.5, 44.5]
    sharded_outs[0][0].close()

    cost_dict = executable.cost_analysis()
    assert cost_dict["flops"] >= 4.0
    assert "bytes_accessed" in cost_dict

    # Rectangular 2x3 * 3x2 -> 2x2 dot_general execution
    m0 = client.buffer_from_floats(0, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dims=[2, 3])
    m1 = client.buffer_from_floats(0, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dims=[3, 2])
    dot_exec = client.compile(
        "module @rect_dot { func.func @main("
        "%arg0: tensor<2x3xf32>, %arg1: tensor<3x2xf32>) -> tensor<2x2xf32> {\n"
        " %0 = stablehlo.dot_general %arg0, %arg1 : "
        "(tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>\n"
        " return %0 : tensor<2x2xf32>\n} }",
        fmt="mlir",
    )
    dot_out = dot_exec.execute(0, [m0, m1])
    assert dot_out.shape() == (2, 2)
    assert dot_out.to_float_list() == [22.0, 28.0, 49.0, 64.0]
    dot_out.close()
    dot_exec.close()
    m0.close()
    m1.close()

    i0 = client.buffer_from_ints(0, [10, 20, 30, 40])
    i1 = client.buffer_from_ints(0, [1, 2, 3, 4])
    exec_s32 = client.compile("module @add_s32 { s32_add }", fmt="mlir")
    out_s32 = exec_s32.execute(0, [i0, i1])
    assert out_s32.to_int_list() == [11, 22, 33, 44]
    out_s32.close()
    i0.close()
    i1.close()
    exec_s32.close()

    for dt in libtpu.DataType:
        assert dt.bit_size() >= 0
        assert dt.byte_size_for_elements(4) >= 0
        assert len(dt.numpy_typestr()) >= 3
        assert 0 <= dt.dlpack_type_code() <= 6

    bf16_buf = client.buffer_from_bytes(
        0, libtpu.DataType.BF16, b"\x80\x3f\x00\x40\x40\x40\x80\x40", [2, 2]
    )
    assert bf16_buf.dtype() == libtpu.DataType.BF16
    assert bf16_buf.shape() == (2, 2)
    assert bf16_buf.byte_size() == 8
    assert bf16_buf.to_bytes() == b"\x80\x3f\x00\x40\x40\x40\x80\x40"
    assert bf16_buf.to_float_list() == [1.0, 2.0, 3.0, 4.0]
    assert bf16_buf.__array_interface__["typestr"] == "|V2"
    bf16_buf.close()

    f64_buf = client.buffer_from_bytes(0, libtpu.DataType.F64, struct.pack("<2d", 1.25, 2.5), [2])
    assert f64_buf.to_float_list() == [1.25, 2.5]
    assert f64_buf.__array_interface__["typestr"] == "<f8"
    f64_buf.close()

    f16_buf = client.buffer_from_bytes(0, libtpu.DataType.F16, struct.pack("<2e", 1.5, 2.5), [2])
    assert f16_buf.to_float_list() == [1.5, 2.5]
    assert f16_buf.__array_interface__["typestr"] == "<f2"
    f16_buf.close()

    s16_buf = client.buffer_from_bytes(0, libtpu.DataType.S16, struct.pack("<2h", -10, 20), [2])
    assert s16_buf.to_int_list() == [-10, 20]
    assert s16_buf.__array_interface__["typestr"] == "<i2"
    s16_buf.close()

    s4_buf = client.buffer_from_bytes(0, libtpu.DataType.S4, b"\x12\x34", [4])
    assert s4_buf.dtype() == libtpu.DataType.S4
    assert s4_buf.byte_size() == 2
    assert s4_buf.to_bytes() == b"\x12\x34"
    assert bytes(s4_buf.to_memoryview()) == b"\x12\x34"
    assert s4_buf.__array_interface__["typestr"] == "|V1"
    assert b0.__array_interface__["typestr"] == "<f4"
    assert b0.__dlpack_device__() == (14, 0)
    assert b0.__dlpack__(stream=None) is not None
    s4_buf.close()

    with libtpu.PhaseCompiler() as pc:
        assert len(pc.phase_names()) == 5
        assert (
            pc.run_phase("hlo_verification", b"module {}") == b"PHASE[hlo_verification]:module {}"
        )
        assert b"PHASE[binary_serialization]:" in pc.run_all_phases(b"module {}")
        with pytest.raises(libtpu.TpuError):
            pc.run_phase("invalid_phase", b"module {}")
    pc.close()

    with libtpu.MegascaleContext(num_slices=4, slice_id=1) as ms:
        assert ms.num_slices() == 4
        assert ms.slice_id() == 1
        assert len(ms.serialize_config()) > 0
        assert ms.barrier() == 1
    ms.close()

    with (
        libtpu.Communicator([0, 1]) as comm0,
        libtpu.Communicator([0, 1]) as comm1,
        client.buffer_from_floats(0, [0.0, 0.0]) as b0_shard,
        client.buffer_from_floats(1, [0.0, 0.0]) as b1_shard,
        client.buffer_from_floats(0, [0.0] * 8) as b0_gat,
        client.buffer_from_floats(1, [0.0] * 8) as b1_gat,
        client.buffer_from_floats(1, [10.0, 20.0, 30.0, 40.0]) as b1_dev1,
    ):
        assert comm0.device_ids() == (0, 1)
        assert "TpuCollectiveCommunicator" in comm0.to_string()
        comm0.all_reduce(b0, b1, reduction_op=0)
        comm1.all_reduce(b1_dev1, b1, reduction_op=0)
        comm0.reduce_scatter(b0, b0_shard, reduction_op=0)
        comm1.reduce_scatter(b1_dev1, b1_shard, reduction_op=0)
        assert b0_shard.to_float_list() == [11.5, 22.5]
        assert b1_shard.to_float_list() == [33.5, 44.5]
        comm0.all_gather(b0, b0_gat)
        comm1.all_gather(b1_dev1, b1_gat)
        assert b0_gat.to_float_list()[:4] == [1.5, 2.5, 3.5, 4.5]
        assert b0_gat.to_float_list()[4:] == [10.0, 20.0, 30.0, 40.0]
        comm0.all_to_all(b0, b1)
        comm1.all_to_all(b1_dev1, b1)
        comm0.collective_permute(b0, b1)
        comm1.collective_permute(b1_dev1, b1)
        comm0.collective_permute(b0, b1, source_target_pairs=[(0, 1), (1, 0)])
        assert b1.to_float_list() == [10.0, 20.0, 30.0, 40.0]
    comm0.close()
    default_comm = libtpu.Communicator()
    assert default_comm.device_ids() == (0, 1, 2, 3)
    default_comm.close()

    with libtpu.EmbeddingEngine() as emb:
        assert emb.write_parameters("table_0", [1.0, 2.0, 3.0, 4.0]) == 4
        assert emb.read_parameters("table_0") == [1.0, 2.0, 3.0, 4.0]
        with pytest.raises(libtpu.TpuError):
            emb.read_parameters("missing_table")
    emb.close()

    out_buf.close()
    b0.close()
    b1.close()
    executable.close()
    executable.close()
    client.close()
    client.close()

    with libtpu.TpuClient() as ctx_client:
        assert ctx_client.device_count() == 4

    with libtpu.TpuProfiler() as prof:
        assert prof.start() is True
        assert prof.stop() is True
        data = prof.collect_data()
        assert b"/device:TPU:0" in data
    prof.close()


def test_sdk_submodules(tmp_path: Path) -> None:
    """Verifies `tpumonitoring`, `slice`, `tpuz`, `debug`, and `diagnostics` submodules.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    metrics = tpumonitoring.list_supported_metrics()
    assert "tpu.runtime.hbm.usage_bytes" in metrics
    assert tpumonitoring.list_metric_names() == metrics
    assert tpumonitoring.Metric is tpumonitoring.LibtpuSdkMetric
    assert len(tpumonitoring.get_chip_info()) == 4

    metric = libtpu.sdk.get_metric("tpu.runtime.hbm.usage_bytes")
    assert "HBM" in metric.help()
    assert metric.description() == metric.help()
    assert len(metric.data()) == 4
    assert all(int(val) >= 0 for val in metric.data())

    with pytest.raises(libtpu.TpuError):
        tpumonitoring.get_metric("nonexistent.metric")

    coords = sdk_slice.get_chip_coordinates()
    assert len(coords) == 4
    assert coords[0].hostname == "tpu-worker-0"
    assert coords[0].chip_index == 0
    assert coords[0].coordinates == [0, 0, 0]
    assert sdk_slice.get_host_name(0) == "tpu-worker-0"
    assert sdk_slice.get_chip_index(0) == 0
    assert len(sdk_slice.get_slice_topology()) == 4

    summary = tpuz.get_core_state_summary(include_hlo_info=True)
    assert "READY" in summary
    assert tpuz.start_server(8466) == 8466
    with pytest.raises(ValueError):
        tpuz.start_server(0)
    with pytest.raises(ValueError):
        tpuz.start_server(70000)
    with pytest.raises(ValueError):
        tpuz.collect_xspace(duration_ms=0)
    assert b"/device:TPU:0" in tpuz.collect_xspace(duration_ms=50)

    with tpumonitoring.SdkClient() as sdk_client:
        assert "READY" in sdk_client.get_core_state_summary()
    sdk_client.close()

    triggered: list[int] = []
    cb_id1 = debug.register_debug_callback(lambda: triggered.append(1))
    cb_id2 = debug.register_callback(lambda: triggered.append(2))
    assert cb_id1 > 0 and cb_id2 > cb_id1
    debug.trigger_fault_injection()
    assert triggered == [1, 2]
    debug.unregister_debug_callback(cb_id1)
    debug.unregister_callback(cb_id2)
    with pytest.raises(libtpu.TpuError):
        debug.unregister_debug_callback(cb_id1)

    # Verify libtpu.sdk.diagnostics offline artifact parsers
    tile_schema = diagnostics.emit_proto_schema("xla.TileProto")
    assert "message TileProto" in tile_schema
    assert "repeated int64 dimensions = 1;" in tile_schema
    assert "message CoreDump" in diagnostics.emit_proto_schema("asic_sw.CoreDump")
    assert "message AllCoreStateSummaries" in diagnostics.emit_proto_schema(
        "platforms_deepsea.jellyfish.xdb.tpu_telemetry.AllCoreStateSummaries"
    )
    assert "message CompilerMetadata" in diagnostics.emit_proto_schema(
        "platforms_deepsea.jellyfish.xdb.CompilerMetadata"
    )
    assert "message TpuExecutableProto" in diagnostics.emit_proto_schema("xla.TpuExecutableProto")
    with pytest.raises(ValueError, match="must not be empty"):
        diagnostics.emit_proto_schema("")
    with pytest.raises(ValueError, match="Unknown protobuf message schema"):
        diagnostics.emit_proto_schema("nonexistent.MessageProto")

    def _varint(v: int) -> bytes:
        """Encodes `v` as an unsigned/two's-complement 64-bit Protobuf varint.

        Args:
            v: Integer value to encode.

        Returns:
            Varint-encoded byte string.
        """
        if v < 0:
            v += 1 << 64
        out = bytearray()
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                break
        return bytes(out)

    def _tag(fnum: int, wtype: int) -> bytes:
        """Encodes a Protobuf `(field_number, wire_type)` tag varint.

        Args:
            fnum: Field number (`>= 1`).
            wtype: Wire type (`0..5`).

        Returns:
            Encoded tag varint bytes.
        """
        return _varint((fnum << 3) | wtype)

    def _ld(fnum: int, payload: bytes) -> bytes:
        """Encodes a length-delimited Protobuf field (`wire_type = 2`).

        Args:
            fnum: Field number (`>= 1`).
            payload: Raw submessage or string byte payload.

        Returns:
            Encoded length-delimited field bytes.
        """
        return _tag(fnum, 2) + _varint(len(payload)) + payload

    meta_file = tmp_path / "tpu_compiler_metadata_0.pb"
    meta_bytes = (
        _tag(9, 0)
        + _varint(42)
        + _tag(13, 0)
        + _varint(4)
        + _tag(14, 0)
        + _varint(2)
        + _tag(17, 0)
        + _varint(1)
        + _tag(18, 0)
        + _varint(8192)
        + _tag(19, 0)
        + _varint(128)
        + _ld(20, b"resnet50_main")
        + _ld(26, b"fp_deadbeef")
        + _tag(29, 1)
        + (b"\x00" * 8)
        + _tag(30, 5)
        + (b"\x00" * 4)
    )
    meta_file.write_bytes(meta_bytes)
    parsed_meta = diagnostics.read_compiler_metadata(meta_file)
    assert parsed_meta == {
        "program_id": 42,
        "replica_count": 4,
        "num_cores_per_replica": 2,
        "is_haltless": True,
        "executable_size": 8192,
        "optimized_hlo_instruction_count": 128,
        "module_name": "resnet50_main",
        "executable_fingerprint": "fp_deadbeef",
    }
    riegeli_hdr = bytearray(64)
    riegeli_hdr[0:8] = b"\x83\xaf\x70\xd1\x0d\x88\x4a\x3f"
    riegeli_hdr[24:32] = len(meta_bytes).to_bytes(8, "little")
    riegeli_meta_file = tmp_path / "tpu_compiler_metadata_riegeli.pb"
    riegeli_meta_file.write_bytes(bytes(riegeli_hdr) + meta_bytes)
    assert diagnostics.read_compiler_metadata(riegeli_meta_file) == parsed_meta

    long_payload = meta_bytes + (b"\x00" * 40)
    riegeli_hashed = bytearray(64)
    riegeli_hashed[0:8] = b"\x83\xaf\x70\xd1\x0d\x88\x4a\x3f"
    riegeli_hashed[8:16] = b"riegeli_"
    riegeli_hashed[24:32] = len(meta_bytes).to_bytes(8, "little")
    hdr_digest = diagnostics.riegeli_highwayhash64(bytes(riegeli_hashed[:48]))
    pay_digest = diagnostics.riegeli_highwayhash64(meta_bytes)
    assert diagnostics.riegeli_highwayhash64(b"\x00" * 32) != 0
    assert diagnostics.riegeli_highwayhash64(long_payload) != 0
    riegeli_hashed[48:56] = hdr_digest.to_bytes(8, "little")
    riegeli_hashed[56:64] = pay_digest.to_bytes(8, "little")
    hashed_file = tmp_path / "tpu_compiler_metadata_hashed.pb"
    hashed_file.write_bytes(bytes(riegeli_hashed) + meta_bytes)
    assert diagnostics.read_compiler_metadata(hashed_file) == parsed_meta

    bad_hashed = bytearray(riegeli_hashed)
    bad_hashed[48] ^= 0xFF
    bad_hashed_file = tmp_path / "tpu_compiler_metadata_bad_hash.pb"
    bad_hashed_file.write_bytes(bytes(bad_hashed) + meta_bytes)
    with pytest.raises(ValueError, match="HighwayHash64"):
        diagnostics.read_compiler_metadata(bad_hashed_file)

    riegeli_zero_hdr = bytearray(64)
    riegeli_zero_hdr[0:7] = b"riegeli"
    riegeli_zero_file = tmp_path / "tpu_compiler_metadata_riegeli_zero.pb"
    riegeli_zero_file.write_bytes(bytes(riegeli_zero_hdr) + meta_bytes)
    assert diagnostics.read_compiler_metadata(riegeli_zero_file) == parsed_meta
    neg_meta_file = tmp_path / "neg_meta.pb"
    neg_meta_file.write_bytes(_tag(9, 0) + _varint(-5))
    assert diagnostics.read_compiler_metadata(neg_meta_file)["program_id"] == -5
    assert diagnostics.decode_linker_fixup_options(b"") == "NO_REWRITE"
    fixup_meta_file = tmp_path / "fixup_meta_0_0_55.pb"
    fixup_meta_file.write_bytes(
        _tag(9, 0)
        + _varint(7)
        + _ld(525_000_295, _tag(1, 0) + _varint(2) + _tag(9, 0) + _varint(0))
    )
    assert (
        diagnostics.read_compiler_metadata(fixup_meta_file).get("linker_fixup_kind")
        == "HLO_INSTRUCTION_PROTO"
    )

    with pytest.raises(FileNotFoundError):
        diagnostics.read_compiler_metadata(tmp_path / "missing_meta.pb")
    for bad_payload in (
        b"\x80",
        b"\x80" * 11,
        b"\x00",
        _tag(1, 1) + b"\x00",
        _tag(1, 2) + _varint(10) + b"abc",
        _tag(1, 5) + b"\x00",
        _tag(1, 3),
    ):
        bad_file = tmp_path / "bad_meta.pb"
        bad_file.write_bytes(bad_payload)
        with pytest.raises(ValueError):
            diagnostics.read_compiler_metadata(bad_file)

    core_on_chip = _tag(1, 0) + _varint(1) + _tag(2, 0) + _varint(0) + _tag(9, 0) + _varint(0)
    core_id_pb = (
        _tag(1, 0)
        + _varint(0)
        + _tag(2, 0)
        + _varint(0)
        + _ld(3, core_on_chip)
        + _tag(9, 0)
        + _varint(0)
    )
    seq_full_pb = (
        _tag(1, 0)
        + _varint(1)
        + _tag(2, 0)
        + _varint(0)
        + _tag(3, 0)
        + _varint(0x100)
        + _tag(4, 0)
        + _varint(7)
        + _tag(5, 0)
        + _varint(9)
        + _tag(6, 0)
        + _varint(11)
        + _tag(7, 0)
        + _varint(13)
        + _ld(8, b"loc_0")
        + _ld(9, b"detail_0")
        + _tag(10, 0)
        + _varint(0)
    )
    seq_min_pb = _tag(1, 0) + _varint(99) + _tag(2, 0) + _varint(1)
    queued_pb = (
        _tag(1, 0) + _varint(1) + _tag(2, 0) + _varint(2) + _ld(3, b"qfp") + _tag(9, 0) + _varint(0)
    )
    completed_pb = (
        _tag(1, 0)
        + _varint(3)
        + _tag(2, 0)
        + _varint(4)
        + _ld(3, b"comp_prog")
        + _ld(4, b"cfp")
        + _tag(9, 0)
        + _varint(0)
    )
    core_summary_full = (
        _ld(1, core_id_pb)
        + _ld(2, seq_full_pb)
        + _ld(2, seq_min_pb)
        + _tag(3, 0)
        + _varint(1)
        + _ld(4, b"pfp")
        + _tag(5, 0)
        + _varint(77)
        + _ld(6, queued_pb)
        + _ld(7, b"none")
        + _ld(8, completed_pb)
        + _tag(9, 0)
        + _varint(0)
    )
    core_summary_min = _ld(1, b"")
    entry_0 = _ld(1, b"core_0") + _ld(2, core_summary_full) + _tag(9, 0) + _varint(0)
    entry_1 = _tag(1, 0) + _varint(1) + _ld(2, core_summary_min)
    trigger_pb = (
        _ld(1, b"WATCHDOG")
        + _ld(2, b"stalled")
        + _tag(3, 0)
        + _varint(5000)
        + _tag(4, 0)
        + _varint(0)
        + _tag(5, 0)
        + _varint(123456)
        + _tag(9, 0)
        + _varint(0)
    )
    artifact_meta_pb = (
        _tag(1, 0)
        + _varint(100)
        + _tag(2, 0)
        + _varint(200)
        + _ld(3, trigger_pb)
        + _ld(4, b"tpu-host-0")
        + _tag(5, 0)
        + _varint(999)
        + _tag(6, 0)
        + _varint(0)
        + _tag(7, 0)
        + _varint(1)
        + _tag(8, 0)
        + _varint(4)
        + _tag(9, 0)
        + _varint(77)
        + _ld(10, b"0.0.53.1")
        + _tag(11, 0)
        + _varint(0)
    )
    stall_file = tmp_path / "tpu_stall_summary_0.pb"
    stall_file.write_bytes(
        _ld(1, entry_0) + _ld(1, entry_1) + _ld(2, artifact_meta_pb) + _tag(9, 0) + _varint(0)
    )
    stall_dict = diagnostics.read_stall_summaries(stall_file)
    assert "core_states" in stall_dict
    assert "artifact_metadata" in stall_dict

    stall_no_meta = tmp_path / "tpu_stall_summary_nometa.pb"
    artifact_meta_no_launch = _tag(1, 0) + _varint(100)
    stall_no_meta.write_bytes(_ld(2, artifact_meta_no_launch))
    no_launch_meta = diagnostics.read_stall_summaries(stall_no_meta)["artifact_metadata"]
    assert isinstance(no_launch_meta, dict)
    assert "launch_id" not in no_launch_meta
    stall_empty = tmp_path / "tpu_stall_summary_empty.pb"
    stall_empty.write_bytes(b"")
    assert diagnostics.read_stall_summaries(stall_empty) == {"core_states": {}}
    with pytest.raises(FileNotFoundError):
        diagnostics.read_stall_summaries(tmp_path / "missing_stall.pb")
    bad_stall = tmp_path / "bad_stall.pb"
    bad_stall.write_bytes(b"\x80")
    with pytest.raises(ValueError):
        diagnostics.read_stall_summaries(bad_stall)

    ts_pb = _tag(1, 0) + _varint(1700000000) + _tag(2, 0) + _varint(0)
    ts_empty_pb = _tag(2, 0) + _varint(0)
    gen_info_pb = (
        _ld(1, ts_pb)
        + _ld(2, b"tpu-node-1")
        + _ld(4, b"6.6.0")
        + _ld(5, ts_empty_pb)
        + _ld(8, b"hang")
        + _ld(9, ts_pb)
        + _ld(11, ts_pb)
        + _tag(12, 0)
        + _varint(0)
    )
    anom_valid_pb = (
        _tag(1, 0)
        + _varint(3)
        + _ld(2, b"printed_err")
        + _ld(4, b"tag_err")
        + _tag(5, 0)
        + _varint(1)
        + _tag(9, 0)
        + _varint(0)
    )
    anom_ignored_pb = _tag(1, 0) + _varint(0) + _ld(2, b"ignored")
    cpu_state_pb = _tag(1, 0) + _varint(2) + _tag(4, 0) + _varint(0x2000) + _tag(9, 0) + _varint(0)
    pc_info_pb = (
        _tag(1, 0)
        + _varint(8)
        + _ld(4, b" > TC0 :: Scalar PC location : tag:pc 0:0x1a2b, fusion.1")
    )
    rep_info_pb = _tag(1, 0) + _varint(5) + _ld(2, b"fallback_desc")
    unk_info_pb = _tag(1, 0) + _varint(0) + _ld(2, b"unk")
    analyzer_val_pb = (
        _ld(1, pc_info_pb) + _ld(1, rep_info_pb) + _ld(1, unk_info_pb) + _tag(9, 0) + _varint(0)
    )
    analyzer_entry_pb = _ld(1, b"CoreAnalyzer") + _ld(2, analyzer_val_pb) + _tag(9, 0) + _varint(0)
    pstate_pb = _tag(1, 0) + _varint(0) + _tag(2, 0) + _varint(3)
    power_pb = _ld(1, pstate_pb) + _tag(9, 0) + _varint(0)
    results_pb = (
        _ld(1, gen_info_pb)
        + _ld(2, anom_valid_pb)
        + _ld(2, anom_ignored_pb)
        + _ld(13, cpu_state_pb)
        + _ld(14, analyzer_entry_pb)
        + _ld(17, power_pb)
        + _tag(9, 0)
        + _varint(0)
    )
    cd_file = tmp_path / "tpu_core_dump_0.bin"
    cd_file.write_bytes(_ld(1, results_pb) + _tag(9, 0) + _varint(0))
    cd_dict = diagnostics.read_core_dump(cd_file)
    assert cd_dict["machine_info"] == {
        "machine_name": "tpu-node-1",
        "kernel_version": "6.6.0",
        "reason_for_collection": "hang",
    }
    assert cd_dict["hardware"] == {"pstate": [3]}
    assert cd_dict["core_states"] == [
        {"core_type": "TC", "core_id": 0, "pc": 0x1A2B, "hlo_name": "fusion.1"}
    ]

    cd_no_anom = tmp_path / "tpu_core_dump_no_anom.bin"
    cd_no_anom.write_bytes(_ld(1, b""))
    cd_no_anom_dict = diagnostics.read_core_dump(cd_no_anom)
    reports = cd_no_anom_dict["analyzer_reports"]
    assert isinstance(reports, list)
    assert any(
        isinstance(r, dict) and r.get("message") == "No anomalies recorded in core dump."
        for r in reports
    )

    with pytest.raises(FileNotFoundError):
        diagnostics.read_core_dump(tmp_path / "missing_cd.bin")
    empty_cd = tmp_path / "empty_cd.bin"
    empty_cd.write_bytes(b"")
    with pytest.raises(ValueError):
        diagnostics.read_core_dump(empty_cd)
    bad_cd = tmp_path / "bad_cd.bin"
    bad_cd.write_bytes(b"\x80")
    with pytest.raises(ValueError):
        diagnostics.read_core_dump(bad_cd)


def test_dlopen_abi_symbols_and_docstring_audit() -> None:
    """Verifies exported C ABI symbols via `dlopen` and 100% Python docstring coverage."""
    cdll = ctypes.CDLL(libtpu.get_library_path())
    exported_symbols = (
        "GetPjrtApi",
        "GetLibtpuSdkApi",
        "TfTpu_Initialize",
        "TF_InitKernel",
        "TFNPD_InitPlugin",
        "SetGlobalTPUArrayOp_DoWork",
        "TfTpu_GetTpuPartitionedCallParams",
        "TpuConfigurationApi_FreeCharArray",
        "TpuTransferManager_GetInfeedLayout",
        "SparseCore_GetMaxIdsAndUniques",
        "TpuStatus_New",
        "TpuStatus_Create",
        "TpuStatus_Set",
        "TpuStatus_Free",
        "TpuStatus_Message",
        "TpuStatus_Code",
        "TpuStatus_Ok",
        "TfTpuOrdinalSelector_Create",
        "TfTpuOrdinalSelector_Destroy",
        "TfTpuOrdinalSelector_GetOrdinal",
        "TfTpuOrdinalSelector_DequeueFromCoreSelector",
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
        "InitializeCreateMeshGlobalState",
        "ConfigureDistributedTpuOp_DoWork",
        "WaitForDistributedTpuOp_DoWork",
        "InitializeHostForDistributedTpuOp_DoWork",
        "SetGlobalTPUArrayOp",
        "DisconnectDistributedTpuChipsOp_DoWork",
        "ShutdownDistributedTpuOp_DoWork",
        "TpuNodeContext_Initialize",
        "TpuNodeContext_Create",
        "TpuNodeContext_CloseTpuHost",
        "TpuNodeContext_StopChipHeartbeats",
        "TpuNodeContext_CompilationsDisabled",
        "TpuCompile_CompileAndBuild",
        "TpuCompile_XrtCompileAndBuild",
        "TpuExecutable_LoadProgramAndEnqueueToStream",
        "TpuResourceMgr_Create",
        "TpuResourceMgr_Destroy",
        "TpuStatus_Destroy",
        "TpuDriver_FreeStatus",
        "TpuTopology_AnAvailableCore",
        "TpuTopology_AvailableCores",
        "TpuTopology_AvailableCoresCount",
        "TpuTopology_ChipCoordinates",
        "TpuTopology_ChipCount",
        "TpuTopology_CoreCount",
        "TpuTopology_CoreId",
        "TpuTopology_CoreIndexOnChip",
        "TpuTopology_CoreLocations",
        "TpuTopology_CurrentHost",
        "TpuTopology_HostBounds_X",
        "TpuTopology_HostBounds_Y",
        "TpuTopology_HostBounds_Z",
        "TpuTopology_HostLocations",
        "TpuDriver_Reset",
        "TpuDriver_QuerySystemInfo",
        "TpuDriver_FreeSystemInfo",
        "TpuDriver_Allocate",
        "TpuDriver_AllocateTuple",
        "TpuDriver_AllocateShape",
        "TpuDriver_Deallocate",
        "TpuDriver_TransferToDevice",
        "TpuDriver_TransferFromDevice",
        "TpuDriver_TransferFromDeviceToDevice",
        "TpuDriver_CompileProgram",
        "TpuDriver_CompileProgramFromText",
        "TpuDriver_LoadProgram",
        "TpuDriver_UnloadProgram",
        "TpuDriver_ExecuteProgram",
        "TpuDriver_CreateEvent",
        "TpuDriver_FreeEvent",
        "TpuDriver_AddCallback",
        "TpuDriver_WaitForEvent",
        "TpuDriver_ComputeLinearizedBytesFromShape",
        "TpuDriver_LinearizeShape",
        "TpuDriver_DelinearizeShape",
        "TpuDriver_GetCompiledProgramShape",
        "TpuDriver_FreeCompiledProgramShape",
        "TpuDriver_Version",
    )
    for sym in exported_symbols:
        assert hasattr(cdll, sym), f"Missing exported C ABI symbol: {sym}"

    manifest_path = (
        Path(libtpu.__file__).resolve().parent.parent.parent
        / "docs"
        / "reverse_engineering"
        / "golden_binary_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["libtpu_so"]["sha256"]) == 64
    assert len(manifest["sdk_so"]["sha256"]) == 64
    assert manifest["libtpu_so"]["exported_functions_count"] == 75
    assert len(manifest["libtpu_so"]["exported_functions"]) == 75
    for fn_meta in manifest["libtpu_so"]["exported_functions"]:
        assert hasattr(cdll, fn_meta["name"])

    cdll.GetPjrtApi.argtypes = []
    cdll.GetPjrtApi.restype = ctypes.c_void_p
    pjrt_ptr = cdll.GetPjrtApi()
    assert pjrt_ptr is not None and pjrt_ptr != 0
    pjrt_words = (ctypes.c_uint64 * 143).from_address(pjrt_ptr)
    assert pjrt_words[0] == 1144
    slot_addrs = [int(pjrt_words[slot_idx]) for slot_idx in range(5, 143)]
    for addr in slot_addrs:
        assert addr != 0
    assert len(set(slot_addrs)) == 138

    ext_ptr = int(pjrt_words[1])
    ext_types: list[int] = []
    ext_fn_addrs: list[int] = []
    while ext_ptr != 0:
        ext_hdr = (ctypes.c_uint64 * 3).from_address(ext_ptr)
        struct_sz = int(ext_hdr[0])
        ext_type = int(ext_hdr[1] & 0xFFFFFFFF)
        ext_types.append(ext_type)
        if ext_type != 1:
            num_fns = (struct_sz - 24) // 8
            fn_words = (ctypes.c_uint64 * (3 + num_fns)).from_address(ext_ptr)
            for i in range(3, 3 + num_fns):
                ext_fn_addrs.append(int(fn_words[i]))
        ext_ptr = int(ext_hdr[2])
    layouts_path = (
        Path(libtpu.__file__).resolve().parent.parent.parent
        / "docs"
        / "reverse_engineering"
        / "golden_struct_layouts.json"
    )
    golden_layouts = json.loads(layouts_path.read_text(encoding="utf-8"))
    expected_ext_types = [int(e["ext_type"]) for e in golden_layouts["extensions"]]
    expected_non_prof_fns = sum(
        int(e["num_functions"]) for e in golden_layouts["extensions"] if int(e["ext_type"]) != 1
    )
    assert ext_types == expected_ext_types
    assert len(ext_fn_addrs) == expected_non_prof_fns
    assert len(set(ext_fn_addrs)) == expected_non_prof_fns

    # Verify direct PJRT_Api C vtable execution
    pjrt_fn_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
    fn_client_create = pjrt_fn_type(int(pjrt_words[15]))
    fn_client_destroy = pjrt_fn_type(int(pjrt_words[16]))
    fn_client_compile = pjrt_fn_type(int(pjrt_words[25]))
    fn_buf_from_host = pjrt_fn_type(int(pjrt_words[27]))
    fn_exec_destroy = pjrt_fn_type(int(pjrt_words[55]))
    fn_exec_execute = pjrt_fn_type(int(pjrt_words[60]))
    fn_buf_destroy = pjrt_fn_type(int(pjrt_words[63]))
    fn_buf_to_host = pjrt_fn_type(int(pjrt_words[75]))

    create_words = (ctypes.c_uint64 * 11)(88, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    assert fn_client_create(ctypes.byref(create_words)) is None
    raw_pjrt_client = int(create_words[8])
    assert raw_pjrt_client != 0

    in_floats = (ctypes.c_float * 4)(2.0, 4.0, 6.0, 8.0)
    dims_arr = (ctypes.c_int64 * 1)(4)
    h2d_words = (ctypes.c_uint64 * 15)(
        120,
        0,
        raw_pjrt_client,
        ctypes.addressof(in_floats),
        11,
        ctypes.addressof(dims_arr),
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert fn_buf_from_host(ctypes.byref(h2d_words)) is None
    raw_buf = int(h2d_words[14])
    assert raw_buf != 0

    mlir_src = b"module @vtable_add { stablehlo.add }"
    mlir_fmt = b"mlir"
    prog_words = (ctypes.c_uint64 * 6)(
        48,
        0,
        ctypes.cast(ctypes.c_char_p(mlir_src), ctypes.c_void_p).value or 0,
        len(mlir_src),
        ctypes.cast(ctypes.c_char_p(mlir_fmt), ctypes.c_void_p).value or 0,
        len(mlir_fmt),
    )
    comp_words = (ctypes.c_uint64 * 7)(
        56,
        0,
        raw_pjrt_client,
        ctypes.addressof(prog_words),
        0,
        0,
        0,
    )
    assert fn_client_compile(ctypes.byref(comp_words)) is None
    raw_exec = int(comp_words[6])
    assert raw_exec != 0

    in_list = (ctypes.c_uint64 * 2)(raw_buf, raw_buf)
    in_lists = (ctypes.c_uint64 * 1)(ctypes.addressof(in_list))
    out_list = (ctypes.c_uint64 * 1)(0)
    out_lists = (ctypes.c_uint64 * 1)(ctypes.addressof(out_list))
    exec_words = (ctypes.c_uint64 * 10)(
        80,
        0,
        raw_exec,
        0,
        ctypes.addressof(in_lists),
        1,
        2,
        ctypes.addressof(out_lists),
        0,
        0,
    )
    assert fn_exec_execute(ctypes.byref(exec_words)) is None
    raw_out_buf = int(out_list[0])
    assert raw_out_buf != 0

    out_floats = (ctypes.c_float * 4)(0.0, 0.0, 0.0, 0.0)
    d2h_words = (ctypes.c_uint64 * 7)(
        56,
        0,
        raw_out_buf,
        0,
        ctypes.addressof(out_floats),
        16,
        0,
    )
    assert fn_buf_to_host(ctypes.byref(d2h_words)) is None
    assert list(out_floats) == [4.0, 8.0, 12.0, 16.0]

    for b_handle in (raw_buf, raw_out_buf):
        b_del = (ctypes.c_uint64 * 3)(24, 0, b_handle)
        assert fn_buf_destroy(ctypes.byref(b_del)) is None
    e_del = (ctypes.c_uint64 * 3)(24, 0, raw_exec)
    assert fn_exec_destroy(ctypes.byref(e_del)) is None
    c_del = (ctypes.c_uint64 * 3)(24, 0, raw_pjrt_client)
    assert fn_client_destroy(ctypes.byref(c_del)) is None

    # Verify exact 64-bit integer precision (> 2^53) via libtpu.Client
    client_s64 = libtpu.Client()
    s64_a = struct.pack("<2q", 0x7FFFFFFFFFFFFFFE, 42)
    s64_b = struct.pack("<2q", 1, 58)
    buf_s64_a = client_s64.buffer_from_bytes(0, libtpu.DataType.S64, s64_a, [2])
    buf_s64_b = client_s64.buffer_from_bytes(0, libtpu.DataType.S64, s64_b, [2])
    exec_s64 = client_s64.compile(
        "module @s64_add {\n"
        "  func.func @main(%x: tensor<2xi64>, %y: tensor<2xi64>) -> tensor<2xi64> {\n"
        "    %0 = stablehlo.add %x, %y : tensor<2xi64>\n"
        "    func.return %0 : tensor<2xi64>\n"
        "  }\n"
        "}",
        fmt="mlir",
    )
    out_s64_buf = exec_s64.execute(0, [buf_s64_a, buf_s64_b])
    assert struct.unpack("<2q", out_s64_buf.to_bytes()) == (0x7FFFFFFFFFFFFFFF, 100)
    assert "pc=" in exec_s64.disassemble_vliw()
    assert "num_vregs=" in exec_s64.inspect_register_allocation()
    out_s64_buf.close()
    exec_s64.close()
    buf_s64_b.close()
    buf_s64_a.close()
    client_s64.close()

    pjrt_capsule = libtpu.get_pjrt_c_api_capsule()
    sdk_capsule = libtpu.sdk.get_sdk_c_api_capsule()
    assert pjrt_capsule is not None
    assert sdk_capsule is not None
    assert "pjrt_c_api" in repr(pjrt_capsule)
    assert "libtpu.sdk._C_API" in repr(sdk_capsule)
    assert "hbm_bytes=" in libtpu.query_chip_config_summary()
    assert libtpu.compute_ici_route(0, 0, 0, 3, 0, 0, True) == 1
    assert libtpu.compute_ici_route(0, 0, 0, 3, 0, 0, False) == 3
    with pytest.raises(libtpu.TpuError):
        libtpu.register_custom_call_target("", 0)
    libtpu.register_custom_call_target("py_custom_op", int(pjrt_words[5]))
    ba_src = (
        "module @ba { func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {"
        " %0 = stablehlo.add %a, %b : tensor<4xf32> func.return %0 : tensor<4xf32> } }"
    )
    with libtpu.TpuClient() as ba_client, ba_client.compile(ba_src) as ba_exec:
        ba_pb = tpuz.inspect_executable_buffer_assignment(ba_exec)
        assert len(ba_pb) > 0
    csr_off = libtpu.lookup_csr_by_path("tc_0.tcs_core_state.RUN_STATUS")
    assert csr_off is not None
    assert libtpu.lookup_csr_by_offset(csr_off) is not None
    assert libtpu.lookup_csr_by_path("nonexistent.csr.reg") is None
    assert libtpu.lookup_csr_by_offset(0xDEAD_BEEF_FFFF) is None
    assert b"traceEvents" in tpuz.collect_profiler_tool_data("trace_viewer.json")
    assert len(libtpu.collect_profiler_tool_data("input_pipeline.pb")) > 0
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
    assert libtpu.verify_protodesc_293_catalog() == golden_proto_cnt
    assert debug.verify_protodesc_cold_293() == golden_proto_cnt
    assert diagnostics.protodesc_cold_file_count() == golden_proto_cnt
    assert diagnostics.compute_torus_route_hops(0, 0, 0, 3, 0, 0, True) == 1
    assert diagnostics.compute_torus_route_hops(0, 0, 0, 3, 0, 0, False) == 3
    grpc_res = diagnostics.invoke_coordination_grpc(
        "/tensorflow.CoordinationService/RegisterTask",
        b"",
        False,
    )
    assert len(grpc_res) >= 5
    with pytest.raises(ValueError, match="method_path must not be empty"):
        diagnostics.invoke_coordination_grpc("", b"")
    with pytest.raises(ValueError, match="CoordinationService gRPC call failed"):
        diagnostics.invoke_coordination_grpc("UnknownMethod", b"")
    llo_sample = (
        "[pc=0000 gen=v5 stall=0] { S0(op=1, $s0 <- $s0, $s0, imm=0)"
        " | V0(AddF32, $v0 <- $v0, $v1, $v0) }"
    )
    imem_bin = debug.assemble_llo_vliw(llo_sample)
    assert len(imem_bin) == 64
    assert "pc=0000" in debug.disassemble_llo_vliw(imem_bin)
    assert debug.disassemble_llo_vliw(b"short") == ""
    with pytest.raises(libtpu.TpuError):
        debug.assemble_llo_vliw("invalid_llo_line")
    assert libtpu.service_host_command(b"\x08\x01\x10\x05") == 7
    with pytest.raises(libtpu.TpuError):
        libtpu.service_host_command(b"\xff\xff\xff")
    with libtpu.TpuClient() as rem_cl:
        with rem_cl.compile("module @rem { stablehlo.add }") as rem_ex:
            assert "computation=" in libtpu.query_rematerialization_report(rem_ex, 256)
            assert libtpu.execute_barnacore_program(rem_ex, 1) >= 1
        assert libtpu.query_rematerialization_report(rem_ex, 256) == ""
        with pytest.raises(libtpu.TpuError):
            libtpu.execute_barnacore_program(rem_ex, 1)

    # Verify all 138 PJRT_Api slots against golden_struct_layouts.json min_struct_size
    golden_path = (
        Path(libtpu.__file__).resolve().parent.parent.parent
        / "docs"
        / "reverse_engineering"
        / "golden_struct_layouts.json"
    )
    golden_layouts = json.loads(golden_path.read_text(encoding="utf-8"))
    pjrt_u64_fn_type = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)
    pjrt_void_fn_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    fn_err_destroy = pjrt_void_fn_type(int(pjrt_words[5]))
    fn_err_message = pjrt_void_fn_type(int(pjrt_words[6]))
    fn_ev_destroy = pjrt_u64_fn_type(int(pjrt_words[10]))

    # Default zero-config mode accepts legacy OpenXLA 24B PJRT_Plugin_Attributes_Args
    legacy_attr_buf = (ctypes.c_uint64 * 4)(24, 0, 0, 0)
    assert int(pjrt_u64_fn_type(int(pjrt_words[9]))(ctypes.byref(legacy_attr_buf))) == 0
    assert int(legacy_attr_buf[3]) == 3

    prev_minor = os.environ.get("LIBTPU_PJRT_API_MINOR_VERSION")
    os.environ["LIBTPU_PJRT_API_MINOR_VERSION"] = "120"
    try:
        for slot_entry in golden_layouts["pjrt_slots"]:
            word_idx = int(slot_entry["word_index"])
            min_sz = slot_entry["min_struct_size"]
            if word_idx >= 7 and min_sz is not None:
                slot_fn = pjrt_u64_fn_type(int(pjrt_words[word_idx]))
                small_buf = (ctypes.c_uint64 * 32)()
                small_buf[0] = int(min_sz) - 1
                err_ptr = int(slot_fn(ctypes.byref(small_buf)))
                assert err_ptr != 0, (
                    f"Slot word {word_idx} accepted struct_size={int(min_sz) - 1} < {min_sz}"
                )
                msg_buf = (ctypes.c_uint64 * 5)(40, 0, err_ptr, 0, 0)
                fn_err_message(ctypes.byref(msg_buf))
                err_text = ctypes.string_at(int(msg_buf[3]), int(msg_buf[4])).decode("utf-8")
                assert "struct_size" in err_text
                err_del = (ctypes.c_uint64 * 3)(24, 0, err_ptr)
                fn_err_destroy(ctypes.byref(err_del))

                valid_buf = (ctypes.c_uint64 * 32)()
                valid_buf[0] = int(min_sz)
                ok_err = int(slot_fn(ctypes.byref(valid_buf)))
                if ok_err != 0:
                    msg_buf2 = (ctypes.c_uint64 * 5)(40, 0, ok_err, 0, 0)
                    fn_err_message(ctypes.byref(msg_buf2))
                    err_text2 = ctypes.string_at(int(msg_buf2[3]), int(msg_buf2[4])).decode("utf-8")
                    assert "struct_size" not in err_text2, (
                        f"Slot word {word_idx} rejected valid struct_size={min_sz}: {err_text2}"
                    )
                    err_del2 = (ctypes.c_uint64 * 3)(24, 0, ok_err)
                    fn_err_destroy(ctypes.byref(err_del2))
                if word_idx == 15 and int(valid_buf[10]) != 0:
                    cl_del = (ctypes.c_uint64 * 3)(24, 0, int(valid_buf[10]))
                    assert fn_client_destroy(ctypes.byref(cl_del)) is None
                if word_idx == 131 and int(valid_buf[2]) != 0:
                    ev_del = (ctypes.c_uint64 * 3)(24, 0, int(valid_buf[2]))
                    assert int(fn_ev_destroy(ctypes.byref(ev_del))) == 0
    finally:
        if prev_minor is None:
            os.environ.pop("LIBTPU_PJRT_API_MINOR_VERSION", None)
        else:
            os.environ["LIBTPU_PJRT_API_MINOR_VERSION"] = prev_minor

    for mod_path in (
        Path(libtpu.__file__),
        Path(libtpu.sdk.__file__),
        Path(tpumonitoring.__file__),
        Path(sdk_slice.__file__),
        Path(tpuz.__file__),
        Path(debug.__file__),
        Path(diagnostics.__file__),
    ):
        source = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        assert ast.get_docstring(tree) is not None, f"Missing module docstring in {mod_path}"
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node)
                assert doc is not None, f"Missing docstring on {node.name} in {mod_path}"
                if isinstance(node, ast.FunctionDef):
                    params = [a.arg for a in node.args.args if a.arg not in ("self", "cls")]
                    for param in params:
                        assert f"{param}:" in doc, (
                            f"Missing arg doc for {param} in {node.name} ({mod_path})"
                        )


def test_usage_md_python_snippets_execute_end_to_end() -> None:
    """Parses fenced `python` blocks in `USAGE.md` Section 4 and executes them end-to-end."""
    usage_md = Path(__file__).resolve().parents[2] / "USAGE.md"
    sec4 = usage_md.read_text(encoding="utf-8").split("## 4. Python SDK", 1)[1]
    sec4 = sec4.split("## 5. Rust Core API", 1)[0]
    blocks = [part.split("```", 1)[0] for part in sec4.split("```python\n")[1:]]
    assert len(blocks) == 2
    for block in blocks:
        ns: dict[str, object] = {"__name__": "__usage_test__"}
        exec(compile(block, str(usage_md), "exec"), ns)


def test_phase5_telemetry_and_autotune_controls() -> None:
    """Verifies Phase 5 `tpumonitoring` metrics, `Phase5Telemetry`, and autotune controls."""
    metrics = tpumonitoring.list_supported_metrics()
    for expected in (
        "tpu.runtime.sequencer.ready_mask",
        "tpu.runtime.ici.link_health_flags",
        "tpu.runtime.ici.fec_symbol_errors",
        "tpu.runtime.ici.credit_stalls",
        "tpu.runtime.ici.reroutes",
        "tpu.runtime.sparsecore.subcore_utilization",
        "tpu.runtime.sparsecore.dispatches",
        "tpu.runtime.autotuner.cache_hits",
        "tpu.runtime.autotuner.cache_misses",
    ):
        assert expected in metrics
        m = tpumonitoring.get_metric(expected)
        assert len(m.help()) > 0
        assert len(m.data()) >= 1

    p5 = libtpu.sdk.get_phase5_telemetry()
    assert isinstance(p5, libtpu.sdk.Phase5Telemetry)
    assert 0.0 <= p5.sparsecore_utilization_pct() <= 100.0
    synthetic = tpumonitoring.Phase5Telemetry(1, 7, 2, 3, 1, 0x03, 4, 128, 5, 1, 6)
    assert synthetic.sparsecore_utilization_pct() == 50.0

    assert libtpu.format_autotune_init_flag(0) == "--xla_tpu_autotune_level=0"
    assert libtpu.format_autotune_init_flag(1) == "--xla_tpu_autotune_level=1"
    assert libtpu.format_autotune_init_flag(2) == "--xla_tpu_autotune_level=2"
    with pytest.raises(libtpu.TpuError):
        libtpu.format_autotune_init_flag(-1)
    with pytest.raises(libtpu.TpuError):
        libtpu.format_autotune_init_flag(99)

    libtpu.set_autotune_level(2)
    assert libtpu.get_autotune_level() == 2
    with pytest.raises(libtpu.TpuError):
        libtpu.set_autotune_level(-1)
    with pytest.raises(libtpu.TpuError):
        libtpu.set_autotune_level(99)
    libtpu.set_autotune_level(0)
    assert libtpu.get_autotune_level() == 0


def test_graduation_telemetry_and_buffer_donation_options() -> None:
    """Verifies `GraduationTelemetry`, zero-copy donation, and `non_donatable_indices`."""
    donating_mlir = (
        "module @donate_add {\n"
        "  func.func public @main("
        "%arg0: tensor<4xf32> {tf.aliasing_output = 0 : i32}, "
        "%arg1: tensor<4xf32>) -> tensor<4xf32> {\n"
        "    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>\n"
        "    return %0 : tensor<4xf32>\n"
        "  }\n"
        "}\n"
    )
    with libtpu.TpuClient() as client, client.compile(donating_mlir, fmt="mlir") as exe:
        b0 = client.buffer_from_floats(0, [1.0, 2.0, 3.0, 4.0])
        b1 = client.buffer_from_floats(0, [10.0, 20.0, 30.0, 40.0])
        assert not b0.is_deleted()
        kept_outs = exe.execute_with_options(0, [b0, b1], non_donatable_indices=[0])
        assert kept_outs[0].to_float_list() == [11.0, 22.0, 33.0, 44.0]
        assert not b0.is_deleted()
        kept_outs[0].close()

        donated_outs = exe.execute_with_options(0, [b0, b1])
        assert donated_outs[0].to_float_list() == [11.0, 22.0, 33.0, 44.0]
        assert b0.is_deleted()
        donated_outs[0].close()

        with pytest.raises(libtpu.TpuError):
            exe.execute_with_options(0, [b0, b1])

        b0.close()
        b1.close()
        assert b1.is_deleted()

    grad = libtpu.sdk.get_graduation_telemetry()
    assert isinstance(grad, libtpu.sdk.GraduationTelemetry)
    assert grad.numa_gemm_workers >= 1
    assert grad.buffer_donation_hits >= 1
    assert grad.buffer_donation_conflicts >= 1
    assert 0.0 <= grad.cache_hit_rate_pct() <= 100.0
    synth_grad = tpumonitoring.GraduationTelemetry(1, 0, 0, 1, 8, 4, 3, 1, 2, 1, 5, 1, 9)
    assert synth_grad.cache_hit_rate_pct() == 75.0
    frontier = libtpu.sdk.get_silicon_frontier_telemetry()
    assert isinstance(frontier, libtpu.sdk.SiliconFrontierTelemetry)
    assert frontier.unelided_execution_mode in (0, 1)
    assert 0.0 <= frontier.unelided_flops_share_pct() <= 100.0
    synth_frontier = tpumonitoring.SiliconFrontierTelemetry(
        2, 1, 1, 0x0F, 4, 4, 3, 1024, 2, 5, 1, 300, 100
    )
    assert synth_frontier.unelided_flops_share_pct() == 75.0


def test_buffer_from_file_p2p_ingest_and_error_branches(tmp_path: Path) -> None:
    """Verifies `TpuClient.buffer_from_file_p2p` slice loading and strict P2P error branches.

    Args:
        tmp_path: Temporary pytest directory for checkpoint fixture files.
    """
    ckpt = tmp_path / "weights.safetensors"
    header_pad = b"HEADER16________"
    tensor_bytes = struct.pack("<4f", 3.5, -1.25, 7.0, 9.5)
    ckpt.write_bytes(header_pad + tensor_bytes)
    with libtpu.TpuClient() as client:
        with pytest.raises(libtpu.TpuError):
            client.buffer_from_file_p2p(0, libtpu.DataType.F32, [4], ckpt, -1)
        with pytest.raises(libtpu.TpuError):
            client.buffer_from_file_p2p(
                0, libtpu.DataType.F32, [4], ckpt, len(header_pad), strict_p2p=True
            )
        with client.buffer_from_file_p2p(
            0, libtpu.DataType.F32, [4], ckpt, len(header_pad), strict_p2p=False
        ) as loaded:
            assert loaded.to_float_list() == [3.5, -1.25, 7.0, 9.5]


def test_load_safetensors_p2p_sharded_and_corrupt_branches(tmp_path: Path) -> None:
    """Verifies `TpuClient.load_safetensors_p2p` across sharding policies and error branches.

    Args:
        tmp_path: Temporary pytest directory for `.safetensors` fixture files.
    """
    header_json = (
        b'{"__metadata__":{"format":"pt"},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}'
    )
    payload = struct.pack("<4f", 1.5, 2.5, 3.5, 4.5)
    st_file = tmp_path / "model.safetensors"
    st_file.write_bytes(struct.pack("<Q", len(header_json)) + header_json + payload)

    corrupt_file = tmp_path / "corrupt.safetensors"
    corrupt_file.write_bytes(struct.pack("<Q", 0))

    with libtpu.TpuClient() as client:
        with pytest.raises(libtpu.TpuError):
            client.load_safetensors_p2p(st_file, "w", device_ids=())
        with pytest.raises(libtpu.TpuError):
            client.load_safetensors_p2p(corrupt_file, "w", device_ids=(0,))
        with pytest.raises(libtpu.TpuError):
            client.load_safetensors_p2p(st_file, "w", device_ids=(0,), strict_p2p=True)

        rep_bufs = client.load_safetensors_p2p(
            st_file,
            "w",
            device_ids=(0,),
            placement=libtpu.CheckpointShardPlacement.REPLICATED_ALL_CHIPS,
        )
        assert len(rep_bufs) == 1
        with rep_bufs[0] as b0:
            assert b0.shape() == (2, 2)
            assert b0.to_float_list() == [1.5, 2.5, 3.5, 4.5]


def test_load_orbax_p2p_and_merge_multihost_xspaces_all_branches(tmp_path: Path) -> None:
    """Verifies `TpuClient.load_orbax_p2p` and `tpuz.merge_multihost_xspaces` across all branches.

    Args:
        tmp_path: Temporary pytest directory for `Orbax` OCDBT fixture files.
    """
    from libtpu.sdk import tpuz

    orb_magic = b"OCDBT\x00\x01\x00"
    orb_json = (
        b'{"format":"orbax_ocdbt_zarr_v3","arrays":{'
        b'"w":{"data_type":"float32","shape":[2,2],"chunk_grid":[2,2],'
        b'"chunks":[{"offset":0,"length":16}]}}}'
    )
    orb_payload = struct.pack("<4f", 2.0, 4.0, 6.0, 8.0)
    orb_file = tmp_path / "manifest.ocdbt"
    orb_file.write_bytes(orb_magic + struct.pack("<Q", len(orb_json)) + orb_json + orb_payload)

    bad_orb = tmp_path / "corrupt.ocdbt"
    bad_orb.write_bytes(b"BADMAGIC" + struct.pack("<Q", 0))

    with libtpu.TpuClient() as client:
        with pytest.raises(libtpu.TpuError):
            client.load_orbax_p2p(orb_file, "w", device_ids=())
        with pytest.raises(libtpu.TpuError):
            client.load_orbax_p2p(bad_orb, "w", device_ids=(0,))
        with pytest.raises(libtpu.TpuError):
            client.load_orbax_p2p(orb_file, "w", device_ids=(0,), strict_p2p=True)

        orb_bufs = client.load_orbax_p2p(
            orb_file,
            "w",
            device_ids=(0,),
            placement=libtpu.CheckpointShardPlacement.REPLICATED_ALL_CHIPS,
        )
        assert len(orb_bufs) == 1
        with orb_bufs[0] as ob0:
            assert ob0.shape() == (2, 2)
            assert ob0.to_float_list() == [2.0, 4.0, 6.0, 8.0]

    with pytest.raises(libtpu.TpuError):
        tpuz.merge_multihost_xspaces(1, (), (), ())
    with pytest.raises(libtpu.TpuError):
        tpuz.merge_multihost_xspaces(1, (0, 1), (0,), (b"", b""))
    with pytest.raises(libtpu.TpuError):
        tpuz.merge_multihost_xspaces(1, (0, 1), (0, 500), (b"", b""), skew_budget_ns=50)

    x0 = tpuz.collect_xspace(duration_ms=10)
    x1 = tpuz.collect_xspace(duration_ms=10)
    merged_pb = tpuz.merge_multihost_xspaces(3, (0, 1), (12, -15), (x0, x1), skew_budget_ns=50)
    assert len(merged_pb) > len(x0)
    assert b"/host:0/" in merged_pb
    assert b"/host:1/" in merged_pb

    with pytest.raises(libtpu.TpuError):
        tpuz.merge_multihost_xspace(1, (), (), ())
    with pytest.raises(libtpu.TpuError):
        tpuz.merge_multihost_xspace(1, (0, 1), (0,), (b"", b""))
    with pytest.raises(libtpu.TpuError):
        tpuz.merge_multihost_xspace(1, (0, 1), (0, 200), (b"", b""), skew_budget_ns=50)
    mr_64_pb = tpuz.merge_multihost_xspace(
        4,
        tuple(range(16)),
        tuple((i % 9) - 4 for i in range(16)),
        tuple(x0 if i == 0 else b"" for i in range(16)),
        skew_budget_ns=50,
    )
    assert b"/ocs:CircuitSwitch" in mr_64_pb
    assert b"/host:15/" in mr_64_pb


def test_tpu_error_silicon_variant_tag_bijection() -> None:
    """Verifies `TpuError.silicon_variant_tag` maps all 8 real-silicon `LibTpuError` variants."""
    cases = [
        (14, "VFIO container/group attach failed on device 0", "VfioContainerAttachError"),
        (14, "VFIO region map error on device 0", "VfioRegionMapError"),
        (14, "Physical HIB/PLL/GCSR bring-up error on device 0", "PhysicalHibBringUpError"),
        (14, "Physical HBM DMA engine error on device 0", "PhysicalHbmDmaEngineError"),
        (3, "DeepSea hardware ISA encode error for 'glc'", "DeepseaHardwareIsaEncodeError"),
        (3, "Executable relocation segment error in 'CODE'", "ExecutableRelocationSegmentError"),
        (13, "Hardware ASIC trap on device 0", "HardwareAsicTrapError"),
        (14, "Physical ICI optical fabric error on chip 0", "PhysicalIciFabricError"),
        (3, "Null pointer passed for parameter 'args'", None),
    ]
    for code, msg, expected_tag in cases:
        err = libtpu.TpuError(code, msg)
        assert err.silicon_variant_tag() == expected_tag
        assert err.error_code() == libtpu.ErrorCode(code)
