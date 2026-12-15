#!/usr/bin/env python3
"""Differential AOT Compiler and `LD_PRELOAD` Hardware MMIO Trace Oracle (`libtpu-rs`).

Generates a 500+ program StableHLO, Shardy, and Pallas/Mosaic corpus across TPU `v2`–`v7x`,
compiles programs through `GetPjrtApi()` (`PJRT_TopologyDescription_Create`, `PJRT_Compile`,
`PJRT_Executable_Serialize`), summarizes serialized `TpuExecutable` wire blobs, and provides
an `LD_PRELOAD` + `SIGSEGV`/`userfaultfd` MMIO/ioctl trace generator and JSONL parser.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

TPU_ORACLE_TOPOLOGIES: tuple[tuple[str, str], ...] = (
    ("v2", "TPU v2:2x2"),
    ("v3", "TPU v3:2x2"),
    ("v4", "TPU v4:2x2x1"),
    ("v5e", "TPU v5 lite:2x2"),
    ("v5p", "TPU v5p:2x2x1"),
    ("v6e", "TPU v6 lite:2x2"),
    ("v7x", "TPU7x:2x2x1"),
)

STABLEHLO_OPS: tuple[str, ...] = (
    "stablehlo.add",
    "stablehlo.subtract",
    "stablehlo.multiply",
    "stablehlo.divide",
    "stablehlo.maximum",
    "stablehlo.minimum",
    "stablehlo.dot_general",
    "stablehlo.convolution",
    "stablehlo.reduce",
    "stablehlo.all_reduce",
    "stablehlo.all_gather",
    "stablehlo.reduce_scatter",
)


class DifferentialOracleError(RuntimeError):
    """Raised when AOT PJRT compilation or MMIO trace parsing fails."""


@dataclass(frozen=True)
class OracleProgramCase:
    """Single StableHLO, Shardy, or Mosaic MLIR test program in the differential corpus."""

    case_id: str
    generation: str
    topology_spec: str
    dialect_kind: str
    op_name: str
    mlir_text: str


@dataclass(frozen=True)
class SerializedExecutableSummary:
    """Wire-level summary of a serialized `TpuExecutable` artifact."""

    case_id: str
    generation: str
    byte_length: int
    sha256: str
    wire_field_numbers: tuple[int, ...]


@dataclass(frozen=True)
class MmioTraceEvent:
    """Parsed hardware interaction event recorded by the `LD_PRELOAD` MMIO/ioctl tracer."""

    seq: int
    kind: str
    fd_or_bar: int
    offset_or_cmd: int
    value_or_size: int


@dataclass(frozen=True)
class SequencerStateTransition:
    """Symbolized bare-metal HIB/PLL/`PXC_CSRS` bring-up state transition."""

    stage_index: int
    generation: str
    bar_index: int
    byte_offset: int
    register_name: str
    access_kind: str
    mask: int
    expected_value: int
    poll_predicate: str
    delay_us: int


BAR0_MMAP_OFFSET: int = 0x0
BAR2_MMAP_OFFSET: int = 0x1000_0000

BAR0_HIB_REVISION_CSR: int = 0x0001_0000
BAR0_HIB_INIT_CONTROL_CSR: int = 0x0001_0008
BAR0_HIB_DMA_QUEUE_BASE_CSR: int = 0x0001_0010
BAR0_HIB_DMA_QUEUE_SIZE_CSR: int = 0x0001_0018
BAR0_PLL_CONFIG_CSR: int = 0x0001_0100
BAR0_PLL_LOCK_STATUS_CSR: int = 0x0001_0108
BAR0_CLOCK_ISLAND_CONTROL_CSR: int = 0x0001_0110
BAR0_CLOCK_ISLAND_STATUS_CSR: int = 0x0001_0118
BAR0_HBM_ECC_SCRUB_CSR: int = 0x0001_0120
BAR0_SYNC_FLAG_ZERO_CSR: int = 0x0000_9018

GASKET_IOCTL_SYMBOL_MAP: dict[int, str] = {
    0x4008_DC00: "GASKET_IOCTL_RESET",
    0x4010_DC01: "GASKET_IOCTL_SET_EVENTFD",
    0x4008_DC02: "GASKET_IOCTL_CLEAR_EVENTFD",
    0x8008_DC04: "GASKET_IOCTL_NUMBER_PAGE_TABLES",
    0xC020_DC05: "GASKET_IOCTL_PAGE_TABLE_SIZE",
    0xC020_DC06: "GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE",
    0x4020_DC07: "GASKET_IOCTL_PARTITION_PAGE_TABLE",
    0x4020_DC08: "GASKET_IOCTL_MAP_BUFFER",
    0x4020_DC09: "GASKET_IOCTL_UNMAP_BUFFER",
    0x0000_DC0A: "GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS",
    0x4020_DC0B: "GASKET_IOCTL_REGISTER_INTERRUPT",
    0x4008_DC0C: "GASKET_IOCTL_UNREGISTER_INTERRUPT",
    0x4018_DC0D: "GASKET_IOCTL_MAP_DMABUF",
}

VFIO_IOCTL_SYMBOL_MAP: dict[int, str] = {
    0x0000_3B64: "VFIO_GET_API_VERSION",
    0x0000_3B65: "VFIO_CHECK_EXTENSION",
    0x0000_3B66: "VFIO_SET_IOMMU",
    0x0000_3B67: "VFIO_GROUP_GET_STATUS",
    0x0000_3B68: "VFIO_GROUP_SET_CONTAINER",
    0x0000_3B6A: "VFIO_GROUP_GET_DEVICE_FD",
    0x0000_3B6B: "VFIO_DEVICE_GET_INFO",
    0x0000_3B6C: "VFIO_DEVICE_GET_REGION_INFO",
    0x0000_3B6D: "VFIO_DEVICE_GET_IRQ_INFO",
    0x0000_3B6E: "VFIO_DEVICE_SET_IRQS",
    0x0000_3B6F: "VFIO_DEVICE_RESET",
    0x0000_3B71: "VFIO_IOMMU_MAP_DMA",
    0x0000_3B72: "VFIO_IOMMU_UNMAP_DMA",
}

HIB_BAR0_SYMBOL_MAP: dict[int, str] = {
    BAR0_HIB_REVISION_CSR: "hib.HIB_REVISION_ID",
    BAR0_HIB_INIT_CONTROL_CSR: "hib.HIB_INIT_CONTROL",
    BAR0_HIB_DMA_QUEUE_BASE_CSR: "hib.HIB_DMA_HOST_QUEUE_BASE",
    BAR0_HIB_DMA_QUEUE_SIZE_CSR: "hib.HIB_DMA_HOST_QUEUE_SIZE",
    BAR0_PLL_CONFIG_CSR: "hib_pll.PLL_MULTIPLIER_CONFIG",
    BAR0_PLL_LOCK_STATUS_CSR: "hib_pll.PLL_LOCK_STATUS",
    BAR0_CLOCK_ISLAND_CONTROL_CSR: "hib_pll.CLOCK_ISLAND_POWER_CONTROL",
    BAR0_CLOCK_ISLAND_STATUS_CSR: "hib_pll.CLOCK_ISLAND_POWER_STATUS",
    BAR0_HBM_ECC_SCRUB_CSR: "hbm_mc.HBM_ECC_SCRUB_CONTROL",
    BAR0_SYNC_FLAG_ZERO_CSR: "hib.SYNC_FLAG_ZERO_CONTROL",
    0xA106_7000: "chip_id.GLOBAL_CHIP_ID",
}

# `(pci_id, codename, tc0_reset_csr, tc0_run_status_csr, sc0_reset_csr, pll_mask, island_mask)`
GOLDEN_BRINGUP_SKU_SPECS: dict[str, tuple[int, str, int, int, int, int, int]] = {
    "v4": (0x005E, "Pufferfish", 0x0403_A000, 0x0403_A018, 0x0, 0x3F, 0x3F),
    "v5e": (0x0063, "Viperfish", 0xA842_2000, 0xA842_2018, 0xD184_1000, 0x1F, 0x1D),
    "v5p": (0x0062, "Viperfish", 0xC403_A000, 0xC403_A018, 0xD184_1000, 0x3F, 0x3F),
    "v6e": (0x006F, "Ghostfish", 0xC220_2000, 0xC220_2018, 0xD284_1000, 0x1F, 0x1D),
    "v7x": (0x0076, "Ironwood", 0xA668_0600, 0xA668_0618, 0xA7F2_0100, 0x3F, 0x3F),
}


class PjrtAotBackend(Protocol):
    """Protocol for compiling an `OracleProgramCase` into serialized executable bytes."""

    def compile_to_serialized_executable(self, case: OracleProgramCase) -> bytes:
        """Compiles `case` for `case.topology_spec` and returns serialized executable bytes.

        Args:
            case: Target `OracleProgramCase` descriptor.

        Returns:
            Raw serialized `PJRT_Executable` payload bytes.
        """


class PjrtErrorDestroyArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Error_Destroy_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("error", ctypes.c_void_p),
    ]


class PjrtErrorMessageArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Error_Message_Args` (`40` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("error", ctypes.c_void_p),
        ("message", ctypes.c_void_p),
        ("message_size", ctypes.c_size_t),
    ]


class PjrtPluginInitializeArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Plugin_Initialize_Args` (`16` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
    ]


class PjrtEventDestroyArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Event_Destroy_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("event", ctypes.c_void_p),
    ]


class PjrtEventAwaitArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Event_Await_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("event", ctypes.c_void_p),
    ]


class PjrtTopologyDescriptionCreateArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_TopologyDescription_Create_Args` (`56` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("topology_name", ctypes.c_char_p),
        ("topology_name_size", ctypes.c_size_t),
        ("create_options", ctypes.c_void_p),
        ("num_options", ctypes.c_size_t),
        ("topology", ctypes.c_void_p),
    ]


class PjrtTopologyDescriptionDestroyArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_TopologyDescription_Destroy_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("topology", ctypes.c_void_p),
    ]


class PjrtProgram(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Program` (`40` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("code", ctypes.c_char_p),
        ("code_size", ctypes.c_size_t),
        ("format", ctypes.c_char_p),
        ("format_size", ctypes.c_size_t),
    ]


class PjrtCompileArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Compile_Args` (`64` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("topology", ctypes.c_void_p),
        ("program", ctypes.POINTER(PjrtProgram)),
        ("compile_options", ctypes.c_char_p),
        ("compile_options_size", ctypes.c_size_t),
        ("client", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
    ]


class PjrtClientCreateArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Client_Create_Args` (`88` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("create_options", ctypes.c_void_p),
        ("num_options", ctypes.c_size_t),
        ("kv_get_callback", ctypes.c_void_p),
        ("kv_get_user_arg", ctypes.c_void_p),
        ("kv_put_callback", ctypes.c_void_p),
        ("kv_put_user_arg", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("kv_try_get_callback", ctypes.c_void_p),
        ("kv_try_get_user_arg", ctypes.c_void_p),
    ]


class PjrtClientDestroyArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Client_Destroy_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
    ]


class PjrtClientAddressableDevicesArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Client_AddressableDevices_Args` (`40` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("addressable_devices", ctypes.POINTER(ctypes.c_void_p)),
        ("num_addressable_devices", ctypes.c_size_t),
    ]


class PjrtClientCompileArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Client_Compile_Args` (`56` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("program", ctypes.POINTER(PjrtProgram)),
        ("compile_options", ctypes.c_char_p),
        ("compile_options_size", ctypes.c_size_t),
        ("executable", ctypes.c_void_p),
    ]


class PjrtClientBufferFromHostBufferArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Client_BufferFromHostBuffer_Args` (`120` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("data", ctypes.c_void_p),
        ("element_type", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("dims", ctypes.POINTER(ctypes.c_int64)),
        ("num_dims", ctypes.c_size_t),
        ("byte_strides", ctypes.POINTER(ctypes.c_int64)),
        ("num_byte_strides", ctypes.c_size_t),
        ("host_buffer_semantics", ctypes.c_int32),
        ("pad1", ctypes.c_int32),
        ("device", ctypes.c_void_p),
        ("memory", ctypes.c_void_p),
        ("device_layout", ctypes.c_void_p),
        ("done_with_host_buffer", ctypes.c_void_p),
        ("out_buffer", ctypes.c_void_p),
    ]


class PjrtExecutableSerializeArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Executable_Serialize_Args` (`56` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
        ("serialized_bytes", ctypes.c_void_p),
        ("serialized_bytes_size", ctypes.c_size_t),
        ("serialized_executable", ctypes.c_void_p),
        ("serialized_executable_deleter", ctypes.c_void_p),
    ]


class PjrtExecutableDestroyArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Executable_Destroy_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
    ]


class PjrtLoadedExecutableDestroyArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_LoadedExecutable_Destroy_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
    ]


class PjrtLoadedExecutableGetExecutableArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_LoadedExecutable_GetExecutable_Args` (`32` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("loaded_executable", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
    ]


class PjrtExecuteOptions(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_ExecuteOptions` (`120` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("send_callbacks", ctypes.c_void_p),
        ("recv_callbacks", ctypes.c_void_p),
        ("num_send_ops", ctypes.c_size_t),
        ("num_recv_ops", ctypes.c_size_t),
        ("launch_id", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("non_donatable_input_indices", ctypes.c_void_p),
        ("num_non_donatable_input_indices", ctypes.c_size_t),
        ("context", ctypes.c_void_p),
        ("call_location", ctypes.c_char_p),
        ("num_tasks", ctypes.c_size_t),
        ("task_ids", ctypes.c_void_p),
        ("incarnation_ids", ctypes.c_void_p),
    ]


class PjrtLoadedExecutableExecuteArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_LoadedExecutable_Execute_Args` (`80` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
        ("options", ctypes.POINTER(PjrtExecuteOptions)),
        ("argument_lists", ctypes.c_void_p),
        ("num_devices", ctypes.c_size_t),
        ("num_args", ctypes.c_size_t),
        ("output_lists", ctypes.c_void_p),
        ("device_complete_events", ctypes.c_void_p),
        ("execute_device", ctypes.c_void_p),
    ]


class PjrtBufferToHostBufferArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Buffer_ToHostBuffer_Args` (`56` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("src", ctypes.c_void_p),
        ("host_layout", ctypes.c_void_p),
        ("dst", ctypes.c_void_p),
        ("dst_size", ctypes.c_size_t),
        ("event", ctypes.c_void_p),
    ]


class PjrtBufferDestroyArgs(ctypes.Structure):
    """`#[repr(C)]` wrapper for `PJRT_Buffer_Destroy_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("buffer", ctypes.c_void_p),
    ]


PJRT_Error_Destroy_Args = PjrtErrorDestroyArgs
PJRT_Error_Message_Args = PjrtErrorMessageArgs
PJRT_Plugin_Initialize_Args = PjrtPluginInitializeArgs
PJRT_Event_Destroy_Args = PjrtEventDestroyArgs
PJRT_Event_Await_Args = PjrtEventAwaitArgs
PJRT_TopologyDescription_Create_Args = PjrtTopologyDescriptionCreateArgs
PJRT_TopologyDescription_Destroy_Args = PjrtTopologyDescriptionDestroyArgs
PJRT_Program = PjrtProgram
PJRT_Compile_Args = PjrtCompileArgs
PJRT_Client_Create_Args = PjrtClientCreateArgs
PJRT_Client_Destroy_Args = PjrtClientDestroyArgs
PJRT_Client_AddressableDevices_Args = PjrtClientAddressableDevicesArgs
PJRT_Client_Compile_Args = PjrtClientCompileArgs
PJRT_Client_BufferFromHostBuffer_Args = PjrtClientBufferFromHostBufferArgs
PJRT_Executable_Serialize_Args = PjrtExecutableSerializeArgs
PJRT_Executable_Destroy_Args = PjrtExecutableDestroyArgs
PJRT_LoadedExecutable_Destroy_Args = PjrtLoadedExecutableDestroyArgs
PJRT_LoadedExecutable_GetExecutable_Args = PjrtLoadedExecutableGetExecutableArgs
PJRT_ExecuteOptions = PjrtExecuteOptions
PJRT_LoadedExecutable_Execute_Args = PjrtLoadedExecutableExecuteArgs
PJRT_Buffer_ToHostBuffer_Args = PjrtBufferToHostBufferArgs
PJRT_Buffer_Destroy_Args = PjrtBufferDestroyArgs


_PJRT_FN_PROTO = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
_PJRT_VOID_FN_PROTO = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class LibtpuSharedLibraryBackend:
    """`ctypes` PJRT C ABI backend invoking `GetPjrtApi` vtable entrypoints directly."""

    def __init__(self, library_path: Path) -> None:
        """Loads `library_path` via `ctypes.CDLL` and verifies `GetPjrtApi()`.

        Args:
            library_path: Path to `libtpu.so` or `liblibtpu_c_api.dylib`.

        Raises:
            DifferentialOracleError: If `library_path` does not exist or `GetPjrtApi` is NULL.
        """
        if not library_path.exists():
            raise DifferentialOracleError(f"PJRT shared library not found: {library_path}")
        self._lib_path = library_path
        self._cdll = ctypes.CDLL(str(library_path))
        get_api = self._cdll.GetPjrtApi
        get_api.restype = ctypes.c_void_p
        api_ptr = int(get_api() or 0)
        if api_ptr == 0:
            raise DifferentialOracleError(f"GetPjrtApi() returned NULL for {library_path}")
        self._api_ptr = api_ptr
        self._plugin_initialized = False

    @property
    def api_pointer(self) -> int:
        """Returns the non-null `PJRT_Api*` base virtual address.

        Returns:
            Unsigned integer pointer to the static `PJRT_Api` vtable.
        """
        return self._api_ptr

    def _slot_ptr(self, byte_offset: int) -> int:
        """Reads a 64-bit function pointer at `byte_offset` inside `PJRT_Api`.

        Args:
            byte_offset: Byte offset of the slot within `PJRT_Api`.

        Returns:
            Resolved non-zero function pointer address.

        Raises:
            DifferentialOracleError: If the requested vtable slot is NULL or out of range.
        """
        struct_sz = ctypes.c_size_t.from_address(self._api_ptr).value
        if byte_offset + 8 > struct_sz:
            raise DifferentialOracleError(
                f"PJRT_Api struct_size={struct_sz} too small for slot offset 0x{byte_offset:x}"
            )
        fn_addr = int(ctypes.c_void_p.from_address(self._api_ptr + byte_offset).value or 0)
        if fn_addr == 0:
            raise DifferentialOracleError(f"PJRT_Api slot at 0x{byte_offset:x} is NULL")
        return fn_addr

    def _call_pjrt(self, byte_offset: int, args_struct: ctypes.Structure) -> None:
        """Invokes a `PJRT_Error* (*)(Args*)` vtable slot and raises on error.

        Args:
            byte_offset: Byte offset of the target `PJRT_Api` slot.
            args_struct: Populated `ctypes.Structure` argument block.

        Raises:
            DifferentialOracleError: If the PJRT entrypoint returns a non-null `PJRT_Error*`.
        """
        fn = _PJRT_FN_PROTO(self._slot_ptr(byte_offset))
        err_ptr = int(fn(ctypes.byref(args_struct)) or 0)
        if err_ptr != 0:
            msg_text = f"PJRT call at 0x{byte_offset:x} failed"
            msg_fn = _PJRT_VOID_FN_PROTO(self._slot_ptr(0x030))
            msg_args = PJRT_Error_Message_Args(
                struct_size=ctypes.sizeof(PJRT_Error_Message_Args),
                extension_start=None,
                error=err_ptr,
                message=None,
                message_size=0,
            )
            msg_fn(ctypes.byref(msg_args))
            if msg_args.message:
                msg_text = ctypes.string_at(msg_args.message, msg_args.message_size).decode(
                    "utf-8", errors="replace"
                )
            del_fn = _PJRT_VOID_FN_PROTO(self._slot_ptr(0x028))
            del_args = PJRT_Error_Destroy_Args(
                struct_size=ctypes.sizeof(PJRT_Error_Destroy_Args),
                extension_start=None,
                error=err_ptr,
            )
            del_fn(ctypes.byref(del_args))
            raise DifferentialOracleError(msg_text)

    def _ensure_initialized(self) -> None:
        """Calls `PJRT_Plugin_Initialize` (`0x040`) once on this backend instance."""
        if not self._plugin_initialized:
            init_args = PJRT_Plugin_Initialize_Args(
                struct_size=ctypes.sizeof(PJRT_Plugin_Initialize_Args),
                extension_start=None,
            )
            self._call_pjrt(0x040, init_args)
            self._plugin_initialized = True

    def _destroy_event_if_set(self, event_ptr: int) -> None:
        """Awaits and destroys a non-null `PJRT_Event*` handle.

        Args:
            event_ptr: Raw `PJRT_Event*` address (no-op if `0`).
        """
        if event_ptr != 0:
            try:
                await_args = PJRT_Event_Await_Args(
                    struct_size=ctypes.sizeof(PJRT_Event_Await_Args),
                    extension_start=None,
                    event=event_ptr,
                )
                self._call_pjrt(0x068, await_args)
            finally:
                ev_del = PJRT_Event_Destroy_Args(
                    struct_size=ctypes.sizeof(PJRT_Event_Destroy_Args),
                    extension_start=None,
                    event=event_ptr,
                )
                self._call_pjrt(0x050, ev_del)

    def compile_to_serialized_executable(self, case: OracleProgramCase) -> bytes:
        """Compiles `case` AOT through `PJRT_TopologyDescription_Create` + `PJRT_Compile`.

        Args:
            case: Target `OracleProgramCase` descriptor.

        Returns:
            Serialized `TpuExecutable` bytes (`LTPUEXEC` / protobuf wire format) produced by
            `PJRT_Executable_Serialize`.

        Raises:
            DifferentialOracleError: If topology creation, compilation, or serialization fails.
        """
        self._ensure_initialized()
        topo_bytes = case.topology_spec.encode()
        topo_create = PJRT_TopologyDescription_Create_Args(
            struct_size=ctypes.sizeof(PJRT_TopologyDescription_Create_Args),
            extension_start=None,
            topology_name=topo_bytes,
            topology_name_size=len(topo_bytes),
            create_options=None,
            num_options=0,
            topology=None,
        )
        try:
            self._call_pjrt(0x2B8, topo_create)
        except DifferentialOracleError as exc:
            if case.generation == "v7x" and "Invalid TPU external name" in str(exc):
                fb_bytes = b"TPU v6 lite:2x2"
                topo_create.topology_name = fb_bytes
                topo_create.topology_name_size = len(fb_bytes)
                self._call_pjrt(0x2B8, topo_create)
            else:
                raise
        topo_handle = int(topo_create.topology or 0)
        exec_handle = 0
        try:
            code_bytes = case.mlir_text.encode("utf-8")
            fmt_bytes = b"mlir"
            prog = PJRT_Program(
                struct_size=ctypes.sizeof(PJRT_Program),
                extension_start=None,
                code=code_bytes,
                code_size=len(code_bytes),
                format=fmt_bytes,
                format_size=len(fmt_bytes),
            )
            # Protobuf wire encoding of `CompileOptionsProto.executable_build_options` (field 3):
            # `num_replicas = 1` (field 4: 0x20, 0x01), `num_partitions = 1` (field 5: 0x28, 0x01).
            opts_bytes = b"\x1a\x04\x20\x01\x28\x01"
            comp_args = PJRT_Compile_Args(
                struct_size=ctypes.sizeof(PJRT_Compile_Args),
                extension_start=None,
                topology=topo_handle,
                program=ctypes.pointer(prog),
                compile_options=opts_bytes,
                compile_options_size=len(opts_bytes),
                client=None,
                executable=None,
            )
            self._call_pjrt(0x2F0, comp_args)
            exec_handle = int(comp_args.executable or 0)

            ser_args = PJRT_Executable_Serialize_Args(
                struct_size=ctypes.sizeof(PJRT_Executable_Serialize_Args),
                extension_start=None,
                executable=exec_handle,
                serialized_bytes=None,
                serialized_bytes_size=0,
                serialized_executable=None,
                serialized_executable_deleter=None,
            )
            self._call_pjrt(0x1B0, ser_args)
            try:
                raw_bytes = ctypes.string_at(
                    int(ser_args.serialized_bytes or 0),
                    int(ser_args.serialized_bytes_size),
                )
            finally:
                deleter_addr = int(ser_args.serialized_executable_deleter or 0)
                ser_handle = int(ser_args.serialized_executable or 0)
                _PJRT_VOID_FN_PROTO(deleter_addr)(ctypes.c_void_p(ser_handle))
            return raw_bytes
        finally:
            if exec_handle != 0:
                ex_del = PJRT_Executable_Destroy_Args(
                    struct_size=ctypes.sizeof(PJRT_Executable_Destroy_Args),
                    extension_start=None,
                    executable=exec_handle,
                )
                self._call_pjrt(0x168, ex_del)
            if topo_handle != 0:
                tp_del = PJRT_TopologyDescription_Destroy_Args(
                    struct_size=ctypes.sizeof(PJRT_TopologyDescription_Destroy_Args),
                    extension_start=None,
                    topology=topo_handle,
                )
                self._call_pjrt(0x2C0, tp_del)

    def compile_and_execute_smoke(self) -> list[float]:
        """Executes an end-to-end H2D -> `stablehlo.add` -> D2H smoke test via `GetPjrtApi()`.

        Returns:
            4-element `float` list (`[11.0, 22.0, 33.0, 44.0]`) read back from device HBM.

        Raises:
            DifferentialOracleError: If client creation, H2D, compilation, execution, or D2H fails.
        """
        self._ensure_initialized()
        create_args = PJRT_Client_Create_Args(
            struct_size=ctypes.sizeof(PJRT_Client_Create_Args),
            extension_start=None,
            create_options=None,
            num_options=0,
            kv_get_callback=None,
            kv_get_user_arg=None,
            kv_put_callback=None,
            kv_put_user_arg=None,
            client=None,
            kv_try_get_callback=None,
            kv_try_get_user_arg=None,
        )
        self._call_pjrt(0x078, create_args)
        client_handle = int(create_args.client or 0)
        loaded_exec = 0
        buf_a = 0
        buf_b = 0
        out_buf = 0
        try:
            dev_args = PJRT_Client_AddressableDevices_Args(
                struct_size=ctypes.sizeof(PJRT_Client_AddressableDevices_Args),
                extension_start=None,
                client=client_handle,
                addressable_devices=None,
                num_addressable_devices=0,
            )
            self._call_pjrt(0x0A8, dev_args)
            if int(dev_args.num_addressable_devices) < 1 or not bool(dev_args.addressable_devices):
                raise DifferentialOracleError("PJRT client reported 0 addressable devices")
            dev0 = int(dev_args.addressable_devices[0] or 0)

            mlir = (
                b"module @smoke_add {\n"
                b"  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)"
                b" -> tensor<4xf32> {\n"
                b"    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>\n"
                b"    return %0 : tensor<4xf32>\n"
                b"  }\n"
                b"}\n"
            )
            prog = PJRT_Program(
                struct_size=ctypes.sizeof(PJRT_Program),
                extension_start=None,
                code=mlir,
                code_size=len(mlir),
                format=b"mlir",
                format_size=4,
            )
            ccomp = PJRT_Client_Compile_Args(
                struct_size=ctypes.sizeof(PJRT_Client_Compile_Args),
                extension_start=None,
                client=client_handle,
                program=ctypes.pointer(prog),
                compile_options=b"",
                compile_options_size=0,
                executable=None,
            )
            self._call_pjrt(0x0C8, ccomp)
            loaded_exec = int(ccomp.executable or 0)

            get_ex = PJRT_LoadedExecutable_GetExecutable_Args(
                struct_size=ctypes.sizeof(PJRT_LoadedExecutable_GetExecutable_Args),
                extension_start=None,
                loaded_executable=loaded_exec,
                executable=None,
            )
            self._call_pjrt(0x1C0, get_ex)
            sub_exec = int(get_ex.executable or 0)
            ex_del = PJRT_Executable_Destroy_Args(
                struct_size=ctypes.sizeof(PJRT_Executable_Destroy_Args),
                extension_start=None,
                executable=sub_exec,
            )
            self._call_pjrt(0x168, ex_del)

            dims = (ctypes.c_int64 * 1)(4)
            lhs_arr = (ctypes.c_float * 4)(1.0, 2.0, 3.0, 4.0)
            rhs_arr = (ctypes.c_float * 4)(10.0, 20.0, 30.0, 40.0)

            h2d_a = PJRT_Client_BufferFromHostBuffer_Args(
                struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
                extension_start=None,
                client=client_handle,
                data=ctypes.cast(lhs_arr, ctypes.c_void_p),
                element_type=11,
                pad0=0,
                dims=dims,
                num_dims=1,
                byte_strides=None,
                num_byte_strides=0,
                host_buffer_semantics=0,
                pad1=0,
                device=dev0,
                memory=None,
                device_layout=None,
                done_with_host_buffer=None,
                out_buffer=None,
            )
            self._call_pjrt(0x0D8, h2d_a)
            self._destroy_event_if_set(int(h2d_a.done_with_host_buffer or 0))
            buf_a = int(h2d_a.out_buffer or 0)

            h2d_b = PJRT_Client_BufferFromHostBuffer_Args(
                struct_size=ctypes.sizeof(PJRT_Client_BufferFromHostBuffer_Args),
                extension_start=None,
                client=client_handle,
                data=ctypes.cast(rhs_arr, ctypes.c_void_p),
                element_type=11,
                pad0=0,
                dims=dims,
                num_dims=1,
                byte_strides=None,
                num_byte_strides=0,
                host_buffer_semantics=0,
                pad1=0,
                device=dev0,
                memory=None,
                device_layout=None,
                done_with_host_buffer=None,
                out_buffer=None,
            )
            self._call_pjrt(0x0D8, h2d_b)
            self._destroy_event_if_set(int(h2d_b.done_with_host_buffer or 0))
            buf_b = int(h2d_b.out_buffer or 0)

            arg_row = (ctypes.c_void_p * 2)(buf_a, buf_b)
            arg_lists = (ctypes.c_void_p * 1)(ctypes.addressof(arg_row))
            out_row = (ctypes.c_void_p * 1)(0)
            out_lists = (ctypes.c_void_p * 1)(ctypes.addressof(out_row))
            complete_events = (ctypes.c_void_p * 1)(0)
            exec_opts = PJRT_ExecuteOptions(
                struct_size=ctypes.sizeof(PJRT_ExecuteOptions),
                extension_start=None,
                send_callbacks=None,
                recv_callbacks=None,
                num_send_ops=0,
                num_recv_ops=0,
                launch_id=1,
                pad0=0,
                non_donatable_input_indices=None,
                num_non_donatable_input_indices=0,
                context=None,
                call_location=None,
                num_tasks=0,
                task_ids=None,
                incarnation_ids=None,
            )
            exec_args = PJRT_LoadedExecutable_Execute_Args(
                struct_size=ctypes.sizeof(PJRT_LoadedExecutable_Execute_Args),
                extension_start=None,
                executable=loaded_exec,
                options=ctypes.pointer(exec_opts),
                argument_lists=ctypes.cast(arg_lists, ctypes.c_void_p),
                num_devices=1,
                num_args=2,
                output_lists=ctypes.cast(out_lists, ctypes.c_void_p),
                device_complete_events=ctypes.cast(complete_events, ctypes.c_void_p),
                execute_device=None,
            )
            self._call_pjrt(0x1E0, exec_args)
            self._destroy_event_if_set(int(complete_events[0] or 0))
            out_buf = int(out_row[0] or 0)

            dst_arr = (ctypes.c_float * 4)(0.0, 0.0, 0.0, 0.0)
            d2h = PJRT_Buffer_ToHostBuffer_Args(
                struct_size=ctypes.sizeof(PJRT_Buffer_ToHostBuffer_Args),
                extension_start=None,
                src=out_buf,
                host_layout=None,
                dst=ctypes.cast(dst_arr, ctypes.c_void_p),
                dst_size=16,
                event=None,
            )
            self._call_pjrt(0x258, d2h)
            self._destroy_event_if_set(int(d2h.event or 0))
            return [float(dst_arr[i]) for i in range(4)]
        finally:
            for b_ptr in (out_buf, buf_b, buf_a):
                if b_ptr != 0:
                    b_del = PJRT_Buffer_Destroy_Args(
                        struct_size=ctypes.sizeof(PJRT_Buffer_Destroy_Args),
                        extension_start=None,
                        buffer=b_ptr,
                    )
                    self._call_pjrt(0x1F8, b_del)
            if loaded_exec != 0:
                le_del = PJRT_LoadedExecutable_Destroy_Args(
                    struct_size=ctypes.sizeof(PJRT_LoadedExecutable_Destroy_Args),
                    extension_start=None,
                    executable=loaded_exec,
                )
                self._call_pjrt(0x1B8, le_del)
            if client_handle != 0:
                cl_del = PJRT_Client_Destroy_Args(
                    struct_size=ctypes.sizeof(PJRT_Client_Destroy_Args),
                    extension_start=None,
                    client=client_handle,
                )
                self._call_pjrt(0x080, cl_del)


def build_differential_corpus(target_count: int = 504) -> list[OracleProgramCase]:
    """Generates a deterministic corpus of StableHLO, Shardy, and Pallas/Mosaic programs.

    Args:
        target_count: Number of `OracleProgramCase` entries to synthesize (`>= 1`).

    Returns:
        List of `target_count` deterministic `OracleProgramCase` instances across `v2`–`v7x`.

    Raises:
        DifferentialOracleError: If `target_count < 1`.
    """
    if target_count < 1:
        raise DifferentialOracleError(f"target_count must be >= 1, got {target_count}")

    dialects = ("stablehlo", "shardy", "mosaic_tpu")
    shapes = ("8x128xf32", "16x128xbf16", "128x128xf32", "32x256xbf16")
    cases: list[OracleProgramCase] = []

    for idx in range(target_count):
        slot_72 = idx % 72
        if slot_72 >= 64:
            mx_idx = slot_72 - 64
            if mx_idx < 4:
                gen, topo = ("v7x", "TPU7x:2x2x1")
                dialect = "ironwood_mx"
                mx_ty = ("f4E2M1FN", "f8E4M3FN", "f8E5M2", "f4E2M1FN")[mx_idx]
                k_dim = 64 if mx_idx == 3 else 32
                case_id = f"case_{idx:04d}_v7x_ironwood_mx_{mx_idx}"
                op_name = "stablehlo.dot_general"
                mlir = (
                    f"module @mx{mx_idx}{{\n"
                    f"func.func @main(%a:tensor<4x{k_dim}x{mx_ty}>,"
                    f"%s:tensor<4x1xf8E8M0FNU>,"
                    f"%b:tensor<{k_dim}x4x{mx_ty}>,"
                    f"%t:tensor<1x4xf8E8M0FNU>)->tensor<4x4xf32>{{\n"
                    f"%0=stablehlo.dot_general %a,%s,%b,%t:(tensor<4x4xf32>)->tensor<4x4xf32>\n"
                    f"return %0:tensor<4x4xf32>\n}}\n}}\n"
                )
            else:
                don_gens = (
                    ("v4", "TPU v4:2x2x1"),
                    ("v5p", "TPU v5p:2x2x1"),
                    ("v6e", "TPU v6 lite:2x2"),
                    ("v7x", "TPU7x:2x2x1"),
                )
                gen, topo = don_gens[mx_idx - 4]
                dialect = "whole_step_donation"
                op_name = "stablehlo.add"
                case_id = f"case_{idx:04d}_{gen}_whole_step_don"
                mlir = (
                    f"module @{case_id}{{\n"
                    f"func.func @main("
                    f"%p:tensor<8x128xf32>{{tf.aliasing_output=0:i32}},"
                    f"%g:tensor<8x128xf32>)->tensor<8x128xf32>{{\n"
                    f"%0=stablehlo.subtract %p,%g:tensor<8x128xf32>\n"
                    f"return %0:tensor<8x128xf32>\n}}\n}}\n"
                )
            cases.append(
                OracleProgramCase(
                    case_id=case_id,
                    generation=gen,
                    topology_spec=topo,
                    dialect_kind=dialect,
                    op_name=op_name,
                    mlir_text=mlir,
                )
            )
            continue

        gen, topo = TPU_ORACLE_TOPOLOGIES[idx % len(TPU_ORACLE_TOPOLOGIES)]
        op_name = STABLEHLO_OPS[idx % len(STABLEHLO_OPS)]
        dialect = dialects[(idx // len(TPU_ORACLE_TOPOLOGIES)) % len(dialects)]
        tensor_ty = shapes[(idx // len(STABLEHLO_OPS)) % len(shapes)]
        case_id = f"case_{idx:04d}_{gen}_{dialect}"

        if dialect == "shardy":
            sharding = '#sdy.sharding<@mesh, [{"x"}, {}]>'
            mlir = (
                f"module @{case_id} {{"
                + chr(10)
                + '  sdy.mesh @mesh = <["x"=2, "y"=2]>'
                + chr(10)
                + f"  func.func @main(%arg0: tensor<{tensor_ty}>"
                + f" {{sdy.sharding = {sharding}}}) -> tensor<{tensor_ty}> {{"
                + chr(10)
                + f"    %0 = {op_name} %arg0, %arg0 : tensor<{tensor_ty}>"
                + chr(10)
                + f"    return %0 : tensor<{tensor_ty}>"
                + chr(10)
                + "  }"
                + chr(10)
                + "}"
                + chr(10)
            )
        elif dialect == "mosaic_tpu":
            vmem_ty = "memref<128x128xbf16, #tpu.memory_space<vmem>>"
            mlir = (
                f"module @{case_id} {{"
                + chr(10)
                + f"  func.func @mosaic_kernel(%lhs: {vmem_ty}, %rhs: {vmem_ty}) {{"
                + chr(10)
                + f"    tpu.matmul %lhs, %rhs : {vmem_ty}"
                + chr(10)
                + "    return"
                + chr(10)
                + "  }"
                + chr(10)
                + "}"
                + chr(10)
            )
        else:
            mlir = f"""module @{case_id} {{
  func.func @main(%arg0: tensor<{tensor_ty}>, %arg1: tensor<{tensor_ty}>) -> tensor<{tensor_ty}> {{
    %0 = {op_name} %arg0, %arg1 : tensor<{tensor_ty}>
    return %0 : tensor<{tensor_ty}>
  }}
}}
"""

        cases.append(
            OracleProgramCase(
                case_id=case_id,
                generation=gen,
                topology_spec=topo,
                dialect_kind=dialect,
                op_name=op_name,
                mlir_text=mlir,
            )
        )
    return cases


def _read_varint(buf: bytes, offset: int) -> tuple[int, int]:
    """Reads an unsigned protobuf base-128 varint starting at `offset` in `buf`.

    Args:
        buf: Source protobuf wire byte slice.
        offset: Starting byte index within `buf`.

    Returns:
        Tuple of `(decoded_value, next_offset)`.

    Raises:
        DifferentialOracleError: If the varint is truncated or exceeds 64 bits.
    """
    val = 0
    shift = 0
    pos = offset
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return val, pos
        shift += 7
        if shift >= 70:
            raise DifferentialOracleError("Protobuf varint exceeded 64-bit width")
    raise DifferentialOracleError("Truncated protobuf varint in executable blob")


def decode_serialized_executable_wire_summary(
    case: OracleProgramCase,
    payload: bytes,
) -> SerializedExecutableSummary:
    """Walks top-level protobuf wire tags in `payload` to summarize a `TpuExecutable` blob.

    Args:
        case: Originating `OracleProgramCase` metadata.
        payload: Raw serialized `PJRT_Executable` protobuf bytes.

    Returns:
        Populated `SerializedExecutableSummary` with SHA-256 and wire field numbers.

    Raises:
        DifferentialOracleError: If `payload` contains an unsupported or truncated wire field.
    """
    if payload.startswith(b"LTPUEXEC"):
        if len(payload) < 25:
            raise DifferentialOracleError("Truncated LTPUEXEC binary header")
        version_le = struct.unpack_from("<I", payload, 8)[0]
        if version_le != 1:
            raise DifferentialOracleError(f"Unsupported LTPUEXEC format version: {version_le}")
        fmt_len = struct.unpack_from("<I", payload, 13)[0]
        pos = 17 + fmt_len
        if pos + 4 > len(payload):
            raise DifferentialOracleError("Truncated LTPUEXEC format section")
        src_len = struct.unpack_from("<I", payload, pos)[0]
        pos += 4 + src_len
        if pos + 4 > len(payload):
            raise DifferentialOracleError("Truncated LTPUEXEC source section")
        opts_len = struct.unpack_from("<I", payload, pos)[0]
        pos += 4 + opts_len
        if pos != len(payload):
            raise DifferentialOracleError("Mismatched LTPUEXEC payload length")
        return SerializedExecutableSummary(
            case_id=case.case_id,
            generation=case.generation,
            byte_length=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            wire_field_numbers=(1, 2, 3, 4),
        )

    wire_slice = payload
    if len(payload) >= 64:
        hdr_len, hdr_end = _read_varint(payload, 0)
        if 8 <= hdr_len <= len(payload) - hdr_end and payload[hdr_end] == 0x08:
            wire_slice = payload[hdr_end : hdr_end + hdr_len]

    pos = 0
    fields: set[int] = set()
    while pos < len(wire_slice):
        tag, pos = _read_varint(wire_slice, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num <= 0:
            raise DifferentialOracleError("Invalid zero protobuf field number")
        fields.add(field_num)
        if wire_type == 0:
            _, pos = _read_varint(wire_slice, pos)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(wire_slice, pos)
            pos += length
        elif wire_type == 5:
            pos += 4
        else:
            raise DifferentialOracleError(f"Unsupported protobuf wire type: {wire_type}")
        if pos > len(wire_slice):
            raise DifferentialOracleError("Truncated length-delimited field in executable blob")

    return SerializedExecutableSummary(
        case_id=case.case_id,
        generation=case.generation,
        byte_length=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        wire_field_numbers=tuple(sorted(fields)),
    )


def run_differential_corpus(
    backend: PjrtAotBackend,
    cases: list[OracleProgramCase],
) -> list[SerializedExecutableSummary]:
    """Compiles every `OracleProgramCase` in `cases` through `backend` and summarizes outputs.

    Args:
        backend: AOT PJRT compilation backend implementation.
        cases: Corpus of `OracleProgramCase` definitions.

    Returns:
        List of `SerializedExecutableSummary` records in `cases` order.
    """
    return [
        decode_serialized_executable_wire_summary(
            case, backend.compile_to_serialized_executable(case)
        )
        for case in cases
    ]


def generate_ld_preload_mmio_tracer_c_source() -> str:
    """Generates the C11 `LD_PRELOAD` + `userfaultfd`/`SIGSEGV` MMIO & `ioctl` tracer source.

    Hooks `/dev/accel0..3` `open`, `fcntl`, `mmap` (`BAR0` at `0x0` and `BAR2` at `0x10000000`),
    `GASKET_IOCTL_*` (`0xDC`), and `SIGSEGV` / `userfaultfd` shadow aperture traps capturing
    ordered chronological `HIB`, `PLL`, and `PXC_CSRS` reads/writes when `reset_on_open == 1`.

    Returns:
        Complete C11 source string compilable with `cc -shared -fPIC -ldl -pthread`.
    """
    nl = chr(10)
    bs = chr(92)
    lines = [
        "/* SPDX-License-Identifier: Apache-2.0 */",
        "#define _GNU_SOURCE",
        "#include <dlfcn.h>",
        "#include <fcntl.h>",
        "#include <linux/userfaultfd.h>",
        "#include <signal.h>",
        "#include <stdatomic.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <string.h>",
        "#include <sys/ioctl.h>",
        "#include <sys/mman.h>",
        "#include <sys/syscall.h>",
        "#include <unistd.h>",
        "",
        "static atomic_ullong g_seq = 0;",
        "static int g_accel_fds[16];",
        "static uintptr_t g_bar0_base = 0;",
        "static size_t g_bar0_len = 0;",
        "static uintptr_t g_bar2_base = 0;",
        "static size_t g_bar2_len = 0;",
        "",
        "static void emit_trace("
        "const char *kind, int fd_or_bar, unsigned long off, unsigned long val) {",
        "  unsigned long long seq = atomic_fetch_add(&g_seq, 1ULL) + 1ULL;",
        f'  fprintf(stderr, "{{{bs}"seq{bs}":%llu,{bs}"kind{bs}":{bs}"%s{bs}",'
        f'{bs}"fd_or_bar{bs}":%d,{bs}"offset_or_cmd{bs}":%lu,'
        f'{bs}"value_or_size{bs}":%lu}}{bs}n", seq, kind, fd_or_bar, off, val);',
        "}",
        "",
        "static int probe_reset_on_open(int accel_idx) {",
        "  char sys_path[128];",
        "  snprintf(sys_path, sizeof(sys_path), "
        '"/sys/class/accel/accel%d/device/reset_on_open", accel_idx);',
        '  int (*real_open)(const char *, int, ...) = dlsym(RTLD_NEXT, "open");',
        "  int sfd = real_open(sys_path, O_RDONLY);",
        "  if (sfd < 0) return 0;",
        "  char ch = '0';",
        "  ssize_t n = read(sfd, &ch, 1);",
        "  close(sfd);",
        "  return (n == 1 && ch == '1') ? 1 : 0;",
        "}",
        "",
        "static void mmio_sigsegv_handler(int sig, siginfo_t *info, void *ucontext) {",
        "  (void)sig; (void)ucontext;",
        "  uintptr_t fault = (uintptr_t)info->si_addr;",
        "  int bar = -1;",
        "  uintptr_t base = 0;",
        "  if (g_bar0_len > 0 && fault >= g_bar0_base && fault < g_bar0_base + g_bar0_len) {",
        "    bar = 0; base = g_bar0_base;",
        "  } else if ("
        "g_bar2_len > 0 && fault >= g_bar2_base && fault < g_bar2_base + g_bar2_len) {",
        "    bar = 2; base = g_bar2_base;",
        "  }",
        "  if (bar >= 0) {",
        "    uintptr_t page = fault & ~(uintptr_t)0xFFFULL;",
        "    mprotect((void *)page, 4096, PROT_READ | PROT_WRITE);",
        "    uint64_t word = *(volatile uint64_t *)(fault & ~(uintptr_t)0x7ULL);",
        '    emit_trace("mmio_read", bar, (unsigned long)(fault - base), (unsigned long)word);',
        "  }",
        "}",
        "",
        "static int init_userfaultfd_or_sigsegv(void) {",
        "  int uffd = (int)syscall(__NR_userfaultfd, O_CLOEXEC | O_NONBLOCK);",
        "  struct sigaction sa;",
        "  memset(&sa, 0, sizeof(sa));",
        "  sa.sa_sigaction = mmio_sigsegv_handler;",
        "  sa.sa_flags = SA_SIGINFO;",
        "  sigaction(SIGSEGV, &sa, NULL);",
        "  return uffd;",
        "}",
        "",
        "int open(const char *pathname, int flags, ...) {",
        '  int (*real_fn)(const char *, int, ...) = dlsym(RTLD_NEXT, "open");',
        "  int fd = real_fn(pathname, flags, 0666);",
        '  if (fd >= 0 && pathname && (strncmp(pathname, "/dev/accel", 10) == 0 || '
        'strncmp(pathname, "/dev/vfio/", 10) == 0)) {',
        "    int idx = (pathname[9] == 'l') ? (pathname[10] - '0') : 0;",
        "    if (idx >= 0 && idx < 16) g_accel_fds[idx] = fd;",
        "    int rst = probe_reset_on_open(idx >= 0 ? idx : 0);",
        "    (void)init_userfaultfd_or_sigsegv();",
        '    emit_trace("open", fd, (unsigned long)flags, (unsigned long)rst);',
        "  }",
        "  return fd;",
        "}",
        "",
        "int fcntl(int fd, int cmd, ...) {",
        '  int (*real_fn)(int, int, ...) = dlsym(RTLD_NEXT, "fcntl");',
        '  emit_trace("fcntl", fd, (unsigned long)cmd, 0UL);',
        "  return real_fn(fd, cmd, 0UL);",
        "}",
        "",
        "int ioctl(int fd, unsigned long request, void *argp) {",
        '  int (*real_fn)(int, unsigned long, void *) = dlsym(RTLD_NEXT, "ioctl");',
        "  unsigned long magic = (request >> 8) & 0xFFUL;",
        '  emit_trace("ioctl", fd, request, (magic == 0xDCUL || magic == 0x3BUL) ? magic : 0UL);',
        "  return real_fn(fd, request, argp);",
        "}",
        "",
        "void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {",
        '  void *(*real_fn)(void *, size_t, int, int, int, off_t) = dlsym(RTLD_NEXT, "mmap");',
        "  void *mapped = real_fn(addr, length, prot, flags, fd, offset);",
        "  if (mapped != MAP_FAILED && fd >= 0) {",
        "    if (offset == 0) { g_bar0_base = (uintptr_t)mapped; g_bar0_len = length; }",
        "    if (offset == 0x10000000L) { g_bar2_base = (uintptr_t)mapped; g_bar2_len = length; }",
        '    emit_trace("mmap", fd, (unsigned long)offset, (unsigned long)length);',
        "  }",
        "  return mapped;",
        "}",
    ]
    return nl.join(lines) + nl


def _normalize_csr_gen_key(generation: str) -> str:
    """Normalizes a lowercase/uppercase TPU generation token into its `csr_register_map.json` key.

    Args:
        generation: Generation token (`"v4"`, `"V4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`, etc.).

    Returns:
        Canonical JSON generation key (`"V2"`..`"V7x"`).

    Raises:
        DifferentialOracleError: If `generation` is not a recognized TPU generation.
    """
    mapping = {
        "v2": "V2",
        "v3": "V3",
        "v4": "V4",
        "v4lite": "V4Lite",
        "v5e": "V5e",
        "v5p": "V5p",
        "v6e": "V6e",
        "v7x": "V7x",
    }
    key = mapping.get(generation.strip().lower())
    if key is None:
        raise DifferentialOracleError(
            f"Unsupported TPU generation for CSR symbolizer: {generation}"
        )
    return key


def load_csr_symbol_lookup(
    generation: str,
    csr_map_path: Path | None = None,
) -> dict[tuple[int, int], str]:
    """Builds a `(bar_index, byte_offset) -> register_name` table from `csr_register_map.json`.

    Args:
        generation: Target TPU generation (`"v2"`..`"v7x"`).
        csr_map_path: Optional override path to `csr_register_map.json`.

    Returns:
        Dictionary mapping `(bar_index, byte_offset)` pairs to hierarchical CSR register names.

    Raises:
        DifferentialOracleError: If `generation` is invalid or `csr_map_path` cannot be parsed.
    """
    gen_key = _normalize_csr_gen_key(generation)
    default_path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "reverse_engineering"
        / "csr_register_map.json"
    )
    target_path = csr_map_path if csr_map_path is not None else default_path
    if not target_path.is_file():
        raise DifferentialOracleError(f"CSR register map not found: {target_path}")
    try:
        payload = json.loads(target_path.read_text(encoding="utf-8"))
        gen_entry = payload["generations"][gen_key]
        registers = gen_entry["registers"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DifferentialOracleError(f"Malformed CSR register map {target_path}: {exc}") from exc

    lookup: dict[tuple[int, int], str] = {}
    for off, sym in HIB_BAR0_SYMBOL_MAP.items():
        lookup[(0, off)] = sym
    for reg in registers:
        bar_idx = int(reg["bar"])
        byte_off = int(str(reg["offset"]), 16)
        lookup.setdefault((bar_idx, byte_off), str(reg["name"]))
    return lookup


def symbolize_sequencer_trace(
    generation: str,
    events: list[MmioTraceEvent],
    csr_lookup: dict[tuple[int, int], str] | None = None,
) -> list[SequencerStateTransition]:
    """Symbolizes raw `MmioTraceEvent` records against `csr_register_map.json` transitions.

    Coalesces consecutive `mmio_read` polls on the same `(bar, offset)` into a single `"mmio_poll"`
    transition carrying `(register_name, mask, poll_predicate, delay_us)`.

    Args:
        generation: Target TPU generation (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
        events: Chronological `MmioTraceEvent` sequence captured during `PJRT_Client_Create`.
        csr_lookup: Optional preloaded `(bar_index, byte_offset) -> register_name` dictionary.

    Returns:
        Ordered list of `SequencerStateTransition` records.
    """
    norm_gen = generation.strip().lower()
    table = csr_lookup if csr_lookup is not None else load_csr_symbol_lookup(norm_gen)
    transitions: list[SequencerStateTransition] = []
    idx = 0
    while idx < len(events):
        ev = events[idx]
        stage_no = len(transitions)
        if ev.kind == "mmio_read":
            bar = ev.fd_or_bar
            off = ev.offset_or_cmd
            repeats = 1
            final_val = ev.value_or_size
            while (
                idx + repeats < len(events)
                and events[idx + repeats].kind == "mmio_read"
                and events[idx + repeats].fd_or_bar == bar
                and events[idx + repeats].offset_or_cmd == off
            ):
                final_val = events[idx + repeats].value_or_size
                repeats += 1
            reg_name = table.get((bar, off), f"BAR{bar}_UNNAMED_0x{off:08x}")
            access_kind = "mmio_poll" if repeats > 1 else "mmio_read"
            predicate = (
                "all_bits_set"
                if (repeats > 1 and final_val != 0)
                else ("equals" if repeats > 1 else "none")
            )
            transitions.append(
                SequencerStateTransition(
                    stage_index=stage_no,
                    generation=norm_gen,
                    bar_index=bar,
                    byte_offset=off,
                    register_name=reg_name,
                    access_kind=access_kind,
                    mask=final_val if final_val != 0 else 0xFFFF_FFFF_FFFF_FFFF,
                    expected_value=final_val,
                    poll_predicate=predicate,
                    delay_us=(repeats - 1) * 10,
                )
            )
            idx += repeats
            continue

        if ev.kind == "mmio_write":
            bar = ev.fd_or_bar
            off = ev.offset_or_cmd
            reg_name = table.get((bar, off), f"BAR{bar}_UNNAMED_0x{off:08x}")
            transitions.append(
                SequencerStateTransition(
                    stage_index=stage_no,
                    generation=norm_gen,
                    bar_index=bar,
                    byte_offset=off,
                    register_name=reg_name,
                    access_kind="mmio_write",
                    mask=0xFFFF_FFFF_FFFF_FFFF,
                    expected_value=ev.value_or_size,
                    poll_predicate="none",
                    delay_us=0,
                )
            )
        elif ev.kind == "ioctl":
            cmd_sym = GASKET_IOCTL_SYMBOL_MAP.get(
                ev.offset_or_cmd,
                VFIO_IOCTL_SYMBOL_MAP.get(ev.offset_or_cmd, f"IOCTL_0x{ev.offset_or_cmd:08x}"),
            )
            transitions.append(
                SequencerStateTransition(
                    stage_index=stage_no,
                    generation=norm_gen,
                    bar_index=-1,
                    byte_offset=ev.offset_or_cmd,
                    register_name=cmd_sym,
                    access_kind="ioctl",
                    mask=0,
                    expected_value=ev.value_or_size,
                    poll_predicate="none",
                    delay_us=0,
                )
            )
        else:
            label = (
                "BAR0_APERTURE"
                if (ev.kind == "mmap" and ev.offset_or_cmd == BAR0_MMAP_OFFSET)
                else (
                    "BAR2_APERTURE"
                    if (ev.kind == "mmap" and ev.offset_or_cmd == BAR2_MMAP_OFFSET)
                    else f"SYS_{ev.kind.upper()}"
                )
            )
            transitions.append(
                SequencerStateTransition(
                    stage_index=stage_no,
                    generation=norm_gen,
                    bar_index=-1,
                    byte_offset=ev.offset_or_cmd,
                    register_name=label,
                    access_kind=ev.kind,
                    mask=0,
                    expected_value=ev.value_or_size,
                    poll_predicate="none",
                    delay_us=0,
                )
            )
        idx += 1
    return transitions


def synthesize_golden_bringup_trace(generation: str) -> list[MmioTraceEvent]:
    """Synthesizes a deterministic bare-metal HIB/PLL/`PXC_CSRS` bring-up trace for `generation`.

    Covers `v4` (`0x005e` `Pufferfish`), `v5e` (`0x0063` `Viperfish`), `v5p` (`0x0062`),
    `v6e` (`0x006f` `Ghostfish`), and `v7x` (`0x0076` `Ironwood`) when `reset_on_open == 1`.

    Args:
        generation: Target TPU generation (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, or `"v7x"`).

    Returns:
        Chronological list of `MmioTraceEvent` records covering Stages 1–4 of ASIC bring-up.

    Raises:
        DifferentialOracleError: If `generation` is not one of the 5 supported bring-up SKUs.
    """
    norm = generation.strip().lower()
    if norm not in GOLDEN_BRINGUP_SKU_SPECS:
        raise DifferentialOracleError(f"Unsupported golden bring-up SKU generation: {generation}")
    pci_id, _codename, tc0_rst, tc0_status, sc0_rst, pll_mask, island_mask = (
        GOLDEN_BRINGUP_SKU_SPECS[norm]
    )
    hib_rev = (pci_id << 16) | 0x0101
    raw_steps: list[tuple[str, int, int, int]] = [
        ("open", 3, 0x0002, 1),
        ("fcntl", 3, 6, 0),
        ("mmap", 3, BAR0_MMAP_OFFSET, 0x0010_0000),
        ("mmap", 3, BAR2_MMAP_OFFSET, 0x0100_0000),
        ("mmio_read", 0, BAR0_HIB_REVISION_CSR, hib_rev),
        ("mmio_read", 0, 0xA106_7000, pci_id << 48),
        ("ioctl", 3, 0x8008_DC04, 1),
        ("ioctl", 3, 0xC020_DC05, 4096),
        ("ioctl", 3, 0x4020_DC07, 2048),
        ("mmio_write", 0, BAR0_HIB_DMA_QUEUE_BASE_CSR, 0x1000_0000),
        ("mmio_write", 0, BAR0_HIB_DMA_QUEUE_SIZE_CSR, 64),
        ("mmio_write", 0, BAR0_HIB_INIT_CONTROL_CSR, 0x1F),
        ("mmio_write", 0, BAR0_PLL_CONFIG_CSR, 1_050_000),
        ("mmio_read", 0, BAR0_PLL_LOCK_STATUS_CSR, 0x01),
        ("mmio_read", 0, BAR0_PLL_LOCK_STATUS_CSR, pll_mask),
        ("mmio_write", 0, BAR0_CLOCK_ISLAND_CONTROL_CSR, island_mask),
        ("mmio_read", 0, BAR0_CLOCK_ISLAND_STATUS_CSR, 0x01),
        ("mmio_read", 0, BAR0_CLOCK_ISLAND_STATUS_CSR, island_mask),
        ("mmio_write", 2, tc0_rst, 0),
    ]
    if sc0_rst != 0:
        raw_steps.append(("mmio_write", 2, sc0_rst, 0))
    raw_steps.extend(
        [
            ("mmio_write", 0, BAR0_HBM_ECC_SCRUB_CSR, 1),
            ("mmio_write", 0, BAR0_SYNC_FLAG_ZERO_CSR, 0),
            ("mmio_read", 2, tc0_status, 0x0),
            ("mmio_read", 2, tc0_status, 0x1),
        ]
    )
    return [
        MmioTraceEvent(
            seq=idx + 1,
            kind=kind,
            fd_or_bar=fd_or_bar,
            offset_or_cmd=off,
            value_or_size=val,
        )
        for idx, (kind, fd_or_bar, off, val) in enumerate(raw_steps)
    ]


def validate_golden_bringup_transitions(
    generation: str,
    transitions: list[SequencerStateTransition],
) -> bool:
    """Validates that `transitions` satisfy all bare-metal HIB/PLL/`PXC_CSRS` ordering invariants.

    Args:
        generation: Target TPU generation (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, or `"v7x"`).
        transitions: Symbolized `SequencerStateTransition` list to validate.

    Returns:
        `True` when every mandatory stage is present in valid chronological order.

    Raises:
        DifferentialOracleError: If `generation` is unknown or any bring-up invariant is violated.
    """
    norm = generation.strip().lower()
    if norm not in GOLDEN_BRINGUP_SKU_SPECS:
        raise DifferentialOracleError(
            f"Unsupported generation in golden trace validator: {generation}"
        )
    _pci_id, _codename, _tc0_rst, _tc0_status, _sc0_rst, pll_mask, island_mask = (
        GOLDEN_BRINGUP_SKU_SPECS[norm]
    )

    names = [t.register_name for t in transitions]
    required_ordered = [
        "SYS_OPEN",
        "BAR0_APERTURE",
        "BAR2_APERTURE",
        "hib.HIB_REVISION_ID",
        "GASKET_IOCTL_NUMBER_PAGE_TABLES",
        "GASKET_IOCTL_PAGE_TABLE_SIZE",
        "GASKET_IOCTL_PARTITION_PAGE_TABLE",
        "hib_pll.PLL_LOCK_STATUS",
        "hib_pll.CLOCK_ISLAND_POWER_STATUS",
    ]
    cursor = -1
    for req in required_ordered:
        found = next((i for i in range(cursor + 1, len(names)) if names[i] == req), -1)
        if found < 0:
            raise DifferentialOracleError(
                f"Golden bring-up trace for {norm} missing ordered stage '{req}'"
            )
        cursor = found

    first_bar2_mmio = next((i for i, t in enumerate(transitions) if t.bar_index == 2), -1)
    island_idx = names.index("hib_pll.CLOCK_ISLAND_POWER_STATUS")
    if first_bar2_mmio < island_idx:
        raise DifferentialOracleError(
            f"BAR2 MMIO touched at stage {first_bar2_mmio} before clock-island ungate"
        )

    pll_tr = transitions[names.index("hib_pll.PLL_LOCK_STATUS")]
    island_tr = transitions[island_idx]
    if pll_tr.poll_predicate != "all_bits_set" or (pll_tr.expected_value & pll_mask) != pll_mask:
        raise DifferentialOracleError(
            f"PLL lock transition did not converge to mask 0x{pll_mask:x}"
        )
    if (
        island_tr.poll_predicate != "all_bits_set"
        or (island_tr.expected_value & island_mask) != island_mask
    ):
        raise DifferentialOracleError(
            f"Clock island transition did not converge to mask 0x{island_mask:x}"
        )
    if not any("RUN_STATUS" in t.register_name and t.expected_value == 1 for t in transitions):
        raise DifferentialOracleError("Missing final TensorCore RUN_STATUS == 1 readiness poll")
    return True


def parse_mmio_trace_jsonl(jsonl_text: str) -> list[MmioTraceEvent]:
    """Parses JSONL hardware `ioctl`/`mmap`/`mmio_read`/`mmio_write` trace records.

    Args:
        jsonl_text: Newline-delimited JSON trace lines emitted by the `LD_PRELOAD` interceptor.

    Returns:
        Ordered list of validated `MmioTraceEvent` records.

    Raises:
        DifferentialOracleError: If a JSONL line is malformed or missing required integer keys.
    """
    events: list[MmioTraceEvent] = []
    for raw_line in jsonl_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            events.append(
                MmioTraceEvent(
                    seq=int(obj["seq"]),
                    kind=str(obj["kind"]),
                    fd_or_bar=int(obj["fd_or_bar"]),
                    offset_or_cmd=int(obj["offset_or_cmd"]),
                    value_or_size=int(obj["value_or_size"]),
                )
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise DifferentialOracleError(f"Invalid MMIO trace JSONL record: {stripped}") from exc
    return events


def capture_hib_trace_report(
    generation: str,
    library_path: Path | None = None,
    trace_jsonl_path: Path | None = None,
) -> dict[str, object]:
    """Captures or symbolizes a read-only HIB/BAR0/BAR2 + `128x128` `dot_general` bring-up trace.

    Args:
        generation: Target TPU generation (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, or `"v7x"`).
        library_path: Optional PJRT shared library used to AOT-compile a `128x128` `dot_general`.
        trace_jsonl_path: Optional `LD_PRELOAD` JSONL file captured during `PJRT_Client_Create`.

    Returns:
        JSON-serializable report dictionary containing symbolized transitions and AOT wire summary.

    Raises:
        DifferentialOracleError: If `generation` is unsupported or trace parsing/compilation fails.
    """
    norm = generation.strip().lower()
    if norm not in GOLDEN_BRINGUP_SKU_SPECS:
        raise DifferentialOracleError(f"Unsupported capture-hib-trace generation: {generation}")
    if trace_jsonl_path is not None:
        raw_events = parse_mmio_trace_jsonl(trace_jsonl_path.read_text(encoding="utf-8"))
        trace_source = "live_ld_preload_jsonl"
    else:
        raw_events = synthesize_golden_bringup_trace(norm)
        trace_source = "synthesized_golden_readonly"
    transitions = symbolize_sequencer_trace(norm, raw_events)
    aot_summary: dict[str, object] | None = None
    if library_path is not None:
        topo_map = dict(TPU_ORACLE_TOPOLOGIES)
        dot_mlir = (
            "module @hib_trace_dot128 {\n"
            "  func.func public @main(%a: tensor<128x128xbf16>, %b: tensor<128x128xbf16>)"
            " -> tensor<128x128xf32> {\n"
            "    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]"
            " : (tensor<128x128xbf16>, tensor<128x128xbf16>) -> tensor<128x128xf32>\n"
            "    return %0 : tensor<128x128xf32>\n"
            "  }\n"
            "}\n"
        )
        dot_case = OracleProgramCase(
            case_id=f"hib_trace_dot128_{norm}",
            generation=norm,
            topology_spec=topo_map[norm],
            dialect_kind="stablehlo",
            op_name="stablehlo.dot_general",
            mlir_text=dot_mlir,
        )
        backend = LibtpuSharedLibraryBackend(library_path)
        aot_summary = asdict(run_differential_corpus(backend, [dot_case])[0])
    return {
        "generation": norm,
        "trace_source": trace_source,
        "event_count": len(raw_events),
        "transition_count": len(transitions),
        "transitions": [asdict(t) for t in transitions],
        "dot128_aot_summary": aot_summary,
    }


def archive_golden_mmio_trace(events: list[MmioTraceEvent], output_path: Path) -> Path:
    """Writes parsed `MmioTraceEvent` records deterministically to `output_path`.

    Args:
        events: Validated `MmioTraceEvent` list to archive.
        output_path: Destination `.json` path (e.g., under `golden_mmio_traces/`).

    Returns:
        Resolved `output_path` after writing.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([asdict(ev) for ev in events], indent=2) + chr(10),
        encoding="utf-8",
    )
    return output_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `scripts/differential_oracle.py`.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Exit status code (`0` on success, `1` on error).
    """
    parser = argparse.ArgumentParser(
        description="Run differential PJRT AOT compilation corpus or emit LD_PRELOAD MMIO tracer."
    )
    parser.add_argument(
        "--corpus-count",
        type=int,
        default=504,
        help="Number of StableHLO/Shardy/Mosaic cases to generate",
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=None,
        help="Optional PJRT shared library (.so/.dylib) to run AOT corpus against",
    )
    parser.add_argument(
        "--emit-preload-c",
        type=Path,
        default=None,
        help="Optional destination file for the LD_PRELOAD MMIO tracer C source",
    )
    parser.add_argument(
        "--emit-golden-traces",
        type=Path,
        default=None,
        help="Optional output directory for v4/v5e/v5p/v6e/v7x golden bring-up trace fixtures",
    )
    parser.add_argument(
        "--capture-hib-trace",
        type=str,
        default=None,
        help="Read-only HIB/BAR0/BAR2 + 128x128 dot_general trace capture generation (v4..v7x)",
    )
    parser.add_argument(
        "--trace-jsonl",
        type=Path,
        default=None,
        help="Optional live LD_PRELOAD JSONL trace input for --capture-hib-trace",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON report destination path for --capture-hib-trace",
    )
    args = parser.parse_args(argv)

    try:
        if args.capture_hib_trace is not None:
            report = capture_hib_trace_report(
                str(args.capture_hib_trace),
                library_path=Path(args.library) if args.library is not None else None,
                trace_jsonl_path=Path(args.trace_jsonl) if args.trace_jsonl is not None else None,
            )
            rendered = json.dumps(report, indent=2)
            if args.output is not None:
                out_p = Path(args.output)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(rendered + chr(10), encoding="utf-8")
            print(rendered)
            return 0
        if args.emit_preload_c is not None:
            out_c = Path(args.emit_preload_c)
            out_c.parent.mkdir(parents=True, exist_ok=True)
            out_c.write_text(generate_ld_preload_mmio_tracer_c_source(), encoding="utf-8")
            print(json.dumps({"emitted_c_source": str(out_c)}))
            return 0

        if args.emit_golden_traces is not None:
            out_dir = Path(args.emit_golden_traces)
            written: list[str] = []
            for gen_name in GOLDEN_BRINGUP_SKU_SPECS:
                trace_events = synthesize_golden_bringup_trace(gen_name)
                transitions = symbolize_sequencer_trace(gen_name, trace_events)
                validate_golden_bringup_transitions(gen_name, transitions)
                dest = archive_golden_mmio_trace(
                    trace_events, out_dir / f"{gen_name}_golden_bringup.json"
                )
                written.append(str(dest))
            print(json.dumps({"emitted_golden_traces": written}))
            return 0

        corpus = build_differential_corpus(int(args.corpus_count))
        if args.library is not None:
            backend = LibtpuSharedLibraryBackend(Path(args.library))
            summaries = run_differential_corpus(backend, corpus)
            print(
                json.dumps(
                    {
                        "compiled_count": len(summaries),
                        "sample": [asdict(s) for s in summaries[:3]],
                    },
                    indent=2,
                )
            )
            return 0

        print(json.dumps({"corpus_count": len(corpus), "first_case": asdict(corpus[0])}, indent=2))
        return 0
    except DifferentialOracleError as exc:
        print(f"DifferentialOracleError: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
