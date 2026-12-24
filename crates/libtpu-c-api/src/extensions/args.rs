//! `#[repr(C)]` argument structures and layout assertions for TPU PJRT extensions (`0.0.54`).
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::pjrt_types::{
    PJRT_AbiVersion_Holder, PJRT_Buffer, PJRT_Client, PJRT_Collectives_Communicator,
    PJRT_DeviceDescription, PJRT_Error, PJRT_Event, PJRT_Executable,
    PJRT_ExecutableMetadata_Handle, PJRT_ExecuteContext, PJRT_Extension_Base,
    PJRT_Layouts_MemoryLayout, PJRT_Megascale_ClientContext, PJRT_Memory, PJRT_MemoryDescription,
    PJRT_MultiSlice_Config, PJRT_PhaseCompile_Compiler, PJRT_Program, PJRT_RawBuffer,
    PJRT_Relocatable, PJRT_TopologyDescription, PLUGIN_Profiler_ConsumeResult,
    PLUGIN_Profiler_Instance,
};

/// Trait implemented by every `#[repr(C)]` PJRT extension argument structure specifying its
/// minimum ABI-accepted `struct_size`.
pub trait ExtensionArgsStruct: Sized {
    /// Minimum valid `struct_size` in bytes accepted by extension dispatchers (`<= size_of::<Self>()`).
    const MIN_STRUCT_SIZE: usize = size_of::<Self>();
}

/// Macro implementing [`ExtensionArgsStruct`] with default `MIN_STRUCT_SIZE = size_of::<T>()` for a batch of structs.
macro_rules! impl_default_extension_args {
    ($($ty:ty),* $(,)?) => {
        $(
            impl ExtensionArgsStruct for $ty {}
        )*
    };
}

/// Argument structure for `PLUGIN_Profiler_Error_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Error_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Profiler error handle to destroy.
    pub error: *mut PJRT_Error,
}

/// Argument structure for `PLUGIN_Profiler_Error_Message` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Error_Message_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Profiler error handle.
    pub error: *const PJRT_Error,
    /// Output error message pointer.
    pub message: *const std::os::raw::c_char,
    /// Output error message byte length.
    pub message_size: usize,
}

/// Argument structure for `PLUGIN_Profiler_Error_GetCode` (`32` bytes, `MIN_STRUCT_SIZE = 28`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Error_GetCode_Args {
    /// Size of this struct (`28` or `32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Profiler error handle.
    pub error: *const PJRT_Error,
    /// Output status code.
    pub code: i32,
    /// Explicit 4-byte alignment padding.
    pub pad: i32,
}

impl ExtensionArgsStruct for PLUGIN_Profiler_Error_GetCode_Args {
    const MIN_STRUCT_SIZE: usize = 28;
}

/// Argument structure for `PLUGIN_Profiler_Create` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Create_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Options string pointer.
    pub options: *const std::os::raw::c_char,
    /// Options string byte length.
    pub options_size: usize,
    /// Output profiler handle.
    pub profiler: *mut PLUGIN_Profiler_Instance,
}

/// Argument structure for `PLUGIN_Profiler_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Profiler handle to destroy.
    pub profiler: *mut PLUGIN_Profiler_Instance,
}

/// Argument structure for `PLUGIN_Profiler_Start` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Start_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Profiler handle to start.
    pub profiler: *mut PLUGIN_Profiler_Instance,
}

/// Argument structure for `PLUGIN_Profiler_Stop` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Stop_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Profiler handle to stop.
    pub profiler: *mut PLUGIN_Profiler_Instance,
}

/// Argument structure for `PLUGIN_Profiler_CollectData` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_CollectData_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Profiler instance handle (`PLUGIN_Profiler_Instance*`).
    pub profiler: *mut PLUGIN_Profiler_Instance,
    /// Caller buffer to receive serialized `tensorflow.profiler.XSpace` bytes (or `NULL` to query size).
    pub buffer: *mut u8,
    /// Output byte count (or input/output buffer capacity).
    pub size_in_bytes: *mut usize,
}

/// Argument structure for `PLUGIN_Profiler_Consume` (`24` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Consume_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Profiler instance handle (`PLUGIN_Profiler_Instance*`).
    pub profiler: *mut PLUGIN_Profiler_Instance,
    /// Output consumed trace snapshot handle (`PLUGIN_Profiler_ConsumeResult*`).
    pub result: *mut PLUGIN_Profiler_ConsumeResult,
}

/// Argument structure for `PLUGIN_Profiler_ConsumeResult_Destroy` (`16` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_ConsumeResult_Destroy_Args {
    /// Size of this struct (`16`).
    pub struct_size: usize,
    /// Consumed trace snapshot handle to destroy (`PLUGIN_Profiler_ConsumeResult*`).
    pub result: *mut PLUGIN_Profiler_ConsumeResult,
}

/// Argument structure for `PLUGIN_Profiler_Serialize` (`40` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PLUGIN_Profiler_Serialize_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Profiler instance handle (`PLUGIN_Profiler_Instance*`).
    pub profiler: *mut PLUGIN_Profiler_Instance,
    /// Consumed trace snapshot handle (`PLUGIN_Profiler_ConsumeResult*`).
    pub result: *const PLUGIN_Profiler_ConsumeResult,
    /// Output pointer to serialized `tensorflow.profiler.XSpace` bytes.
    pub buffer: *const u8,
    /// Output byte length of `buffer`.
    pub size_in_bytes: usize,
}

/// Argument structure for `PJRT_MultiSlice_Config_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_MultiSlice_Config_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Multi-slice configuration handle to destroy (`PJRT_MultiSlice_Config*`).
    pub config: *mut PJRT_MultiSlice_Config,
}

/// Argument structure for `PJRT_MultiSlice_Config_NumSlices` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_MultiSlice_Config_NumSlices_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Multi-slice configuration handle (`const PJRT_MultiSlice_Config*`).
    pub config: *const PJRT_MultiSlice_Config,
    /// Output number of slices (`i32` / `usize`).
    pub num_slices: usize,
}

/// Argument structure for `PJRT_MultiSlice_Config_NumDevicesPerSlice` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_MultiSlice_Config_NumDevicesPerSlice_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Multi-slice configuration handle (`const PJRT_MultiSlice_Config*`).
    pub config: *const PJRT_MultiSlice_Config,
    /// Output device count per slice.
    pub num_devices_per_slice_map: usize,
    /// Output number of slices.
    pub num_slices: usize,
}

/// Argument structure for `PJRT_MultiSlice_Config_SliceId` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_MultiSlice_Config_SliceId_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Multi-slice configuration handle (`const PJRT_MultiSlice_Config*`).
    pub config: *const PJRT_MultiSlice_Config,
    /// Output local slice ID.
    pub slice_id: usize,
}

/// Argument structure for `PJRT_Collectives_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Collectives_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Collectives instance handle.
    pub collectives: *mut std::ffi::c_void,
}

/// Argument structure for `PJRT_Collectives_CreateCommunicator` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Collectives_CreateCommunicator_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Collectives or client handle.
    pub collectives: *mut std::ffi::c_void,
    /// Clique device IDs pointer.
    pub device_ids: *const i32,
    /// Number of devices in clique.
    pub num_devices: usize,
    /// Output communicator handle (`PJRT_Collectives_Communicator*`).
    pub communicator: *mut PJRT_Collectives_Communicator,
}

/// Argument structure for `PJRT_Communicator_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Communicator_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Communicator handle to destroy (`PJRT_Collectives_Communicator*`).
    pub communicator: *mut PJRT_Collectives_Communicator,
}

/// Argument structure for `PJRT_Communicator_AllGather` (`56` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Communicator_AllGather_Args {
    /// Size of this struct (`56`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Communicator handle (`PJRT_Collectives_Communicator*`).
    pub communicator: *mut PJRT_Collectives_Communicator,
    /// Send buffer handle (`PJRT_Buffer*`).
    pub send_buffer: *mut PJRT_Buffer,
    /// Receive buffer handle (`PJRT_Buffer*`).
    pub recv_buffer: *mut PJRT_Buffer,
    /// Element count.
    pub count: usize,
    /// Output completion event (`PJRT_Event*`).
    pub event: *mut PJRT_Event,
}

/// Argument structure for `PJRT_Communicator_CollectivePermute` and `AllToAll` (`64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Communicator_CollectivePermute_Args {
    /// Size of this struct (`64`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Communicator handle (`PJRT_Collectives_Communicator*`).
    pub communicator: *mut PJRT_Collectives_Communicator,
    /// Send buffer handle (`PJRT_Buffer*`).
    pub send_buffer: *mut PJRT_Buffer,
    /// Receive buffer handle (`PJRT_Buffer*`).
    pub recv_buffer: *mut PJRT_Buffer,
    /// Target ranks pointer (`[src_rank, dst_rank, ...]` or target rank per rank).
    pub target_ranks: *const i32,
    /// Number of target rank entries or elements.
    pub count: usize,
    /// Output completion event (`PJRT_Event*`).
    pub event: *mut PJRT_Event,
}

/// Argument structure for `PJRT_Communicator_ToString` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Communicator_ToString_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Communicator handle (`const PJRT_Collectives_Communicator*`).
    pub communicator: *const PJRT_Collectives_Communicator,
    /// Output string pointer.
    pub str_out: *const std::os::raw::c_char,
    /// Output string byte length.
    pub str_size: usize,
}

/// Argument structure for `PJRT_Client_RuntimeAbiVersion` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Client_RuntimeAbiVersion_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client handle (`const PJRT_Client*`).
    pub client: *const PJRT_Client,
    /// Output runtime ABI version handle (`PJRT_AbiVersion_Holder*`).
    pub abi_version: *mut PJRT_AbiVersion_Holder,
}

/// Argument structure for `PJRT_Executable_GetAbiVersion` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Executable_GetAbiVersion_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`const PJRT_Executable*`).
    pub executable: *const PJRT_Executable,
    /// Output executable ABI version handle (`PJRT_AbiVersion_Holder*`).
    pub abi_version: *mut PJRT_AbiVersion_Holder,
}

/// Backward-compatible alias for `PJRT_AbiVersion_Get_Args` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_AbiVersion_Get_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client or executable handle.
    pub handle: *const std::ffi::c_void,
    /// Output ABI version handle (`PJRT_AbiVersion_Holder*`).
    pub abi_version_out: *mut PJRT_AbiVersion_Holder,
}

/// Argument structure for `PJRT_RuntimeAbiVersion_Destroy` and `PJRT_ExecutableAbiVersion_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_AbiVersion_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// ABI version handle to destroy (`PJRT_AbiVersion_Holder*`).
    pub abi_version: *mut PJRT_AbiVersion_Holder,
}

/// Argument structure for `PJRT_RuntimeAbiVersion_IsCompatibleWith*` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_AbiVersion_IsCompatible_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Runtime ABI version handle (`const PJRT_AbiVersion_Holder*`).
    pub abi_version: *const PJRT_AbiVersion_Holder,
    /// Other runtime or executable ABI version handle (`const PJRT_AbiVersion_Holder*`).
    pub other_abi_version: *const PJRT_AbiVersion_Holder,
    /// Output compatibility boolean flag (`0` = incompatible, `1` = compatible).
    pub is_compatible_out: usize,
}

/// Argument structure for `PJRT_RuntimeAbiVersion_PlatformId` and `PJRT_ExecutableAbiVersion_PlatformId` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_AbiVersion_PlatformId_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// ABI version handle (`const PJRT_AbiVersion_Holder*`).
    pub abi_version: *const PJRT_AbiVersion_Holder,
    /// Output 64-bit platform ID.
    pub platform_id_out: u64,
}

/// Argument structure for `PJRT_RuntimeAbiVersion_FromProto` and `PJRT_ExecutableAbiVersion_FromProto` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_AbiVersion_FromProto_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Serialized proto bytes pointer.
    pub serialized_proto: *const std::os::raw::c_char,
    /// Serialized proto byte length.
    pub serialized_proto_size: usize,
    /// Output ABI version handle (`PJRT_AbiVersion_Holder*`).
    pub abi_version_out: *mut PJRT_AbiVersion_Holder,
}

/// Argument structure for `PJRT_Megascale_*` 24-byte lifecycle operations (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_Handle_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Megascale context or config handle.
    pub handle: *mut PJRT_Megascale_ClientContext,
}

/// Argument structure for `PJRT_Megascale_*` 32-byte query/create operations (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_Query_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input Megascale or executable handle.
    pub handle: *const std::ffi::c_void,
    /// Output value, count, or created handle.
    pub out_value: usize,
}

/// Argument structure for `PJRT_Megascale_*` 40-byte config/metrics operations (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_Data_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input Megascale or executable handle.
    pub handle: *mut std::ffi::c_void,
    /// Output or input payload pointer.
    pub out_first: *const u8,
    /// Output or input byte length.
    pub out_second: usize,
}

/// Dedicated argument structure for `PJRT_TpuExecutable_RunHloCostAnalysis` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuExecutable_RunHloCostAnalysis_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`const PJRT_Executable*`).
    pub executable: *const PJRT_Executable,
    /// Output number of cost properties.
    pub num_properties_out: usize,
}

/// Dedicated argument structure for `PJRT_TpuExecutable_SetTpuCompilationEnv` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuExecutable_SetTpuCompilationEnv_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`PJRT_Executable*`).
    pub executable: *mut PJRT_Executable,
    /// Serialized `TpuCompilationEnvironmentProto` bytes pointer.
    pub serialized_env: *const u8,
    /// Byte length of `serialized_env` (on input) and total overrides count (on output).
    pub serialized_env_size: usize,
}

/// Argument structure for `PJRT_TpuExecutable_*` 48-byte serialized proto queries (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuExecutable_ProtoQuery_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`const PJRT_Executable*`).
    pub executable: *const PJRT_Executable,
    /// Output serialized bytes pointer.
    pub serialized_bytes: *const std::os::raw::c_char,
    /// Output serialized byte length.
    pub serialized_bytes_size: usize,
    /// Output artifact holder handle (`PJRT_ExecutableMetadata_Handle*`).
    pub holder: *mut PJRT_ExecutableMetadata_Handle,
}

/// Argument structure for `PJRT_TpuExecutable_IsPredeterminedError` and `IsCancellationPlaceholderError` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuExecutable_ErrorCheck_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Error*` handle to inspect.
    pub error: *const PJRT_Error,
    /// Output boolean result (`0` or `1`).
    pub is_matched: usize,
}

/// Argument structure for `PJRT_TpuTopology_*` 32-byte scalar queries (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ScalarQuery_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output count, ID, or boolean flag.
    pub out_value: usize,
}

/// Argument structure for `PJRT_TpuTopology_*` 40-byte coordinate/bounds queries (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_BoundsQuery_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output pointer to `int32_t[3]` coordinate bounds array (or null).
    pub coords_out: *mut i32,
    /// Output coordinate dimension count (`3`).
    pub num_coords: usize,
}

/// Argument structure for `PJRT_TpuTopology_*` 48-byte mapping/subslice queries (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_MappingQuery_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Input ID or subslice dimension word.
    pub param0: usize,
    /// Output topology handle or primary coordinate word.
    pub out_first: *mut PJRT_TopologyDescription,
    /// Output secondary word.
    pub out_second: usize,
}

/// Binary slice configuration record returned by `PJRT_TpuTopology_GetSliceConfig` and `GetSliceConfigs` (`56` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_SliceConfig {
    /// Pointer to slice configuration name UTF-8 bytes (e.g., `"2x2x1"`).
    pub name: *const std::os::raw::c_char,
    /// Byte length of `name`.
    pub name_len: usize,
    /// Mesh dimensions along up to 4 axes (`[x, y, z, w]`).
    pub dimensions: [i32; 4],
    /// Torus wrap-around flags along up to 4 axes.
    pub wraps: [bool; 4],
    /// Number of active dimensions (`2` or `3`).
    pub num_dimensions: usize,
    /// Whether twisted torus routing is enabled.
    pub twist: bool,
    /// Trailing 7-byte alignment padding (`56` bytes total).
    pub pad: [u8; 7],
}

/// Argument structure for `PJRT_TpuTopology_ComputeSubsliceForDevices` (`64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ComputeSubsliceForDevices_Args {
    /// Size of this struct (`64`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Topology description handle (`const PJRT_TopologyDescription*`).
    pub topology: *const PJRT_TopologyDescription,
    /// Subslice dimension bounds array pointer (`const int32_t*`).
    pub subslice_dims: *const i32,
    /// Number of subslice dimensions.
    pub num_subslice_dims: usize,
    /// Device ID array pointer (`const int32_t*`).
    pub device_ids: *const i32,
    /// Number of devices in `device_ids`.
    pub num_devices: usize,
    /// Output subslice origin coordinates array pointer (`int32_t*`).
    pub subslice_origin_out: *mut i32,
}

/// Argument structure for `PJRT_Callback_InvokeCallback` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Callback_Invoke_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client handle (`PJRT_Client*`).
    pub client: *mut PJRT_Client,
    /// Callback type identifier.
    pub callback_type: usize,
    /// Callback payload pointer.
    pub payload: *mut std::ffi::c_void,
}

/// Argument structure for `PJRT_PhaseCompile_GetCompiler` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_PhaseCompile_GetCompiler_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input topology or client handle.
    pub client: *mut PJRT_Client,
    /// Output phase compiler handle (`PJRT_PhaseCompile_Compiler*`).
    pub compiler_out: *mut PJRT_PhaseCompile_Compiler,
}

/// Argument structure for `PJRT_PhaseCompile_DestroyCompiler` and `CBuffersDestroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_PhaseCompile_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Phase compiler or C buffer handle to destroy.
    pub handle: *mut std::ffi::c_void,
}

/// Argument structure for `PJRT_Relocatable_Destroy` (`24` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Relocatable_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Relocatable handle to destroy (`PJRT_Relocatable*`).
    pub relocatable: *mut PJRT_Relocatable,
}

/// Argument structure for `PJRT_Relocatable_Name`, `BuildId`, and `CallBackendConfig` (`40` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Relocatable_StringQuery_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Relocatable handle (`const PJRT_Relocatable*`).
    pub relocatable: *const PJRT_Relocatable,
    /// Output UTF-8 / byte pointer.
    pub value_ptr: *const std::os::raw::c_char,
    /// Output byte length.
    pub value_size: usize,
}

/// Argument structure for `PJRT_Relocatable_HasSideEffects` (`32` bytes, `min_struct_size = 25`, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Relocatable_HasSideEffects_Args {
    /// Size of this struct (`25` or `32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Relocatable handle (`const PJRT_Relocatable*`).
    pub relocatable: *const PJRT_Relocatable,
    /// Output boolean flag (`true` if module has side effects).
    pub has_side_effects: bool,
    /// Alignment padding (`7` bytes).
    pub pad: [u8; 7],
}

impl ExtensionArgsStruct for PJRT_Relocatable_HasSideEffects_Args {
    const MIN_STRUCT_SIZE: usize = 25;
}

/// Argument structure for `PJRT_Relocatable_Serialize` (`56` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Relocatable_Serialize_Args {
    /// Size of this struct (`56`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Relocatable handle (`const PJRT_Relocatable*`).
    pub relocatable: *const PJRT_Relocatable,
    /// Output serialized bytes pointer.
    pub serialized_bytes: *const std::os::raw::c_char,
    /// Output serialized byte length.
    pub serialized_bytes_size: usize,
    /// Output opaque serialized relocatable backing handle.
    pub serialized_relocatable: *mut std::ffi::c_void,
    /// Output deleter callback for `serialized_relocatable`.
    pub serialized_relocatable_deleter: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
}

/// Argument structure for `PJRT_Relocatable_ParameterElementTypes` and `OutputElementTypes` (`40` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Relocatable_ElementTypes_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Relocatable handle (`const PJRT_Relocatable*`).
    pub relocatable: *const PJRT_Relocatable,
    /// Output array of `PJRT_Buffer_Type` (`const int32_t*`).
    pub element_types: *const i32,
    /// Output number of types.
    pub num_types: usize,
}

/// Argument structure for `PJRT_Relocatable_ParameterDimensions` and `OutputDimensions` (`48` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Relocatable_Dimensions_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Relocatable handle (`const PJRT_Relocatable*`).
    pub relocatable: *const PJRT_Relocatable,
    /// Output number of parameter or output shapes.
    pub num_items: usize,
    /// Output flattened dimensions array (`const int64_t*`).
    pub dims: *const i64,
    /// Output per-item rank array (`const size_t*`).
    pub dim_sizes: *const usize,
}

/// Argument structure for `PJRT_Relocatable_ParameterLayouts` and `OutputLayouts` (`40` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Relocatable_Layouts_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Relocatable handle (`const PJRT_Relocatable*`).
    pub relocatable: *const PJRT_Relocatable,
    /// Output number of layouts.
    pub num_layouts: usize,
    /// Output array of `PJRT_Layouts_MemoryLayout*`.
    pub layouts: *const *mut PJRT_Layouts_MemoryLayout,
}

/// Argument structure for `PJRT_Relocatable_ParameterOutputAliases` (`40` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Relocatable_ParameterOutputAliases_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Relocatable handle (`const PJRT_Relocatable*`).
    pub relocatable: *const PJRT_Relocatable,
    /// Output number of parameters.
    pub num_parameters: usize,
    /// Output alias indices (`const int64_t*`, `-1` when unaliased).
    pub parameter_output_aliases: *const i64,
}

/// Argument structure for `PJRT_PhaseCompile_CompileToRelocatable` (`88` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_PhaseCompile_CompileToRelocatable_Args {
    /// Size of this struct (`88`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Phase compiler handle (`const PJRT_PhaseCompile_Compiler*`).
    pub phase_compiler: *const PJRT_PhaseCompile_Compiler,
    /// Optional `PJRT_Client*`.
    pub client: *mut PJRT_Client,
    /// Input `const PJRT_Program*`.
    pub program: *const PJRT_Program,
    /// Serialized compile options pointer.
    pub compile_options: *const std::os::raw::c_char,
    /// Serialized compile options byte length.
    pub compile_options_size: usize,
    /// Input topology (`const PJRT_TopologyDescription*`).
    pub topology: *const PJRT_TopologyDescription,
    /// Output array of `PJRT_Relocatable*` handles.
    pub relocatables: *const *mut PJRT_Relocatable,
    /// Output number of produced relocatable modules.
    pub num_relocatables: usize,
    /// Output backing buffer handle to free via `C_Buffers_Destroy`.
    pub relocatables_buffer: *mut std::ffi::c_void,
}

/// Argument structure for `PJRT_PhaseCompile_DeserializeRelocatable` (`48` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_PhaseCompile_DeserializeRelocatable_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Phase compiler handle (`const PJRT_PhaseCompile_Compiler*`).
    pub phase_compiler: *const PJRT_PhaseCompile_Compiler,
    /// Serialized relocatable bytes pointer.
    pub serialized_relocatable: *const std::os::raw::c_char,
    /// Serialized relocatable byte length.
    pub serialized_relocatable_size: usize,
    /// Output deserialized `PJRT_Relocatable*`.
    pub relocatable: *mut PJRT_Relocatable,
}

/// Argument structure for `PJRT_PhaseCompile_LinkRelocatables` (`80` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_PhaseCompile_LinkRelocatables_Args {
    /// Size of this struct (`80`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Phase compiler handle (`const PJRT_PhaseCompile_Compiler*`).
    pub phase_compiler: *const PJRT_PhaseCompile_Compiler,
    /// Input array of `PJRT_Relocatable*` handles.
    pub relocatables: *const *mut PJRT_Relocatable,
    /// Number of input relocatables.
    pub num_relocatables: usize,
    /// Input `const PJRT_Program*` entry wrapper (optional).
    pub program: *const PJRT_Program,
    /// Serialized compile options pointer.
    pub compile_options: *const std::os::raw::c_char,
    /// Serialized compile options byte length.
    pub compile_options_size: usize,
    /// Input topology (`const PJRT_TopologyDescription*`).
    pub topology: *const PJRT_TopologyDescription,
    /// Output linked `PJRT_Executable*`.
    pub executable: *mut PJRT_Executable,
}

/// Optional cross-host serialized descriptor callback (`void (*)(const char*, size_t, void*)`).
pub type PjrtCrossHostDescriptorCallbackFn =
    unsafe extern "C" fn(*const std::os::raw::c_char, usize, *mut std::ffi::c_void);

/// Argument structure for `PJRT_CrossHostTransfers_*` (`56` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_CrossHostTransfers_Args {
    /// Size of this struct (`56`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client handle (`PJRT_Client*`).
    pub client: *mut PJRT_Client,
    /// Array of `PJRT_Buffer*` handles (`*const *mut PJRT_Buffer`).
    pub buffers: *const *mut PJRT_Buffer,
    /// Number of buffers in `buffers`.
    pub num_buffers: usize,
    /// Transfer key / tag (`usize`).
    pub transfer_key: usize,
    /// Output completion event (`PJRT_Event*`).
    pub out_event: *mut PJRT_Event,
}

/// Argument structure for `PJRT_ExecutableMetadata_Get` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Metadata_Get_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`const PJRT_Executable*`).
    pub executable: *const PJRT_Executable,
    /// Output metadata handle (`PJRT_ExecutableMetadata_Handle*`).
    pub metadata_out: *mut PJRT_ExecutableMetadata_Handle,
}

/// Argument structure for `PJRT_ExecutableMetadata_Destroy` and `PJRT_MemoryDescriptions_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Metadata_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Metadata handle to destroy (`PJRT_ExecutableMetadata_Handle*`).
    pub metadata: *mut PJRT_ExecutableMetadata_Handle,
}

/// Argument structure for `PJRT_Layouts_PJRT_Executable_GetOutputLayouts` and `GetParameterLayouts` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Layouts_PJRT_Executable_Layouts_Args {
    /// Size of this struct (`40`, or legacy `32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`PJRT_Executable*`).
    pub executable: *mut PJRT_Executable,
    /// Output number of layouts (`num_outputs` or `num_parameters`).
    pub num_layouts: usize,
    /// Output pointer to array of `PJRT_Layouts_MemoryLayout*` handles (written when `struct_size >= 40`).
    pub layouts: *const *mut PJRT_Layouts_MemoryLayout,
}

impl ExtensionArgsStruct for PJRT_Layouts_PJRT_Executable_Layouts_Args {
    const MIN_STRUCT_SIZE: usize = 32;
}

/// Argument structure for `PJRT_RawBuffer_*` 32-byte queries (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_RawBuffer_Query_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input `PJRT_RawBuffer*` (or `PJRT_Buffer*` for `CreateRawAliasOfBuffer`).
    pub buffer: *mut std::ffi::c_void,
    /// Output raw buffer handle, pointer, size, or memory space.
    pub out_value: usize,
}

/// Argument structure for `PJRT_RawBuffer_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_RawBuffer_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Raw buffer handle to destroy (`PJRT_RawBuffer*`).
    pub raw_buffer: *mut PJRT_RawBuffer,
}

/// Argument structure for `PJRT_Layouts_MemoryLayout_Destroy` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Layouts_MemoryLayout_Destroy_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Memory layout handle to destroy (`PJRT_Layouts_MemoryLayout*`).
    pub layout: *mut PJRT_Layouts_MemoryLayout,
}

/// Argument structure for `PJRT_Layouts_MemoryLayout_Serialize` (`56` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Layouts_MemoryLayout_Serialize_Args {
    /// Size of this struct (`56`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Memory layout handle to serialize (`const PJRT_Layouts_MemoryLayout*`).
    pub layout: *const PJRT_Layouts_MemoryLayout,
    /// Output pointer to serialized layout bytes.
    pub serialized_bytes: *const std::os::raw::c_char,
    /// Output byte length of serialized layout.
    pub serialized_bytes_size: usize,
    /// Output opaque serialized layout backing handle.
    pub serialized_layout: *mut std::ffi::c_void,
    /// Output deleter callback for `serialized_layout`.
    pub serialized_layout_deleter: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
}

/// Argument structure for `PJRT_Layouts_PJRT_Client_GetDefaultLayout` (`56` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args {
    /// Size of this struct (`56`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client handle (`PJRT_Client*`).
    pub client: *mut PJRT_Client,
    /// Element type (`PJRT_Buffer_Type`).
    pub elem_type: i32,
    /// Explicit 4-byte alignment padding.
    pub pad: i32,
    /// Dimension array pointer.
    pub dims: *const i64,
    /// Number of dimensions.
    pub num_dims: usize,
    /// Output default memory layout handle (`PJRT_Layouts_MemoryLayout*`).
    pub layout: *mut PJRT_Layouts_MemoryLayout,
}

/// Argument structure for `PJRT_Layouts_PJRT_Buffer_MemoryLayout` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Buffer handle (`PJRT_Buffer*`).
    pub buffer: *mut PJRT_Buffer,
    /// Output memory layout handle (`PJRT_Layouts_MemoryLayout*`).
    pub layout: *mut PJRT_Layouts_MemoryLayout,
}

/// Argument structure for `PJRT_Shardings_PJRT_Executable_ParameterShardings` and `OutputShardings` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Shardings_PJRT_Executable_Shardings_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`PJRT_Executable*`).
    pub executable: *mut PJRT_Executable,
    /// Number of parameters or outputs.
    pub num_items: usize,
    /// Output array of serialized `xla.OpSharding` byte pointers.
    pub shardings: *const *const std::os::raw::c_char,
    /// Output array of serialized `xla.OpSharding` byte lengths.
    pub sharding_sizes: *const usize,
}

/// `#[repr(C)]` `PhaseCompile`, `Triton`, `XLA_FFI`, and `TpuTopology` extension `*_Args`.
///
mod ffi_topology_xla_args;
pub use self::ffi_topology_xla_args::*;
/// `#[repr(C)]` `MegaScale`, `RawBuffer`, and all 18 `PJRT_Extension_Base` vtable structs.
///
mod megascale_rawbuffer_vtable_args;
pub use self::megascale_rawbuffer_vtable_args::*;
