//! `#[repr(C)]` `MegaScale`, `RawBuffer`, and all 18 `PJRT_Extension_Base` vtable structs.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_CreateClientContext` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_CreateClientContextFromPjRtClient_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input `PJRT_Client*` handle.
    pub client: *mut PJRT_Client,
    /// Output `PJRT_Megascale_ClientContext*` handle.
    pub context_out: *mut PJRT_Megascale_ClientContext,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_CreateDefaultClientContext` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_CreateDefaultClientContext_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Optional configuration flags.
    pub flags: usize,
    /// Output `PJRT_Megascale_ClientContext*` handle.
    pub context_out: *mut PJRT_Megascale_ClientContext,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_DeleteClientContext` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_DeleteClientContext_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle to delete.
    pub context: *mut PJRT_Megascale_ClientContext,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_InitializeClientContext` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_InitializeClientContext_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output initialization status (`1 = initialized`).
    pub status_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_UnblockPendingWork` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_UnblockPendingWork_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_CreateAotConfig` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_CreateAoTMegascaleConfig_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Optional `const PJRT_TopologyDescription*` handle (or null for default config).
    pub topology: *const PJRT_TopologyDescription,
    /// Output `PJRT_MultiSlice_Config*` handle.
    pub config_out: *mut PJRT_MultiSlice_Config,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_CreateMultiSliceConfig` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_CreateMultiSliceConfig_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Optional `const PJRT_TopologyDescription*` handle (or null for default config).
    pub topology: *const PJRT_TopologyDescription,
    /// Output `PJRT_MultiSlice_Config*` handle.
    pub config_out: *mut PJRT_MultiSlice_Config,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_DeleteMultiSliceConfig` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_DeleteMultiSliceConfig_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_MultiSlice_Config*` handle to delete.
    pub config: *mut PJRT_MultiSlice_Config,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_ConfigNumSlices` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_ConfigNumSlices_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `const PJRT_MultiSlice_Config*` handle.
    pub config: *const PJRT_MultiSlice_Config,
    /// Output slice count.
    pub num_slices: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_ConfigNumDevicesPerSlice` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_ConfigNumDevicesPerSlice_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `const PJRT_MultiSlice_Config*` handle.
    pub config: *const PJRT_MultiSlice_Config,
    /// Output devices per slice count.
    pub num_devices_per_slice: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_ConfigSliceId` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_ConfigSliceId_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `const PJRT_MultiSlice_Config*` handle.
    pub config: *const PJRT_MultiSlice_Config,
    /// Output local slice ID.
    pub slice_id: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_ConfigSerializedSliceKeyValue` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_ConfigSerializedSliceKeyValue_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `const PJRT_MultiSlice_Config*` handle.
    pub config: *const PJRT_MultiSlice_Config,
    /// Output serialized key-value byte length.
    pub serialized_kv_out: usize,
    /// Output key-value entry count.
    pub num_entries_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_ConfigSerialize` (`48` bytes).
pub type PJRT_Megascale_ConfigSerialize_Args = PJRT_MultiSlice_Config_Serialize_Args;

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_DeserializeMultiSliceConfig` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_DeserializeMultiSliceConfig_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Optional serialized bytes pointer (`const char*`).
    pub serialized_bytes: *const std::os::raw::c_char,
    /// Output `PJRT_MultiSlice_Config*` handle.
    pub config_out: *mut PJRT_MultiSlice_Config,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_Addresses` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_Addresses_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output endpoint address count.
    pub num_addresses: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_Barrier` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_Barrier_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Optional `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output completed barrier sequence number.
    pub completed_barriers: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_WaitForBarrier` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_WaitForBarrier_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Barrier or context handle to await.
    pub handle: *mut PJRT_Megascale_ClientContext,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_GetDcnTopology` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_GetDcnTopology_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output serialized `MegascaleDcnTopologyProto` byte length.
    pub serialized_size: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_GetSliceId` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_GetSliceId_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output active slice ID.
    pub slice_id: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_GetNumSlices` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_GetNumSlices_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output total slice count.
    pub num_slices: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_InitializeSlice` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_InitializeSlice_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output initialization status (`1 = initialized`).
    pub status_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_FinalizeSlice` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_FinalizeSlice_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub handle: *mut PJRT_Megascale_ClientContext,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_RegisterErrorHandler` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_RegisterErrorHandler_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Optional C error callback function pointer.
    pub callback_fn: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    /// Output registered handler count or ID.
    pub handler_id_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_UnregisterErrorHandler` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_UnregisterErrorHandler_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Registered error handler handle or callback pointer.
    pub handle: *mut std::ffi::c_void,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_CollectMetrics` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_CollectMetrics_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output pointer to serialized `MegascaleRuntimeMetricsProto`.
    pub serialized_metrics_ptr: *const u8,
    /// Output serialized byte length.
    pub serialized_metrics_size: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_ResetMetrics` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_ResetMetrics_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub handle: *mut PJRT_Megascale_ClientContext,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_GetTransportType` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_GetTransportType_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub context: *mut PJRT_Megascale_ClientContext,
    /// Output transport type (`0 = ICI`, `1 = DCN`, `2 = RoCEv2`).
    pub transport_type_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_SetTransportType` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_SetTransportType_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Requested transport type (`0 = ICI`, `1 = DCN`, `2 = RoCEv2`).
    pub requested_transport_type: usize,
    /// Output active transport type.
    pub transport_type_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_AbortCollectives` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_AbortCollectives_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub handle: *mut PJRT_Megascale_ClientContext,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_Megascale_LogError` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_LogError_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Error payload pointer or handle.
    pub handle: *mut std::ffi::c_void,
}

/// Argument structure for `PJRT_Megascale_DiscoverSlices` (`24` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_DiscoverSlices_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// `PJRT_Megascale_ClientContext*` handle.
    pub client_context: *mut PJRT_Megascale_ClientContext,
    /// Output discovered `PJRT_MultiSlice_Config*` handle.
    pub multi_slice_config: *mut PJRT_MultiSlice_Config,
}

/// Argument structure for `PJRT_Megascale_MultiSliceConfig_GetIncarnationId` (`24` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// `const PJRT_MultiSlice_Config*` handle.
    pub config: *const PJRT_MultiSlice_Config,
    /// Output slice incarnation identifier.
    pub incarnation_id: u64,
}

/// Argument structure for `PJRT_Megascale_MultiSliceConfig_GetLocalHostId` (`24` bytes, `min_struct_size = 20`, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args {
    /// Size of this struct (`20` or `24`).
    pub struct_size: usize,
    /// `const PJRT_MultiSlice_Config*` handle.
    pub config: *const PJRT_MultiSlice_Config,
    /// Output local host identifier.
    pub local_host_id: i32,
    /// Alignment padding (`4` bytes).
    pub pad: i32,
}

impl ExtensionArgsStruct for PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args {
    const MIN_STRUCT_SIZE: usize = 20;
}

/// Argument structure for `PJRT_Megascale_MultiSliceConfig_GetNumHosts` (`24` bytes, `min_struct_size = 20`, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args {
    /// Size of this struct (`20` or `24`).
    pub struct_size: usize,
    /// `const PJRT_MultiSlice_Config*` handle.
    pub config: *const PJRT_MultiSlice_Config,
    /// Output total host count.
    pub num_hosts: i32,
    /// Alignment padding (`4` bytes).
    pub pad: i32,
}

impl ExtensionArgsStruct for PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args {
    const MIN_STRUCT_SIZE: usize = 20;
}

/// Argument structure for `PJRT_Megascale_GlobalBarrier` (`40` bytes, `0.0.54`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Megascale_GlobalBarrier_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// `const PJRT_MultiSlice_Config*` handle.
    pub config: *const PJRT_MultiSlice_Config,
    /// Barrier name UTF-8 pointer.
    pub barrier_id: *const std::os::raw::c_char,
    /// Barrier name byte length.
    pub barrier_id_size: usize,
    /// Timeout in milliseconds (`int64_t`).
    pub timeout_ms: i64,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_RawBuffer_CreateRawAliasOfBuffer` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input `PJRT_Buffer*` handle.
    pub buffer: *mut PJRT_Buffer,
    /// Output `PJRT_RawBuffer*` handle.
    pub raw_buffer_out: *mut PJRT_RawBuffer,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_RawBuffer_GetHostPointer` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_RawBuffer_GetHostPointer_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input `const PJRT_RawBuffer*` handle.
    pub raw_buffer: *const PJRT_RawBuffer,
    /// Output device/host address (`*mut c_void`).
    pub host_pointer_out: *mut std::ffi::c_void,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_RawBuffer_GetOnDeviceSizeInBytes` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input `const PJRT_RawBuffer*` handle.
    pub raw_buffer: *const PJRT_RawBuffer,
    /// Output on-device size in bytes.
    pub on_device_size_in_bytes: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_RawBuffer_GetMemorySpace` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_RawBuffer_GetMemorySpace_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Input `const PJRT_RawBuffer*` handle.
    pub raw_buffer: *const PJRT_RawBuffer,
    /// Output `PJRT_Memory*` handle.
    pub memory_space_out: *mut PJRT_Memory,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuExecutable_GetTargetArguments` (`48` bytes).
pub type PJRT_TpuExecutable_TargetArguments_Args = PJRT_TpuExecutable_ProtoQuery_Args;

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuExecutable_CoreProgramAbiVersion` (`48` bytes).
pub type PJRT_TpuExecutable_CoreProgramAbiVersion_Args = PJRT_TpuExecutable_ProtoQuery_Args;

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuExecutable_GetHloModuleWithConfig` (`48` bytes).
pub type PJRT_TpuExecutable_HloModule_Args = PJRT_TpuExecutable_ProtoQuery_Args;

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString` (`48` bytes).
pub type PJRT_TpuExecutable_Serialize_Args = PJRT_TpuExecutable_ProtoQuery_Args;

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuExecutable_GetFingerprint` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuExecutable_GetFingerprint_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`const PJRT_Executable*`).
    pub executable: *const PJRT_Executable,
    /// Output fingerprint UTF-8 bytes pointer.
    pub fingerprint_bytes: *const std::os::raw::c_char,
    /// Output fingerprint byte length.
    pub fingerprint_size: usize,
    /// Output artifact holder handle (`PJRT_ExecutableMetadata_Handle*`).
    pub holder: *mut PJRT_ExecutableMetadata_Handle,
}

impl_default_extension_args!(
    PLUGIN_Profiler_Error_Destroy_Args,
    PLUGIN_Profiler_Error_Message_Args,
    PLUGIN_Profiler_Create_Args,
    PLUGIN_Profiler_Destroy_Args,
    PLUGIN_Profiler_Start_Args,
    PLUGIN_Profiler_Stop_Args,
    PLUGIN_Profiler_CollectData_Args,
    PLUGIN_Profiler_Consume_Args,
    PLUGIN_Profiler_ConsumeResult_Destroy_Args,
    PLUGIN_Profiler_Serialize_Args,
    PJRT_MultiSlice_Config_Destroy_Args,
    PJRT_MultiSlice_Config_NumSlices_Args,
    PJRT_MultiSlice_Config_NumDevicesPerSlice_Args,
    PJRT_MultiSlice_Config_SliceId_Args,
    PJRT_MultiSlice_Config_Serialize_Args,
    PJRT_Collectives_Destroy_Args,
    PJRT_Collectives_CreateCommunicator_Args,
    PJRT_Communicator_Destroy_Args,
    PJRT_Communicator_AllGather_Args,
    PJRT_Communicator_CollectivePermute_Args,
    PJRT_Communicator_ToString_Args,
    PJRT_Communicator_AllReduce_Args,
    PJRT_Client_RuntimeAbiVersion_Args,
    PJRT_Executable_GetAbiVersion_Args,
    PJRT_AbiVersion_Get_Args,
    PJRT_AbiVersion_Destroy_Args,
    PJRT_AbiVersion_IsCompatible_Args,
    PJRT_AbiVersion_PlatformId_Args,
    PJRT_AbiVersion_FromProto_Args,
    PJRT_AbiVersion_ToProto_Args,
    PJRT_Megascale_Handle_Args,
    PJRT_Megascale_Query_Args,
    PJRT_Megascale_Data_Args,
    PJRT_TpuExecutable_RunHloCostAnalysis_Args,
    PJRT_TpuExecutable_SetTpuCompilationEnv_Args,
    PJRT_TpuExecutable_ProtoQuery_Args,
    PJRT_TpuExecutable_ErrorCheck_Args,
    PJRT_TpuExecutable_GetCompiledMemoryStats_Args,
    PJRT_TpuExecutable_GetFingerprint_Args,
    PJRT_TpuTopology_ScalarQuery_Args,
    PJRT_TpuTopology_BoundsQuery_Args,
    PJRT_TpuTopology_MappingQuery_Args,
    PJRT_TpuTopology_ComputeSubsliceForDevices_Args,
    PJRT_TpuTopology_ProcessCount_Args,
    PJRT_TpuTopology_ChipsPerProcess_Args,
    PJRT_TpuTopology_CoreCountPerChip_Args,
    PJRT_TpuTopology_ChipCount_Args,
    PJRT_TpuTopology_CoreCount_Args,
    PJRT_TpuTopology_LogiDeviceCountPerProcess_Args,
    PJRT_TpuTopology_LogiDeviceCount_Args,
    PJRT_TpuTopology_LogiDeviceCountPerChip_Args,
    PJRT_TpuTopology_CoreCountPerProcess_Args,
    PJRT_TpuTopology_HasLimitedIciConnectivity_Args,
    PJRT_TpuTopology_IsSubsliceTopology_Args,
    PJRT_TpuTopology_IsValidSubslice_Args,
    PJRT_TpuTopology_ProcessBounds_Args,
    PJRT_TpuTopology_ChipsPerProcessBounds_Args,
    PJRT_TpuTopology_ChipBounds_Args,
    PJRT_TpuTopology_ProcessCoordFromId_Args,
    PJRT_TpuTopology_ChipIdFromCoord_Args,
    PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args,
    PJRT_TpuTopology_ChipCoordAndIdxForLogiDevice_Args,
    PJRT_TpuTopology_ProcIdAndIdxOnProcForChip_Args,
    PJRT_TpuTopology_ProcIdAndIdxOnProcForLogiDevice_Args,
    PJRT_TpuTopology_ProcessIds_Args,
    PJRT_TpuTopology_ChipsOnProcess_Args,
    PJRT_TpuTopology_LogiDeviceIdsOnProcess_Args,
    PJRT_TpuTopology_GetSliceConfig_Args,
    PJRT_TpuTopology_GetSliceConfigs_Args,
    PJRT_TpuTopology_GetDefaultPlatformConfig_Args,
    PJRT_TpuTopology_GetRoutingStrategy_Args,
    PJRT_Callback_Invoke_Args,
    PJRT_Callback_Register_Args,
    PJRT_PhaseCompile_GetCompiler_Args,
    PJRT_PhaseCompile_Destroy_Args,
    PJRT_PhaseCompile_RunPhase_Args,
    PJRT_PhaseCompile_GetPhaseNames_Args,
    PJRT_Relocatable_Destroy_Args,
    PJRT_Relocatable_StringQuery_Args,
    PJRT_Relocatable_Serialize_Args,
    PJRT_Relocatable_ElementTypes_Args,
    PJRT_Relocatable_Dimensions_Args,
    PJRT_Relocatable_Layouts_Args,
    PJRT_Relocatable_ParameterOutputAliases_Args,
    PJRT_PhaseCompile_CompileToRelocatable_Args,
    PJRT_PhaseCompile_DeserializeRelocatable_Args,
    PJRT_PhaseCompile_LinkRelocatables_Args,
    PJRT_CrossHostTransfers_Args,
    PJRT_Metadata_Get_Args,
    PJRT_Metadata_Destroy_Args,
    PJRT_RawBuffer_Query_Args,
    PJRT_RawBuffer_Destroy_Args,
    PJRT_RawBuffer_CopyRaw_Args,
    PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args,
    PJRT_RawBuffer_GetHostPointer_Args,
    PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args,
    PJRT_RawBuffer_GetMemorySpace_Args,
    PJRT_Layouts_MemoryLayout_Destroy_Args,
    PJRT_Layouts_MemoryLayout_Serialize_Args,
    PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args,
    PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args,
    PJRT_Shardings_PJRT_Executable_Shardings_Args,
    PJRT_Triton_Compile_Args,
    PJRT_HostMemoryAllocator_Allocate_Args,
    PJRT_HostMemoryAllocator_Get_Args,
    PJRT_MemoryDescription_Kind_Args,
    PJRT_XlaTransform_Register_Args,
    PJRT_XlaTransform_WaitForAll_Args,
    PJRT_XlaTransform_Unregister_Args,
    PJRT_Megascale_CreateClientContextFromPjRtClient_Args,
    PJRT_Megascale_CreateDefaultClientContext_Args,
    PJRT_Megascale_DeleteClientContext_Args,
    PJRT_Megascale_InitializeClientContext_Args,
    PJRT_Megascale_UnblockPendingWork_Args,
    PJRT_Megascale_CreateAoTMegascaleConfig_Args,
    PJRT_Megascale_CreateMultiSliceConfig_Args,
    PJRT_Megascale_DeleteMultiSliceConfig_Args,
    PJRT_Megascale_ConfigNumSlices_Args,
    PJRT_Megascale_ConfigNumDevicesPerSlice_Args,
    PJRT_Megascale_ConfigSliceId_Args,
    PJRT_Megascale_ConfigSerializedSliceKeyValue_Args,
    PJRT_Megascale_DeserializeMultiSliceConfig_Args,
    PJRT_Megascale_Addresses_Args,
    PJRT_Megascale_Barrier_Args,
    PJRT_Megascale_WaitForBarrier_Args,
    PJRT_Megascale_GetDcnTopology_Args,
    PJRT_Megascale_GetSliceId_Args,
    PJRT_Megascale_GetNumSlices_Args,
    PJRT_Megascale_InitializeSlice_Args,
    PJRT_Megascale_FinalizeSlice_Args,
    PJRT_Megascale_RegisterErrorHandler_Args,
    PJRT_Megascale_UnregisterErrorHandler_Args,
    PJRT_Megascale_CollectMetrics_Args,
    PJRT_Megascale_ResetMetrics_Args,
    PJRT_Megascale_GetTransportType_Args,
    PJRT_Megascale_SetTransportType_Args,
    PJRT_Megascale_AbortCollectives_Args,
    PJRT_Megascale_LogError_Args,
    PJRT_Megascale_DiscoverSlices_Args,
    PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args,
    PJRT_Megascale_GlobalBarrier_Args,
);

const _: () = assert!(size_of::<PLUGIN_Profiler_Error_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PLUGIN_Profiler_Error_Message_Args>() == 40);
const _: () = assert!(size_of::<PLUGIN_Profiler_Error_GetCode_Args>() == 32);
const _: () = assert!(size_of::<PLUGIN_Profiler_Create_Args>() == 40);
const _: () = assert!(size_of::<PLUGIN_Profiler_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PLUGIN_Profiler_Start_Args>() == 24);
const _: () = assert!(size_of::<PLUGIN_Profiler_Stop_Args>() == 24);
const _: () = assert!(size_of::<PLUGIN_Profiler_CollectData_Args>() == 40);
const _: () = assert!(size_of::<PLUGIN_Profiler_Consume_Args>() == 24);
const _: () = assert!(size_of::<PLUGIN_Profiler_ConsumeResult_Destroy_Args>() == 16);
const _: () = assert!(size_of::<PLUGIN_Profiler_Serialize_Args>() == 40);
const _: () = assert!(size_of::<PJRT_MultiSlice_Config_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_MultiSlice_Config_NumSlices_Args>() == 32);
const _: () = assert!(size_of::<PJRT_MultiSlice_Config_NumDevicesPerSlice_Args>() == 40);
const _: () = assert!(size_of::<PJRT_MultiSlice_Config_SliceId_Args>() == 32);
const _: () = assert!(size_of::<PJRT_MultiSlice_Config_Serialize_Args>() == 48);
const _: () = assert!(size_of::<PJRT_Collectives_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Collectives_CreateCommunicator_Args>() == 48);
const _: () = assert!(size_of::<PJRT_Communicator_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Communicator_AllGather_Args>() == 56);
const _: () = assert!(size_of::<PJRT_Communicator_CollectivePermute_Args>() == 64);
const _: () = assert!(size_of::<PJRT_Communicator_ToString_Args>() == 40);
const _: () = assert!(size_of::<PJRT_Communicator_AllReduce_Args>() == 64);
const _: () = assert!(size_of::<PJRT_Client_RuntimeAbiVersion_Args>() == 32);
const _: () = assert!(size_of::<PJRT_Executable_GetAbiVersion_Args>() == 32);
const _: () = assert!(size_of::<PJRT_AbiVersion_Get_Args>() == 32);
const _: () = assert!(size_of::<PJRT_AbiVersion_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_AbiVersion_IsCompatible_Args>() == 40);
const _: () = assert!(size_of::<PJRT_AbiVersion_PlatformId_Args>() == 32);
const _: () = assert!(size_of::<PJRT_AbiVersion_FromProto_Args>() == 40);
const _: () = assert!(size_of::<PJRT_AbiVersion_ToProto_Args>() == 48);
const _: () = assert!(size_of::<PJRT_Megascale_Handle_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Megascale_Query_Args>() == 32);
const _: () = assert!(size_of::<PJRT_Megascale_Data_Args>() == 40);
const _: () = assert!(size_of::<PJRT_TpuExecutable_RunHloCostAnalysis_Args>() == 32);
const _: () = assert!(size_of::<PJRT_TpuExecutable_SetTpuCompilationEnv_Args>() == 40);
const _: () = assert!(size_of::<PJRT_TpuExecutable_ProtoQuery_Args>() == 48);
const _: () = assert!(size_of::<PJRT_TpuExecutable_ErrorCheck_Args>() == 32);
const _: () = assert!(size_of::<PJRT_TpuExecutable_GetCompiledMemoryStats_Args>() == 64);
const _: () = assert!(size_of::<PJRT_TpuExecutable_GetFingerprint_Args>() == 48);
const _: () = assert!(size_of::<PJRT_TpuTopology_ScalarQuery_Args>() == 32);
const _: () = assert!(size_of::<PJRT_TpuTopology_BoundsQuery_Args>() == 40);
const _: () = assert!(size_of::<PJRT_TpuTopology_MappingQuery_Args>() == 48);
const _: () = assert!(size_of::<PJRT_TpuTopology_SliceConfig>() == 56);
const _: () = assert!(size_of::<PJRT_TpuTopology_ComputeSubsliceForDevices_Args>() == 64);
const _: () = assert!(size_of::<PJRT_Callback_Invoke_Args>() == 40);
const _: () = assert!(size_of::<PJRT_Callback_Register_Args>() == 48);
const _: () = assert!(size_of::<PJRT_Callback_Tpu_SliceBuilderArgs>() == 16);
const _: () = assert!(size_of::<PJRT_Callback_PrefatalArgs>() == 32);
const _: () = assert!(size_of::<PJRT_PhaseCompile_GetCompiler_Args>() == 32);
const _: () = assert!(size_of::<PJRT_PhaseCompile_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_PhaseCompile_RunPhase_Args>() == 56);
const _: () = assert!(size_of::<PJRT_PhaseCompile_GetPhaseNames_Args>() == 48);
const _: () = assert!(size_of::<PJRT_Relocatable_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Relocatable_StringQuery_Args>() == 40);
const _: () = assert!(size_of::<PJRT_Relocatable_HasSideEffects_Args>() == 32);
const _: () = assert!(size_of::<PJRT_Relocatable_Serialize_Args>() == 56);
const _: () = assert!(size_of::<PJRT_Relocatable_ElementTypes_Args>() == 40);
const _: () = assert!(size_of::<PJRT_Relocatable_Dimensions_Args>() == 48);
const _: () = assert!(size_of::<PJRT_Relocatable_Layouts_Args>() == 40);
const _: () = assert!(size_of::<PJRT_Relocatable_ParameterOutputAliases_Args>() == 40);
const _: () = assert!(size_of::<PJRT_PhaseCompile_CompileToRelocatable_Args>() == 88);
const _: () = assert!(size_of::<PJRT_PhaseCompile_DeserializeRelocatable_Args>() == 48);
const _: () = assert!(size_of::<PJRT_PhaseCompile_LinkRelocatables_Args>() == 80);
const _: () = assert!(size_of::<PJRT_CrossHostTransfers_Args>() == 56);
const _: () = assert!(size_of::<PJRT_Metadata_Get_Args>() == 32);
const _: () = assert!(size_of::<PJRT_Metadata_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_ExecutableMetadata>() == 16);
const _: () = assert!(size_of::<PJRT_Layouts_PJRT_Executable_Layouts_Args>() == 40);
const _: () = assert!(size_of::<PJRT_RawBuffer_Query_Args>() == 32);
const _: () = assert!(size_of::<PJRT_RawBuffer_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_RawBuffer_CopyRaw_Args>() == 56);
const _: () = assert!(size_of::<PJRT_RawBuffer_CreateViewOfDeviceBuffer_Args>() == 32);
const _: () = assert!(size_of::<PJRT_RawBuffer_GetHostPointer_Args>() == 32);
const _: () = assert!(size_of::<PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args>() == 32);
const _: () = assert!(size_of::<PJRT_RawBuffer_GetMemorySpace_Args>() == 32);
const _: () = assert!(size_of::<PJRT_Layouts_MemoryLayout_Destroy_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Layouts_MemoryLayout_Serialize_Args>() == 56);
const _: () = assert!(size_of::<PJRT_Layouts_PJRT_Client_GetDefaultLayout_Args>() == 56);
const _: () = assert!(size_of::<PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args>() == 32);
const _: () = assert!(size_of::<PJRT_Shardings_PJRT_Executable_Shardings_Args>() == 48);
const _: () = assert!(size_of::<PJRT_Triton_Compile_Args>() == 88);
const _: () = assert!(size_of::<PJRT_HostMemoryAllocator_Allocate_Args>() == 64);
const _: () = assert!(size_of::<PJRT_HostMemoryAllocator_Get_Args>() == 32);
const _: () = assert!(size_of::<PJRT_DeviceDescription_MemoryDescriptions_Args>() == 48);
const _: () = assert!(size_of::<PJRT_MemoryDescription_Kind_Args>() == 48);
const _: () = assert!(size_of::<PJRT_XlaTransform_Register_Args>() == 40);
const _: () = assert!(size_of::<PJRT_XlaTransform_WaitForAll_Args>() == 24);
const _: () = assert!(size_of::<PJRT_XlaTransform_Unregister_Args>() == 32);
const _: () = assert!(size_of::<PJRT_XlaTransform_List_Args>() == 40);
const _: () = assert!(size_of::<XLA_FFI_Api_Version>() == 24);
const _: () = assert!(size_of::<XLA_FFI_Buffer>() == 40);
const _: () = assert!(size_of::<XLA_FFI_CallFrame>() == 64);
const _: () = assert!(size_of::<XLA_FFI_Api>() == 56);
const _: () = assert!(size_of::<PJRT_FFI_Type_Info>() == 24);
const _: () = assert!(size_of::<PJRT_FFI_TypeID_Register_Args>() == 48);
const _: () = assert!(size_of::<PJRT_FFI_UserData_Add_Args>() == 48);
const _: () = assert!(size_of::<PJRT_FFI_Register_Handler_Args>() == 64);
const _: () = assert!(size_of::<PJRT_Megascale_DiscoverSlices_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Megascale_MultiSliceConfig_GetIncarnationId_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Megascale_MultiSliceConfig_GetLocalHostId_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Megascale_MultiSliceConfig_GetNumHosts_Args>() == 24);
const _: () = assert!(size_of::<PJRT_Megascale_GlobalBarrier_Args>() == 40);
