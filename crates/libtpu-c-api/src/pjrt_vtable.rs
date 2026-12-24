//! `PJRT_Api` static vtable assembly and `GetPjrtApi` entrypoint.

use crate::extensions::EXT_01_FFI;
use crate::pjrt_buffer_api::{
    PJRT_AsyncHostToDeviceTransferManager_AddMetadata,
    PJRT_AsyncHostToDeviceTransferManager_BufferCount,
    PJRT_AsyncHostToDeviceTransferManager_BufferSize,
    PJRT_AsyncHostToDeviceTransferManager_Destroy, PJRT_AsyncHostToDeviceTransferManager_Device,
    PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer,
    PJRT_AsyncHostToDeviceTransferManager_SetBufferError,
    PJRT_AsyncHostToDeviceTransferManager_TransferData,
    PJRT_AsyncHostToDeviceTransferManager_TransferLiteral, PJRT_Buffer_Bitcast,
    PJRT_Buffer_CopyRawToHost, PJRT_Buffer_CopyRawToHostFuture, PJRT_Buffer_CopyToDevice,
    PJRT_Buffer_CopyToMemory, PJRT_Buffer_DecreaseExternalReferenceCount, PJRT_Buffer_Delete,
    PJRT_Buffer_Destroy, PJRT_Buffer_Device, PJRT_Buffer_Dimensions,
    PJRT_Buffer_DonateWithControlDependency, PJRT_Buffer_DynamicDimensionIndices,
    PJRT_Buffer_ElementType, PJRT_Buffer_GetMemoryLayout,
    PJRT_Buffer_IncreaseExternalReferenceCount, PJRT_Buffer_IsDeleted, PJRT_Buffer_IsOnCpu,
    PJRT_Buffer_Memory, PJRT_Buffer_OnDeviceSizeInBytes, PJRT_Buffer_OpaqueDeviceMemoryDataPointer,
    PJRT_Buffer_ReadyEvent, PJRT_Buffer_ToHostBuffer, PJRT_Buffer_UnpaddedDimensions,
    PJRT_Buffer_UnsafePointer, PJRT_CopyToDeviceStream_AddChunk,
    PJRT_CopyToDeviceStream_CurrentBytes, PJRT_CopyToDeviceStream_Destroy,
    PJRT_CopyToDeviceStream_GranuleSize, PJRT_CopyToDeviceStream_TotalBytes,
};
use crate::pjrt_client_api::{
    PJRT_Client_AddressableDevices, PJRT_Client_AddressableMemories,
    PJRT_Client_BufferFromHostBuffer, PJRT_Client_Compile, PJRT_Client_Create,
    PJRT_Client_CreateAliasBuffer, PJRT_Client_CreateBuffersForAsyncHostToDevice,
    PJRT_Client_CreateErrorBuffer, PJRT_Client_CreateUninitializedBuffer,
    PJRT_Client_CreateViewOfDeviceBuffer, PJRT_Client_DefaultDeviceAssignment, PJRT_Client_Destroy,
    PJRT_Client_Devices, PJRT_Client_DmaMap, PJRT_Client_DmaUnmap, PJRT_Client_FulfillAliasBuffer,
    PJRT_Client_Load, PJRT_Client_LookupAddressableDevice, PJRT_Client_LookupDevice,
    PJRT_Client_PlatformName, PJRT_Client_PlatformVersion, PJRT_Client_ProcessIndex,
    PJRT_Client_TopologyDescription, PJRT_Client_UpdateGlobalProcessInfo,
    PJRT_ExecuteContext_Create, PJRT_ExecuteContext_Destroy, PJRT_TopologyDescription_Attributes,
    PJRT_TopologyDescription_Create, PJRT_TopologyDescription_Deserialize,
    PJRT_TopologyDescription_Destroy, PJRT_TopologyDescription_Fingerprint,
    PJRT_TopologyDescription_GetDeviceDescriptions, PJRT_TopologyDescription_GetMemorySpaceKindIds,
    PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace,
    PJRT_TopologyDescription_PlatformName, PJRT_TopologyDescription_PlatformVersion,
    PJRT_TopologyDescription_Serialize,
};
use crate::pjrt_device_api::{
    PJRT_AsyncTrackingEvent_Destroy, PJRT_Device_AddressableMemories, PJRT_Device_ClearMemoryStats,
    PJRT_Device_CreateAsyncTrackingEvent, PJRT_Device_DefaultMemory, PJRT_Device_GetAttributes,
    PJRT_Device_GetDescription, PJRT_Device_IsAddressable, PJRT_Device_LocalHardwareId,
    PJRT_Device_MemoryStats, PJRT_Device_PoisonExecution, PJRT_DeviceDescription_Attributes,
    PJRT_DeviceDescription_DebugString, PJRT_DeviceDescription_Id, PJRT_DeviceDescription_Kind,
    PJRT_DeviceDescription_ProcessIndex, PJRT_DeviceDescription_ToString,
    PJRT_Memory_AddressableByDevices, PJRT_Memory_DebugString, PJRT_Memory_Id, PJRT_Memory_Kind,
    PJRT_Memory_Kind_Id, PJRT_Memory_ToString,
};
use crate::pjrt_error_api::{
    PJRT_Error_Destroy, PJRT_Error_ForEachPayload, PJRT_Error_GetCode, PJRT_Error_Message,
    PJRT_Event_Await, PJRT_Event_Create, PJRT_Event_Destroy, PJRT_Event_Error, PJRT_Event_IsReady,
    PJRT_Event_OnReady, PJRT_Event_Set, PJRT_Plugin_Attributes, PJRT_Plugin_Initialize,
};
use crate::pjrt_executable_api::{
    PJRT_Compile, PJRT_Executable_DeserializeAndLoad, PJRT_Executable_Destroy,
    PJRT_Executable_Fingerprint, PJRT_Executable_GetCompileOptions,
    PJRT_Executable_GetCompiledMemoryStats, PJRT_Executable_GetCostAnalysis, PJRT_Executable_Name,
    PJRT_Executable_NumOutputs, PJRT_Executable_NumPartitions, PJRT_Executable_NumReplicas,
    PJRT_Executable_OptimizedProgram, PJRT_Executable_OutputDimensions,
    PJRT_Executable_OutputElementTypes, PJRT_Executable_OutputMemoryKinds,
    PJRT_Executable_ParameterMemoryKinds, PJRT_Executable_Serialize,
    PJRT_Executable_SizeOfGeneratedCodeInBytes, PJRT_LoadedExecutable_AddressableDeviceLogicalIds,
    PJRT_LoadedExecutable_AddressableDevices, PJRT_LoadedExecutable_Delete,
    PJRT_LoadedExecutable_Destroy, PJRT_LoadedExecutable_Execute,
    PJRT_LoadedExecutable_Fingerprint, PJRT_LoadedExecutable_GetDeviceAssignment,
    PJRT_LoadedExecutable_GetExecutable, PJRT_LoadedExecutable_IsDeleted,
};
use crate::pjrt_types::{
    PJRT_API_MAJOR, PJRT_API_MINOR, PJRT_API_STRUCT_SIZE, PJRT_API_VERSION_STRUCT_SIZE, PJRT_Api,
    PJRT_Api_Version,
};
use libtpu_core::types::{ByteSize, ChipCoordinates, DeviceAddress};
use std::ptr;

/// Static 1,144-byte `PJRT_Api` vtable returned by [`GetPjrtApi`].
pub(crate) static GLOBAL_PJRT_API: PJRT_Api = PJRT_Api {
    struct_size: PJRT_API_STRUCT_SIZE,
    extension_start: ptr::addr_of!(EXT_01_FFI.base),
    pjrt_api_version: PJRT_Api_Version {
        struct_size: PJRT_API_VERSION_STRUCT_SIZE,
        extension_start: ptr::null(),
        major_version: PJRT_API_MAJOR,
        minor_version: PJRT_API_MINOR,
    },
    pjrt_error_destroy: PJRT_Error_Destroy,
    pjrt_error_message: PJRT_Error_Message,
    pjrt_error_get_code: PJRT_Error_GetCode,
    pjrt_plugin_initialize: PJRT_Plugin_Initialize,
    pjrt_plugin_attributes: PJRT_Plugin_Attributes,
    pjrt_event_destroy: PJRT_Event_Destroy,
    pjrt_event_is_ready: PJRT_Event_IsReady,
    pjrt_event_error: PJRT_Event_Error,
    pjrt_event_await: PJRT_Event_Await,
    pjrt_event_on_ready: PJRT_Event_OnReady,
    pjrt_client_create: PJRT_Client_Create,
    pjrt_client_destroy: PJRT_Client_Destroy,
    pjrt_client_platform_name: PJRT_Client_PlatformName,
    pjrt_client_process_index: PJRT_Client_ProcessIndex,
    pjrt_client_platform_version: PJRT_Client_PlatformVersion,
    pjrt_client_devices: PJRT_Client_Devices,
    pjrt_client_addressable_devices: PJRT_Client_AddressableDevices,
    pjrt_client_lookup_device: PJRT_Client_LookupDevice,
    pjrt_client_lookup_addressable_device: PJRT_Client_LookupAddressableDevice,
    pjrt_client_addressable_memories: PJRT_Client_AddressableMemories,
    pjrt_client_compile: PJRT_Client_Compile,
    pjrt_client_default_device_assignment: PJRT_Client_DefaultDeviceAssignment,
    pjrt_client_buffer_from_host_buffer: PJRT_Client_BufferFromHostBuffer,
    pjrt_device_description_id: PJRT_DeviceDescription_Id,
    pjrt_device_description_process_index: PJRT_DeviceDescription_ProcessIndex,
    pjrt_device_description_attributes: PJRT_DeviceDescription_Attributes,
    pjrt_device_description_kind: PJRT_DeviceDescription_Kind,
    pjrt_device_description_debug_string: PJRT_DeviceDescription_DebugString,
    pjrt_device_description_to_string: PJRT_DeviceDescription_ToString,
    pjrt_device_get_description: PJRT_Device_GetDescription,
    pjrt_device_is_addressable: PJRT_Device_IsAddressable,
    pjrt_device_local_hardware_id: PJRT_Device_LocalHardwareId,
    pjrt_device_addressable_memories: PJRT_Device_AddressableMemories,
    pjrt_device_default_memory: PJRT_Device_DefaultMemory,
    pjrt_device_memory_stats: PJRT_Device_MemoryStats,
    pjrt_memory_id: PJRT_Memory_Id,
    pjrt_memory_kind: PJRT_Memory_Kind,
    pjrt_memory_debug_string: PJRT_Memory_DebugString,
    pjrt_memory_to_string: PJRT_Memory_ToString,
    pjrt_memory_addressable_by_devices: PJRT_Memory_AddressableByDevices,
    pjrt_executable_destroy: PJRT_Executable_Destroy,
    pjrt_executable_name: PJRT_Executable_Name,
    pjrt_executable_num_replicas: PJRT_Executable_NumReplicas,
    pjrt_executable_num_partitions: PJRT_Executable_NumPartitions,
    pjrt_executable_num_outputs: PJRT_Executable_NumOutputs,
    pjrt_executable_size_of_generated_code_in_bytes: PJRT_Executable_SizeOfGeneratedCodeInBytes,
    pjrt_executable_get_cost_analysis: PJRT_Executable_GetCostAnalysis,
    pjrt_executable_output_memory_kinds: PJRT_Executable_OutputMemoryKinds,
    pjrt_executable_optimized_program: PJRT_Executable_OptimizedProgram,
    pjrt_executable_serialize: PJRT_Executable_Serialize,
    pjrt_loaded_executable_destroy: PJRT_LoadedExecutable_Destroy,
    pjrt_loaded_executable_get_executable: PJRT_LoadedExecutable_GetExecutable,
    pjrt_loaded_executable_addressable_devices: PJRT_LoadedExecutable_AddressableDevices,
    pjrt_loaded_executable_delete: PJRT_LoadedExecutable_Delete,
    pjrt_loaded_executable_is_deleted: PJRT_LoadedExecutable_IsDeleted,
    pjrt_loaded_executable_execute: PJRT_LoadedExecutable_Execute,
    pjrt_executable_deserialize_and_load: PJRT_Executable_DeserializeAndLoad,
    pjrt_loaded_executable_fingerprint: PJRT_LoadedExecutable_Fingerprint,
    pjrt_buffer_destroy: PJRT_Buffer_Destroy,
    pjrt_buffer_element_type: PJRT_Buffer_ElementType,
    pjrt_buffer_dimensions: PJRT_Buffer_Dimensions,
    pjrt_buffer_unpadded_dimensions: PJRT_Buffer_UnpaddedDimensions,
    pjrt_buffer_dynamic_dimension_indices: PJRT_Buffer_DynamicDimensionIndices,
    pjrt_buffer_get_memory_layout: PJRT_Buffer_GetMemoryLayout,
    pjrt_buffer_on_device_size_in_bytes: PJRT_Buffer_OnDeviceSizeInBytes,
    pjrt_buffer_device: PJRT_Buffer_Device,
    pjrt_buffer_memory: PJRT_Buffer_Memory,
    pjrt_buffer_delete: PJRT_Buffer_Delete,
    pjrt_buffer_is_deleted: PJRT_Buffer_IsDeleted,
    pjrt_buffer_copy_to_device: PJRT_Buffer_CopyToDevice,
    pjrt_buffer_to_host_buffer: PJRT_Buffer_ToHostBuffer,
    pjrt_buffer_is_on_cpu: PJRT_Buffer_IsOnCpu,
    pjrt_buffer_ready_event: PJRT_Buffer_ReadyEvent,
    pjrt_buffer_unsafe_pointer: PJRT_Buffer_UnsafePointer,
    pjrt_buffer_increase_external_reference_count: PJRT_Buffer_IncreaseExternalReferenceCount,
    pjrt_buffer_decrease_external_reference_count: PJRT_Buffer_DecreaseExternalReferenceCount,
    pjrt_buffer_opaque_device_memory_data_pointer: PJRT_Buffer_OpaqueDeviceMemoryDataPointer,
    pjrt_copy_to_device_stream_destroy: PJRT_CopyToDeviceStream_Destroy,
    pjrt_copy_to_device_stream_add_chunk: PJRT_CopyToDeviceStream_AddChunk,
    pjrt_copy_to_device_stream_total_bytes: PJRT_CopyToDeviceStream_TotalBytes,
    pjrt_copy_to_device_stream_granule_size: PJRT_CopyToDeviceStream_GranuleSize,
    pjrt_copy_to_device_stream_current_bytes: PJRT_CopyToDeviceStream_CurrentBytes,
    pjrt_topology_description_create: PJRT_TopologyDescription_Create,
    pjrt_topology_description_destroy: PJRT_TopologyDescription_Destroy,
    pjrt_topology_description_platform_name: PJRT_TopologyDescription_PlatformName,
    pjrt_topology_description_platform_version: PJRT_TopologyDescription_PlatformVersion,
    pjrt_topology_description_get_device_descriptions:
        PJRT_TopologyDescription_GetDeviceDescriptions,
    pjrt_topology_description_serialize: PJRT_TopologyDescription_Serialize,
    pjrt_topology_description_attributes: PJRT_TopologyDescription_Attributes,
    pjrt_compile: PJRT_Compile,
    pjrt_executable_output_element_types: PJRT_Executable_OutputElementTypes,
    pjrt_executable_output_dimensions: PJRT_Executable_OutputDimensions,
    pjrt_buffer_copy_to_memory: PJRT_Buffer_CopyToMemory,
    pjrt_client_create_view_of_device_buffer: PJRT_Client_CreateViewOfDeviceBuffer,
    pjrt_executable_fingerprint: PJRT_Executable_Fingerprint,
    pjrt_client_topology_description: PJRT_Client_TopologyDescription,
    pjrt_executable_get_compiled_memory_stats: PJRT_Executable_GetCompiledMemoryStats,
    pjrt_memory_kind_id: PJRT_Memory_Kind_Id,
    pjrt_execute_context_create: PJRT_ExecuteContext_Create,
    pjrt_execute_context_destroy: PJRT_ExecuteContext_Destroy,
    pjrt_buffer_copy_raw_to_host: PJRT_Buffer_CopyRawToHost,
    pjrt_async_transfer_manager_destroy: PJRT_AsyncHostToDeviceTransferManager_Destroy,
    pjrt_async_transfer_manager_transfer_data: PJRT_AsyncHostToDeviceTransferManager_TransferData,
    pjrt_client_create_buffers_for_async_host_to_device:
        PJRT_Client_CreateBuffersForAsyncHostToDevice,
    pjrt_async_transfer_manager_retrieve_buffer:
        PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer,
    pjrt_async_transfer_manager_device: PJRT_AsyncHostToDeviceTransferManager_Device,
    pjrt_async_transfer_manager_buffer_count: PJRT_AsyncHostToDeviceTransferManager_BufferCount,
    pjrt_async_transfer_manager_buffer_size: PJRT_AsyncHostToDeviceTransferManager_BufferSize,
    pjrt_async_transfer_manager_set_buffer_error:
        PJRT_AsyncHostToDeviceTransferManager_SetBufferError,
    pjrt_async_transfer_manager_add_metadata: PJRT_AsyncHostToDeviceTransferManager_AddMetadata,
    pjrt_client_dma_map: PJRT_Client_DmaMap,
    pjrt_client_dma_unmap: PJRT_Client_DmaUnmap,
    pjrt_client_create_uninitialized_buffer: PJRT_Client_CreateUninitializedBuffer,
    pjrt_client_update_global_process_info: PJRT_Client_UpdateGlobalProcessInfo,
    pjrt_topology_description_deserialize: PJRT_TopologyDescription_Deserialize,
    pjrt_client_create_alias_buffer: PJRT_Client_CreateAliasBuffer,
    pjrt_client_fulfill_alias_buffer: PJRT_Client_FulfillAliasBuffer,
    pjrt_loaded_executable_get_device_assignment: PJRT_LoadedExecutable_GetDeviceAssignment,
    pjrt_client_create_error_buffer: PJRT_Client_CreateErrorBuffer,
    pjrt_async_transfer_manager_transfer_literal:
        PJRT_AsyncHostToDeviceTransferManager_TransferLiteral,
    pjrt_buffer_copy_raw_to_host_future: PJRT_Buffer_CopyRawToHostFuture,
    pjrt_device_poison_execution: PJRT_Device_PoisonExecution,
    pjrt_device_create_async_tracking_event: PJRT_Device_CreateAsyncTrackingEvent,
    pjrt_async_tracking_event_destroy: PJRT_AsyncTrackingEvent_Destroy,
    pjrt_executable_get_compile_options: PJRT_Executable_GetCompileOptions,
    pjrt_buffer_donate_with_control_dependency: PJRT_Buffer_DonateWithControlDependency,
    pjrt_event_create: PJRT_Event_Create,
    pjrt_event_set: PJRT_Event_Set,
    pjrt_device_get_attributes: PJRT_Device_GetAttributes,
    pjrt_client_load: PJRT_Client_Load,
    pjrt_loaded_executable_addressable_device_logical_ids:
        PJRT_LoadedExecutable_AddressableDeviceLogicalIds,
    pjrt_buffer_bitcast: PJRT_Buffer_Bitcast,
    pjrt_error_for_each_payload: PJRT_Error_ForEachPayload,
    pjrt_topology_description_fingerprint: PJRT_TopologyDescription_Fingerprint,
    pjrt_executable_parameter_memory_kinds: PJRT_Executable_ParameterMemoryKinds,
    pjrt_device_clear_memory_stats: PJRT_Device_ClearMemoryStats,
    pjrt_topology_description_make_canonical_shape_for_memory_space:
        PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace,
    pjrt_topology_description_get_memory_space_kind_ids:
        PJRT_TopologyDescription_GetMemorySpaceKindIds,
};

/// Per-minor-version negotiated `PJRT_Api` cache bounded to minor versions `-1..=256`.
static NEGOTIATED_PJRT_API_CACHE: std::sync::OnceLock<
    parking_lot::Mutex<std::collections::BTreeMap<i32, &'static PJRT_Api>>,
> = std::sync::OnceLock::new();

/// Returns the process-wide negotiated [`PJRT_Api`] cache.
fn negotiated_pjrt_api_cache()
-> &'static parking_lot::Mutex<std::collections::BTreeMap<i32, &'static PJRT_Api>> {
    NEGOTIATED_PJRT_API_CACHE
        .get_or_init(|| parking_lot::Mutex::new(std::collections::BTreeMap::new()))
}

/// Constructs a `PJRT_Api` vtable tailored to `minor` version negotiation.
///
/// # Arguments
///
/// * `minor` - Negotiated PJRT minor API version requested by the host framework.
#[must_use]
pub(crate) fn build_negotiated_pjrt_api(minor: i32) -> PJRT_Api {
    let mut copy = GLOBAL_PJRT_API;
    copy.pjrt_api_version.minor_version = minor;
    if minor < PJRT_API_MINOR {
        copy.extension_start = ptr::addr_of!(crate::extensions::NEGOTIATED_EXT_PROFILER).cast();
    }
    copy
}

/// Resolves the `PJRT_Api` vtable pointer for an optional `LIBTPU_PJRT_API_MINOR_VERSION` string,
/// caching distinct negotiated minor versions within `-1..=256`.
///
/// # Arguments
///
/// * `minor_env` - Optional string value of `LIBTPU_PJRT_API_MINOR_VERSION`.
#[must_use]
pub(crate) fn resolve_pjrt_api_for_env(minor_env: Option<&str>) -> *const PJRT_Api {
    if let Some(parsed) = minor_env.and_then(|raw| raw.parse::<i32>().ok()) {
        let minor = parsed.clamp(-1, 256);
        if minor != PJRT_API_MINOR {
            let mut cache = negotiated_pjrt_api_cache().lock();
            let entry: &'static PJRT_Api = cache
                .entry(minor)
                .or_insert_with(|| Box::leak(Box::new(build_negotiated_pjrt_api(minor))));
            return ptr::from_ref(entry);
        }
    }
    ptr::addr_of!(GLOBAL_PJRT_API)
}

/// Trait abstracting dynamic library loading (`dlopen` / `dlsym`) for `PJRT_TPU_LIBRARY_PATH`
/// external PJRT plugin delegation in `libtpu==0.0.54` [`GetPjrtApi`].
pub trait DynamicLibraryLoader: Send + Sync {
    /// Dynamically loads `library_path` and resolves its `GetPjrtApi` C entrypoint, returning
    /// the resulting `*const PJRT_Api` vtable pointer.
    ///
    /// # Arguments
    ///
    /// * `library_path` - Validated [`libtpu_core::types::ExternalPjrtLibraryPath`] to open.
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_core::error::LibTpuError::ExternalPjrtProxyLoadFailed`] if opening the
    /// shared library, resolving `GetPjrtApi`, or invoking `GetPjrtApi` fails.
    fn load_external_pjrt_api(
        &self,
        library_path: &libtpu_core::types::ExternalPjrtLibraryPath,
    ) -> libtpu_core::error::LibTpuResult<*const PJRT_Api>;
}

/// Default POSIX (`dlopen` / `dlsym`) implementation of [`DynamicLibraryLoader`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PosixDynamicLibraryLoader;

/// Formats the latest thread-local `dlerror()` string on Unix hosts.
#[cfg(unix)]
fn current_dlerror_string() -> String {
    // SAFETY: `libc::dlerror` requires no arguments and returns either null or a valid C string.
    let err_ptr = unsafe { libc::dlerror() };
    if err_ptr.is_null() {
        String::from("unknown dlopen/dlsym error")
    } else {
        // SAFETY: `err_ptr` is a non-null NUL-terminated string returned by `dlerror()`.
        unsafe { std::ffi::CStr::from_ptr(err_ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

impl DynamicLibraryLoader for PosixDynamicLibraryLoader {
    fn load_external_pjrt_api(
        &self,
        library_path: &libtpu_core::types::ExternalPjrtLibraryPath,
    ) -> libtpu_core::error::LibTpuResult<*const PJRT_Api> {
        #[cfg(unix)]
        {
            let path_display = library_path.as_path().display().to_string();
            let c_path = crate::pjrt_helpers::to_c_string(&path_display);
            // SAFETY: `c_path` is a valid NUL-terminated path; `RTLD_NOW | RTLD_LOCAL` loads symbols locally.
            let handle =
                unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if handle.is_null() {
                return Err(
                    libtpu_core::error::LibTpuError::external_pjrt_proxy_load_failed(
                        path_display,
                        "GetPjrtApi",
                        current_dlerror_string(),
                    ),
                );
            }
            // SAFETY: `handle` is a valid non-null `dlopen` handle and `c"GetPjrtApi"` is NUL-terminated.
            let sym_ptr = unsafe { libc::dlsym(handle, c"GetPjrtApi".as_ptr()) };
            if sym_ptr.is_null() {
                return Err(
                    libtpu_core::error::LibTpuError::external_pjrt_proxy_load_failed(
                        path_display,
                        "GetPjrtApi",
                        current_dlerror_string(),
                    ),
                );
            }
            // SAFETY: `sym_ptr` is the resolved `extern "C" fn() -> *const PJRT_Api` entrypoint.
            let entry_fn: unsafe extern "C" fn() -> *const PJRT_Api =
                unsafe { std::mem::transmute(sym_ptr) };
            // SAFETY: Invoking the external PJRT plugin's `GetPjrtApi()` entrypoint.
            let api_ptr = unsafe { entry_fn() };
            if api_ptr.is_null() {
                return Err(
                    libtpu_core::error::LibTpuError::external_pjrt_proxy_load_failed(
                        path_display,
                        "GetPjrtApi",
                        String::from("external GetPjrtApi() returned NULL"),
                    ),
                );
            }
            Ok(api_ptr)
        }
        #[cfg(not(unix))]
        {
            Err(
                libtpu_core::error::LibTpuError::external_pjrt_proxy_load_failed(
                    library_path.as_path().display().to_string(),
                    "GetPjrtApi",
                    String::from(
                        "POSIX dlopen external PJRT proxy is unavailable on non-Unix targets",
                    ),
                ),
            )
        }
    }
}

/// Resolves the filesystem path of the shared object owning `sym_addr` via `dladdr`.
///
/// # Arguments
///
/// * `sym_addr` - Code or data symbol address to query with `dladdr`.
#[cfg(unix)]
#[must_use]
fn dladdr_path_for_symbol(sym_addr: *const libc::c_void) -> Option<std::path::PathBuf> {
    let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
    // SAFETY: Passing `sym_addr` and writable `Dl_info` to `libc::dladdr`.
    let rc = unsafe { libc::dladdr(sym_addr, info.as_mut_ptr()) };
    if rc == 0 {
        return None;
    }
    // SAFETY: `dladdr` returned non-zero, so `info` and its `dli_fname` C string are initialized.
    let fname = unsafe { std::ffi::CStr::from_ptr(info.assume_init().dli_fname) };
    Some(std::path::PathBuf::from(
        fname.to_string_lossy().into_owned(),
    ))
}

/// Resolves the filesystem path of the currently loaded `libtpu-rs` shared object via `dladdr`.
#[must_use]
pub(crate) fn current_self_library_path() -> Option<std::path::PathBuf> {
    #[cfg(unix)]
    {
        dladdr_path_for_symbol((GetPjrtApi as *const ()).cast::<libc::c_void>())
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Process-wide cache of external `PJRT_TPU_LIBRARY_PATH` `GetPjrtApi` vtable pointers.
static EXTERNAL_PJRT_PROXY_CACHE: std::sync::OnceLock<
    parking_lot::Mutex<std::collections::BTreeMap<std::path::PathBuf, usize>>,
> = std::sync::OnceLock::new();

/// Returns the process-wide external PJRT proxy vtable cache.
fn external_pjrt_proxy_cache()
-> &'static parking_lot::Mutex<std::collections::BTreeMap<std::path::PathBuf, usize>> {
    EXTERNAL_PJRT_PROXY_CACHE
        .get_or_init(|| parking_lot::Mutex::new(std::collections::BTreeMap::new()))
}

/// Resolves the `PJRT_Api` vtable pointer,
///
/// delegating to `PJRT_TPU_LIBRARY_PATH` when set and non-empty while guarding against self-referential `dlopen` loops (`libtpu==0.0.54` `GetTpuPjrtApi`).
///
/// # Arguments
///
/// * `minor_env` - Optional string value of `LIBTPU_PJRT_API_MINOR_VERSION`.
/// * `external_lib_env` - Optional string value of `PJRT_TPU_LIBRARY_PATH`.
/// * `self_lib_path` - Optional filesystem path of the active `libtpu-rs` shared library.
/// * `loader` - [`DynamicLibraryLoader`] implementation used to load external PJRT plugins.
/// * `use_cache` - Whether to consult and populate [`EXTERNAL_PJRT_PROXY_CACHE`].
///
/// # Errors
///
/// Returns [`libtpu_core::error::LibTpuError::ExternalPjrtProxyLoadFailed`] if `external_lib_env`
/// points back to `self_lib_path`, cannot be loaded, lacks `GetPjrtApi`, or returns `NULL`.
pub(crate) fn resolve_pjrt_api_with_proxy(
    minor_env: Option<&str>,
    external_lib_env: Option<&str>,
    self_lib_path: Option<&std::path::Path>,
    loader: &dyn DynamicLibraryLoader,
    use_cache: bool,
) -> libtpu_core::error::LibTpuResult<*const PJRT_Api> {
    let Some(ext_path) =
        external_lib_env.and_then(libtpu_core::types::ExternalPjrtLibraryPath::from_env_value)
    else {
        return Ok(resolve_pjrt_api_for_env(minor_env));
    };
    let trimmed_ext = ext_path.as_path().display().to_string();
    if let Some(self_p) = self_lib_path
        && ext_path.points_to_same_file(self_p)
    {
        return Err(
            libtpu_core::error::LibTpuError::external_pjrt_proxy_load_failed(
                trimmed_ext,
                "GetPjrtApi",
                String::from(
                    "PJRT_TPU_LIBRARY_PATH resolves to libtpu-rs itself (self-dlopen loop prevented)",
                ),
            ),
        );
    }
    let cache_key = ext_path.as_path().to_path_buf();
    if use_cache && let Some(&cached_addr) = external_pjrt_proxy_cache().lock().get(&cache_key) {
        return Ok(cached_addr as *const PJRT_Api);
    }
    let loaded_ptr = loader.load_external_pjrt_api(&ext_path)?;
    if loaded_ptr.is_null() {
        return Err(
            libtpu_core::error::LibTpuError::external_pjrt_proxy_load_failed(
                trimmed_ext,
                "GetPjrtApi",
                String::from("external GetPjrtApi() returned NULL"),
            ),
        );
    }
    if use_cache {
        external_pjrt_proxy_cache()
            .lock()
            .insert(cache_key, loaded_ptr as usize);
    }
    Ok(loaded_ptr)
}

/// Primary PJRT C API entrypoint exported by `libtpu.so` (`GetPjrtApi`).
#[unsafe(no_mangle)]
pub extern "C" fn GetPjrtApi() -> *const PJRT_Api {
    crate::pjrt_helpers::ffi_catch_unwind(std::ptr::null(), || {
        let _ = std::hint::black_box(crate::extensions::last_extension_caller_tag());
        let minor_env = std::env::var("LIBTPU_PJRT_API_MINOR_VERSION").ok();
        let ext_env = std::env::var("PJRT_TPU_LIBRARY_PATH").ok();
        let self_path = current_self_library_path();
        resolve_pjrt_api_with_proxy(
            minor_env.as_deref(),
            ext_env.as_deref(),
            self_path.as_deref(),
            &PosixDynamicLibraryLoader,
            true,
        )
        .unwrap_or(std::ptr::null())
    })
}

/// Returns the ABI version tuple and core primitive defaults.
#[must_use]
pub const fn abi_version_tuple() -> (i32, i32, DeviceAddress, ByteSize, ChipCoordinates) {
    (
        PJRT_API_MAJOR,
        PJRT_API_MINOR,
        DeviceAddress(0),
        ByteSize(PJRT_API_STRUCT_SIZE),
        ChipCoordinates::new(1, 1, 1),
    )
}

/// Unit tests for `PJRT_Api` vtable assembly, minor-version negotiation, and `dlopen` proxy.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
