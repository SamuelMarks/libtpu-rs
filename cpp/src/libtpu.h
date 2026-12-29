/**
 * @file libtpu.h
 * @brief Complete C11 ABI header for `libtpu-rs` exporting `PJRT_Api` (138
 * slots), `LibtpuSdk_Api` (17 slots), `TfTpu_*`, `TpuTopology_*`,
 * `TpuProfiler_*`, `TpuEmbeddingEngine_*`, `TpuDriver_*`, and `libtpu_rs_*`
 * entrypoints.
 */

#ifndef LIBTPU_H_
#define LIBTPU_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Semantic version string for `libtpu-rs` (`"0.0.55"`). */
#define LIBTPU_VERSION_STRING "0.0.55"
/** @brief Major release version component (`0`). */
#define LIBTPU_VERSION_MAJOR 0
/** @brief Minor release version component (`0`). */
#define LIBTPU_VERSION_MINOR 0
/** @brief Patch release version component (`55`). */
#define LIBTPU_VERSION_PATCH 55
/** @brief Exported `PJRT_Api` major version (`0`). */
#define LIBTPU_PJRT_API_MAJOR 0
/** @brief Exported `PJRT_Api` minor version (`120`). */
#define LIBTPU_PJRT_API_MINOR 120
/** @brief Exported `TpuRuntimeAbi` base ABI version (`168` in `0.0.55`). */
#define LIBTPU_RUNTIME_BASE_ABI_VERSION 168

/** @brief Opaque PJRT error handle (`PJRT_Error`). */
typedef struct PJRT_Error PJRT_Error;
/** @brief Opaque PJRT client handle (`PJRT_Client`). */
typedef struct PJRT_Client PJRT_Client;
/** @brief Opaque PJRT device handle (`PJRT_Device`). */
typedef struct PJRT_Device PJRT_Device;
/** @brief Opaque PJRT device description handle (`PJRT_DeviceDescription`). */
typedef struct PJRT_DeviceDescription PJRT_DeviceDescription;
/** @brief Opaque PJRT memory space handle (`PJRT_Memory`). */
typedef struct PJRT_Memory PJRT_Memory;
/** @brief Opaque PJRT executable handle (`PJRT_Executable`). */
typedef struct PJRT_Executable PJRT_Executable;
/** @brief Opaque PJRT loaded executable handle (`PJRT_LoadedExecutable`). */
typedef struct PJRT_LoadedExecutable PJRT_LoadedExecutable;
/** @brief Opaque PJRT buffer handle (`PJRT_Buffer`). */
typedef struct PJRT_Buffer PJRT_Buffer;
/** @brief Opaque PJRT event handle (`PJRT_Event`). */
typedef struct PJRT_Event PJRT_Event;
/** @brief Opaque PJRT topology description handle (`PJRT_TopologyDescription`).
 */
typedef struct PJRT_TopologyDescription PJRT_TopologyDescription;
/** @brief Opaque PJRT copy-to-device stream handle (`PJRT_CopyToDeviceStream`).
 */
typedef struct PJRT_CopyToDeviceStream PJRT_CopyToDeviceStream;
/** @brief Opaque PJRT async H2D transfer manager handle
 * (`PJRT_AsyncHostToDeviceTransferManager`). */
typedef struct PJRT_AsyncHostToDeviceTransferManager
    PJRT_AsyncHostToDeviceTransferManager;
/** @brief Opaque PJRT execution context handle (`PJRT_ExecuteContext`). */
typedef struct PJRT_ExecuteContext PJRT_ExecuteContext;
/** @brief Opaque PJRT async tracking event handle (`PJRT_AsyncTrackingEvent`).
 */
typedef struct PJRT_AsyncTrackingEvent PJRT_AsyncTrackingEvent;
/** @brief Opaque PJRT serialized executable handle
 * (`PJRT_SerializedExecutable`). */
typedef struct PJRT_SerializedExecutable PJRT_SerializedExecutable;
/** @brief Opaque PJRT serialized topology handle (`PJRT_SerializedTopology`).
 */
typedef struct PJRT_SerializedTopology PJRT_SerializedTopology;
/** @brief Opaque LibtpuSdk error handle (`LibtpuSdk_Error`). */
typedef struct LibtpuSdk_Error LibtpuSdk_Error;
/** @brief Opaque LibtpuSdk client handle (`LibtpuSdk_Client`). */
typedef struct LibtpuSdk_Client LibtpuSdk_Client;
/** @brief Opaque LibtpuSdk metric handle (`LibtpuSdk_Metric`). */
typedef struct LibtpuSdk_Metric LibtpuSdk_Metric;
/** @brief Opaque LibtpuSdk runtime status handle (`LibtpuSdk_RuntimeStatus`).
 */
typedef struct LibtpuSdk_RuntimeStatus LibtpuSdk_RuntimeStatus;
/** @brief Opaque TPU status handle (`TpuStatus`). */
typedef struct TpuStatus TpuStatus;
/** @brief Opaque TPU profiler handle (`TpuProfiler`). */
typedef struct TpuProfiler TpuProfiler;
/** @brief Opaque TPU topology handle (`TpuTopology`). */
typedef struct TpuTopology TpuTopology;
/** @brief Opaque TPU core location handle (`TpuCoreLocation`). */
typedef struct TpuCoreLocation TpuCoreLocation;
/** @brief Opaque TPU host location handle (`TpuHostLocation`). */
typedef struct TpuHostLocation TpuHostLocation;
/** @brief Opaque TPU mesh state handle (`TpuMeshState`). */
typedef struct TpuMeshState TpuMeshState;
/** @brief Opaque TPU ordinal selector handle (`TfTpuOrdinalSelector`). */
typedef struct TfTpuOrdinalSelector TfTpuOrdinalSelector;
/** @brief Opaque TPU embedding engine state handle (`TpuEmbeddingEngineState`).
 */
typedef struct TpuEmbeddingEngineState TpuEmbeddingEngineState;
/** @brief Opaque TPU driver handle (`TpuDriver`). */
typedef struct TpuDriver TpuDriver;
/** @brief Opaque PJRT collectives communicator handle
 * (`PJRT_Collectives_Communicator`). */
typedef struct PJRT_Collectives_Communicator PJRT_Collectives_Communicator;
/** @brief Opaque PJRT raw buffer alias handle (`PJRT_RawBuffer`). */
typedef struct PJRT_RawBuffer PJRT_RawBuffer;
/** @brief Opaque PJRT memory layout handle (`PJRT_Layouts_MemoryLayout`). */
typedef struct PJRT_Layouts_MemoryLayout PJRT_Layouts_MemoryLayout;
/** @brief Opaque PJRT multi-slice configuration handle
 * (`PJRT_MultiSlice_Config`). */
typedef struct PJRT_MultiSlice_Config PJRT_MultiSlice_Config;
/** @brief Opaque PJRT ABI version handle (`PJRT_AbiVersion`). */
typedef struct PJRT_AbiVersion PJRT_AbiVersion;
/** @brief Opaque PJRT phase compiler handle (`PJRT_PhaseCompile_Compiler`). */
typedef struct PJRT_PhaseCompile_Compiler PJRT_PhaseCompile_Compiler;
/** @brief Opaque PJRT phase compile C buffer handle
 * (`PJRT_PhaseCompile_C_Buffer`). */
typedef struct PJRT_PhaseCompile_C_Buffer PJRT_PhaseCompile_C_Buffer;
/** @brief Opaque PJRT Megascale client context handle
 * (`PJRT_Megascale_ClientContext`). */
typedef struct PJRT_Megascale_ClientContext PJRT_Megascale_ClientContext;
/** @brief Opaque PJRT executable metadata holder handle
 * (`PJRT_ExecutableMetadata_Handle`). */
typedef struct PJRT_ExecutableMetadata_Handle PJRT_ExecutableMetadata_Handle;
/** @brief Opaque `TpuDriver` compiled program shape handle
 * (`TpuCompiledProgramShape`). */
typedef struct TpuCompiledProgramShape TpuCompiledProgramShape;
/** @brief Opaque `PLUGIN_Profiler` session handle (`PLUGIN_Profiler_Instance`).
 */
typedef struct PLUGIN_Profiler_Instance PLUGIN_Profiler_Instance;
/** @brief Opaque `PLUGIN_Profiler` consumed result handle
 * (`PLUGIN_Profiler_ConsumeResult`). */
typedef struct PLUGIN_Profiler_ConsumeResult PLUGIN_Profiler_ConsumeResult;

/** @brief Void-returning PJRT C API vtable function pointer (`PjrtVoidFn`). */
typedef void (*PjrtVoidFn)(void *args);
/** @brief Error-returning PJRT C API vtable function pointer (`PjrtApiFn`). */
typedef PJRT_Error *(*PjrtApiFn)(void *args);
/** @brief Void-returning LibtpuSdk C API vtable function pointer
 * (`LibtpuSdkVoidFn`). */
typedef void (*LibtpuSdkVoidFn)(void *args);
/** @brief Error-returning LibtpuSdk C API vtable function pointer
 * (`LibtpuSdkFn`). */
typedef LibtpuSdk_Error *(*LibtpuSdkFn)(void *args);

/**
 * @brief Base header for PJRT extension structures (`PJRT_Extension_Base`).
 */
typedef struct PJRT_Extension_Base {
  /** @brief Size of the extension structure in bytes (`struct_size`). */
  size_t struct_size;
  /** @brief Extension type discriminator (`ext_type`). */
  int32_t ext_type;
  /** @brief Explicit 4-byte alignment padding (`pad`). */
  int32_t pad;
  /** @brief Pointer to the next extension in the linked list (`next`). */
  const struct PJRT_Extension_Base *next;
} PJRT_Extension_Base;

/**
 * @brief PJRT API version structure (`PJRT_Api_Version`, 24 bytes).
 */
typedef struct PJRT_Api_Version {
  /** @brief Size of this structure (`24`). */
  size_t struct_size;
  /** @brief Optional extension chain pointer (`NULL`). */
  const PJRT_Extension_Base *extension_start;
  /** @brief Major PJRT version (`0`). */
  int32_t major_version;
  /** @brief Minor PJRT version (`120`). */
  int32_t minor_version;
} PJRT_Api_Version;

/**
 * @brief Complete 1,144-byte `PJRT_Api` vtable returned by `GetPjrtApi()`.
 */
typedef struct PJRT_Api {
  /** @brief Total byte size of `PJRT_Api` (`1144`). */
  size_t struct_size;
  /** @brief Pointer to the first `PJRT_Extension_Base` in the 18-node TPU
   * extension chain. */
  const PJRT_Extension_Base *extension_start;
  /** @brief Embedded 24-byte `PJRT_Api_Version` (`0.120`). */
  PJRT_Api_Version pjrt_api_version;
  /** @brief Slot 1 (`0x028`): `PJRT_Error_Destroy`. */
  PjrtVoidFn pjrt_error_destroy;
  /** @brief Slot 2 (`0x030`): `PJRT_Error_Message`. */
  PjrtVoidFn pjrt_error_message;
  /** @brief Slot 3 (`0x038`): `PJRT_Error_GetCode`. */
  PjrtApiFn pjrt_error_get_code;
  /** @brief Slot 4 (`0x040`): `PJRT_Plugin_Initialize`. */
  PjrtApiFn pjrt_plugin_initialize;
  /** @brief Slot 5 (`0x048`): `PJRT_Plugin_Attributes`. */
  PjrtApiFn pjrt_plugin_attributes;
  /** @brief Slot 6 (`0x050`): `PJRT_Event_Destroy`. */
  PjrtApiFn pjrt_event_destroy;
  /** @brief Slot 7 (`0x058`): `PJRT_Event_IsReady`. */
  PjrtApiFn pjrt_event_is_ready;
  /** @brief Slot 8 (`0x060`): `PJRT_Event_Error`. */
  PjrtApiFn pjrt_event_error;
  /** @brief Slot 9 (`0x068`): `PJRT_Event_Await`. */
  PjrtApiFn pjrt_event_await;
  /** @brief Slot 10 (`0x070`): `PJRT_Event_OnReady`. */
  PjrtApiFn pjrt_event_on_ready;
  /** @brief Slot 11 (`0x078`): `PJRT_Client_Create`. */
  PjrtApiFn pjrt_client_create;
  /** @brief Slot 12 (`0x080`): `PJRT_Client_Destroy`. */
  PjrtApiFn pjrt_client_destroy;
  /** @brief Slot 13 (`0x088`): `PJRT_Client_PlatformName`. */
  PjrtApiFn pjrt_client_platform_name;
  /** @brief Slot 14 (`0x090`): `PJRT_Client_ProcessIndex`. */
  PjrtApiFn pjrt_client_process_index;
  /** @brief Slot 15 (`0x098`): `PJRT_Client_PlatformVersion`. */
  PjrtApiFn pjrt_client_platform_version;
  /** @brief Slot 16 (`0x0a0`): `PJRT_Client_Devices`. */
  PjrtApiFn pjrt_client_devices;
  /** @brief Slot 17 (`0x0a8`): `PJRT_Client_AddressableDevices`. */
  PjrtApiFn pjrt_client_addressable_devices;
  /** @brief Slot 18 (`0x0b0`): `PJRT_Client_LookupDevice`. */
  PjrtApiFn pjrt_client_lookup_device;
  /** @brief Slot 19 (`0x0b8`): `PJRT_Client_LookupAddressableDevice`. */
  PjrtApiFn pjrt_client_lookup_addressable_device;
  /** @brief Slot 20 (`0x0c0`): `PJRT_Client_AddressableMemories`. */
  PjrtApiFn pjrt_client_addressable_memories;
  /** @brief Slot 21 (`0x0c8`): `PJRT_Client_Compile`. */
  PjrtApiFn pjrt_client_compile;
  /** @brief Slot 22 (`0x0d0`): `PJRT_Client_DefaultDeviceAssignment`. */
  PjrtApiFn pjrt_client_default_device_assignment;
  /** @brief Slot 23 (`0x0d8`): `PJRT_Client_BufferFromHostBuffer`. */
  PjrtApiFn pjrt_client_buffer_from_host_buffer;
  /** @brief Slot 24 (`0x0e0`): `PJRT_DeviceDescription_Id`. */
  PjrtApiFn pjrt_device_description_id;
  /** @brief Slot 25 (`0x0e8`): `PJRT_DeviceDescription_ProcessIndex`. */
  PjrtApiFn pjrt_device_description_process_index;
  /** @brief Slot 26 (`0x0f0`): `PJRT_DeviceDescription_Attributes`. */
  PjrtApiFn pjrt_device_description_attributes;
  /** @brief Slot 27 (`0x0f8`): `PJRT_DeviceDescription_Kind`. */
  PjrtApiFn pjrt_device_description_kind;
  /** @brief Slot 28 (`0x100`): `PJRT_DeviceDescription_DebugString`. */
  PjrtApiFn pjrt_device_description_debug_string;
  /** @brief Slot 29 (`0x108`): `PJRT_DeviceDescription_ToString`. */
  PjrtApiFn pjrt_device_description_to_string;
  /** @brief Slot 30 (`0x110`): `PJRT_Device_GetDescription`. */
  PjrtApiFn pjrt_device_get_description;
  /** @brief Slot 31 (`0x118`): `PJRT_Device_IsAddressable`. */
  PjrtApiFn pjrt_device_is_addressable;
  /** @brief Slot 32 (`0x120`): `PJRT_Device_LocalHardwareId`. */
  PjrtApiFn pjrt_device_local_hardware_id;
  /** @brief Slot 33 (`0x128`): `PJRT_Device_AddressableMemories`. */
  PjrtApiFn pjrt_device_addressable_memories;
  /** @brief Slot 34 (`0x130`): `PJRT_Device_DefaultMemory`. */
  PjrtApiFn pjrt_device_default_memory;
  /** @brief Slot 35 (`0x138`): `PJRT_Device_MemoryStats`. */
  PjrtApiFn pjrt_device_memory_stats;
  /** @brief Slot 36 (`0x140`): `PJRT_Memory_Id`. */
  PjrtApiFn pjrt_memory_id;
  /** @brief Slot 37 (`0x148`): `PJRT_Memory_Kind`. */
  PjrtApiFn pjrt_memory_kind;
  /** @brief Slot 38 (`0x150`): `PJRT_Memory_DebugString`. */
  PjrtApiFn pjrt_memory_debug_string;
  /** @brief Slot 39 (`0x158`): `PJRT_Memory_ToString`. */
  PjrtApiFn pjrt_memory_to_string;
  /** @brief Slot 40 (`0x160`): `PJRT_Memory_AddressableByDevices`. */
  PjrtApiFn pjrt_memory_addressable_by_devices;
  /** @brief Slot 41 (`0x168`): `PJRT_Executable_Destroy`. */
  PjrtApiFn pjrt_executable_destroy;
  /** @brief Slot 42 (`0x170`): `PJRT_Executable_Name`. */
  PjrtApiFn pjrt_executable_name;
  /** @brief Slot 43 (`0x178`): `PJRT_Executable_NumReplicas`. */
  PjrtApiFn pjrt_executable_num_replicas;
  /** @brief Slot 44 (`0x180`): `PJRT_Executable_NumPartitions`. */
  PjrtApiFn pjrt_executable_num_partitions;
  /** @brief Slot 45 (`0x188`): `PJRT_Executable_NumOutputs`. */
  PjrtApiFn pjrt_executable_num_outputs;
  /** @brief Slot 46 (`0x190`): `PJRT_Executable_SizeOfGeneratedCodeInBytes`. */
  PjrtApiFn pjrt_executable_size_of_generated_code_in_bytes;
  /** @brief Slot 47 (`0x198`): `PJRT_Executable_GetCostAnalysis`. */
  PjrtApiFn pjrt_executable_get_cost_analysis;
  /** @brief Slot 48 (`0x1a0`): `PJRT_Executable_OutputMemoryKinds`. */
  PjrtApiFn pjrt_executable_output_memory_kinds;
  /** @brief Slot 49 (`0x1a8`): `PJRT_Executable_OptimizedProgram`. */
  PjrtApiFn pjrt_executable_optimized_program;
  /** @brief Slot 50 (`0x1b0`): `PJRT_Executable_Serialize`. */
  PjrtApiFn pjrt_executable_serialize;
  /** @brief Slot 51 (`0x1b8`): `PJRT_LoadedExecutable_Destroy`. */
  PjrtApiFn pjrt_loaded_executable_destroy;
  /** @brief Slot 52 (`0x1c0`): `PJRT_LoadedExecutable_GetExecutable`. */
  PjrtApiFn pjrt_loaded_executable_get_executable;
  /** @brief Slot 53 (`0x1c8`): `PJRT_LoadedExecutable_AddressableDevices`. */
  PjrtApiFn pjrt_loaded_executable_addressable_devices;
  /** @brief Slot 54 (`0x1d0`): `PJRT_LoadedExecutable_Delete`. */
  PjrtApiFn pjrt_loaded_executable_delete;
  /** @brief Slot 55 (`0x1d8`): `PJRT_LoadedExecutable_IsDeleted`. */
  PjrtApiFn pjrt_loaded_executable_is_deleted;
  /** @brief Slot 56 (`0x1e0`): `PJRT_LoadedExecutable_Execute`. */
  PjrtApiFn pjrt_loaded_executable_execute;
  /** @brief Slot 57 (`0x1e8`): `PJRT_Executable_DeserializeAndLoad`. */
  PjrtApiFn pjrt_executable_deserialize_and_load;
  /** @brief Slot 58 (`0x1f0`): `PJRT_LoadedExecutable_Fingerprint`. */
  PjrtApiFn pjrt_loaded_executable_fingerprint;
  /** @brief Slot 59 (`0x1f8`): `PJRT_Buffer_Destroy`. */
  PjrtApiFn pjrt_buffer_destroy;
  /** @brief Slot 60 (`0x200`): `PJRT_Buffer_ElementType`. */
  PjrtApiFn pjrt_buffer_element_type;
  /** @brief Slot 61 (`0x208`): `PJRT_Buffer_Dimensions`. */
  PjrtApiFn pjrt_buffer_dimensions;
  /** @brief Slot 62 (`0x210`): `PJRT_Buffer_UnpaddedDimensions`. */
  PjrtApiFn pjrt_buffer_unpadded_dimensions;
  /** @brief Slot 63 (`0x218`): `PJRT_Buffer_DynamicDimensionIndices`. */
  PjrtApiFn pjrt_buffer_dynamic_dimension_indices;
  /** @brief Slot 64 (`0x220`): `PJRT_Buffer_GetMemoryLayout`. */
  PjrtApiFn pjrt_buffer_get_memory_layout;
  /** @brief Slot 65 (`0x228`): `PJRT_Buffer_OnDeviceSizeInBytes`. */
  PjrtApiFn pjrt_buffer_on_device_size_in_bytes;
  /** @brief Slot 66 (`0x230`): `PJRT_Buffer_Device`. */
  PjrtApiFn pjrt_buffer_device;
  /** @brief Slot 67 (`0x238`): `PJRT_Buffer_Memory`. */
  PjrtApiFn pjrt_buffer_memory;
  /** @brief Slot 68 (`0x240`): `PJRT_Buffer_Delete`. */
  PjrtApiFn pjrt_buffer_delete;
  /** @brief Slot 69 (`0x248`): `PJRT_Buffer_IsDeleted`. */
  PjrtApiFn pjrt_buffer_is_deleted;
  /** @brief Slot 70 (`0x250`): `PJRT_Buffer_CopyToDevice`. */
  PjrtApiFn pjrt_buffer_copy_to_device;
  /** @brief Slot 71 (`0x258`): `PJRT_Buffer_ToHostBuffer`. */
  PjrtApiFn pjrt_buffer_to_host_buffer;
  /** @brief Slot 72 (`0x260`): `PJRT_Buffer_IsOnCpu`. */
  PjrtApiFn pjrt_buffer_is_on_cpu;
  /** @brief Slot 73 (`0x268`): `PJRT_Buffer_ReadyEvent`. */
  PjrtApiFn pjrt_buffer_ready_event;
  /** @brief Slot 74 (`0x270`): `PJRT_Buffer_UnsafePointer`. */
  PjrtApiFn pjrt_buffer_unsafe_pointer;
  /** @brief Slot 75 (`0x278`): `PJRT_Buffer_IncreaseExternalReferenceCount`. */
  PjrtApiFn pjrt_buffer_increase_external_reference_count;
  /** @brief Slot 76 (`0x280`): `PJRT_Buffer_DecreaseExternalReferenceCount`. */
  PjrtApiFn pjrt_buffer_decrease_external_reference_count;
  /** @brief Slot 77 (`0x288`): `PJRT_Buffer_OpaqueDeviceMemoryDataPointer`. */
  PjrtApiFn pjrt_buffer_opaque_device_memory_data_pointer;
  /** @brief Slot 78 (`0x290`): `PJRT_CopyToDeviceStream_Destroy`. */
  PjrtApiFn pjrt_copy_to_device_stream_destroy;
  /** @brief Slot 79 (`0x298`): `PJRT_CopyToDeviceStream_AddChunk`. */
  PjrtApiFn pjrt_copy_to_device_stream_add_chunk;
  /** @brief Slot 80 (`0x2a0`): `PJRT_CopyToDeviceStream_TotalBytes`. */
  PjrtApiFn pjrt_copy_to_device_stream_total_bytes;
  /** @brief Slot 81 (`0x2a8`): `PJRT_CopyToDeviceStream_GranuleSize`. */
  PjrtApiFn pjrt_copy_to_device_stream_granule_size;
  /** @brief Slot 82 (`0x2b0`): `PJRT_CopyToDeviceStream_CurrentBytes`. */
  PjrtApiFn pjrt_copy_to_device_stream_current_bytes;
  /** @brief Slot 83 (`0x2b8`): `PJRT_TopologyDescription_Create`. */
  PjrtApiFn pjrt_topology_description_create;
  /** @brief Slot 84 (`0x2c0`): `PJRT_TopologyDescription_Destroy`. */
  PjrtApiFn pjrt_topology_description_destroy;
  /** @brief Slot 85 (`0x2c8`): `PJRT_TopologyDescription_PlatformName`. */
  PjrtApiFn pjrt_topology_description_platform_name;
  /** @brief Slot 86 (`0x2d0`): `PJRT_TopologyDescription_PlatformVersion`. */
  PjrtApiFn pjrt_topology_description_platform_version;
  /** @brief Slot 87 (`0x2d8`):
   * `PJRT_TopologyDescription_GetDeviceDescriptions`. */
  PjrtApiFn pjrt_topology_description_get_device_descriptions;
  /** @brief Slot 88 (`0x2e0`): `PJRT_TopologyDescription_Serialize`. */
  PjrtApiFn pjrt_topology_description_serialize;
  /** @brief Slot 89 (`0x2e8`): `PJRT_TopologyDescription_Attributes`. */
  PjrtApiFn pjrt_topology_description_attributes;
  /** @brief Slot 90 (`0x2f0`): `PJRT_Compile`. */
  PjrtApiFn pjrt_compile;
  /** @brief Slot 91 (`0x2f8`): `PJRT_Executable_OutputElementTypes`. */
  PjrtApiFn pjrt_executable_output_element_types;
  /** @brief Slot 92 (`0x300`): `PJRT_Executable_OutputDimensions`. */
  PjrtApiFn pjrt_executable_output_dimensions;
  /** @brief Slot 93 (`0x308`): `PJRT_Buffer_CopyToMemory`. */
  PjrtApiFn pjrt_buffer_copy_to_memory;
  /** @brief Slot 94 (`0x310`): `PJRT_Client_CreateViewOfDeviceBuffer`. */
  PjrtApiFn pjrt_client_create_view_of_device_buffer;
  /** @brief Slot 95 (`0x318`): `PJRT_Executable_Fingerprint`. */
  PjrtApiFn pjrt_executable_fingerprint;
  /** @brief Slot 96 (`0x320`): `PJRT_Client_TopologyDescription`. */
  PjrtApiFn pjrt_client_topology_description;
  /** @brief Slot 97 (`0x328`): `PJRT_Executable_GetCompiledMemoryStats`. */
  PjrtApiFn pjrt_executable_get_compiled_memory_stats;
  /** @brief Slot 98 (`0x330`): `PJRT_Memory_Kind_Id`. */
  PjrtApiFn pjrt_memory_kind_id;
  /** @brief Slot 99 (`0x338`): `PJRT_ExecuteContext_Create`. */
  PjrtApiFn pjrt_execute_context_create;
  /** @brief Slot 100 (`0x340`): `PJRT_ExecuteContext_Destroy`. */
  PjrtApiFn pjrt_execute_context_destroy;
  /** @brief Slot 101 (`0x348`): `PJRT_Buffer_CopyRawToHost`. */
  PjrtApiFn pjrt_buffer_copy_raw_to_host;
  /** @brief Slot 102 (`0x350`):
   * `PJRT_AsyncHostToDeviceTransferManager_Destroy`. */
  PjrtApiFn pjrt_async_transfer_manager_destroy;
  /** @brief Slot 103 (`0x358`):
   * `PJRT_AsyncHostToDeviceTransferManager_TransferData`. */
  PjrtApiFn pjrt_async_transfer_manager_transfer_data;
  /** @brief Slot 104 (`0x360`):
   * `PJRT_Client_CreateBuffersForAsyncHostToDevice`. */
  PjrtApiFn pjrt_client_create_buffers_for_async_host_to_device;
  /** @brief Slot 105 (`0x368`):
   * `PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer`. */
  PjrtApiFn pjrt_async_transfer_manager_retrieve_buffer;
  /** @brief Slot 106 (`0x370`): `PJRT_AsyncHostToDeviceTransferManager_Device`.
   */
  PjrtApiFn pjrt_async_transfer_manager_device;
  /** @brief Slot 107 (`0x378`):
   * `PJRT_AsyncHostToDeviceTransferManager_BufferCount`. */
  PjrtApiFn pjrt_async_transfer_manager_buffer_count;
  /** @brief Slot 108 (`0x380`):
   * `PJRT_AsyncHostToDeviceTransferManager_BufferSize`. */
  PjrtApiFn pjrt_async_transfer_manager_buffer_size;
  /** @brief Slot 109 (`0x388`):
   * `PJRT_AsyncHostToDeviceTransferManager_SetBufferError`. */
  PjrtApiFn pjrt_async_transfer_manager_set_buffer_error;
  /** @brief Slot 110 (`0x390`):
   * `PJRT_AsyncHostToDeviceTransferManager_AddMetadata`. */
  PjrtApiFn pjrt_async_transfer_manager_add_metadata;
  /** @brief Slot 111 (`0x398`): `PJRT_Client_DmaMap`. */
  PjrtApiFn pjrt_client_dma_map;
  /** @brief Slot 112 (`0x3a0`): `PJRT_Client_DmaUnmap`. */
  PjrtApiFn pjrt_client_dma_unmap;
  /** @brief Slot 113 (`0x3a8`): `PJRT_Client_CreateUninitializedBuffer`. */
  PjrtApiFn pjrt_client_create_uninitialized_buffer;
  /** @brief Slot 114 (`0x3b0`): `PJRT_Client_UpdateGlobalProcessInfo`. */
  PjrtApiFn pjrt_client_update_global_process_info;
  /** @brief Slot 115 (`0x3b8`): `PJRT_TopologyDescription_Deserialize`. */
  PjrtApiFn pjrt_topology_description_deserialize;
  /** @brief Slot 116 (`0x3c0`): `PJRT_Client_CreateAliasBuffer`. */
  PjrtApiFn pjrt_client_create_alias_buffer;
  /** @brief Slot 117 (`0x3c8`): `PJRT_Client_FulfillAliasBuffer`. */
  PjrtApiFn pjrt_client_fulfill_alias_buffer;
  /** @brief Slot 118 (`0x3d0`): `PJRT_LoadedExecutable_GetDeviceAssignment`. */
  PjrtApiFn pjrt_loaded_executable_get_device_assignment;
  /** @brief Slot 119 (`0x3d8`): `PJRT_Client_CreateErrorBuffer`. */
  PjrtApiFn pjrt_client_create_error_buffer;
  /** @brief Slot 120 (`0x3e0`):
   * `PJRT_AsyncHostToDeviceTransferManager_TransferLiteral`. */
  PjrtApiFn pjrt_async_transfer_manager_transfer_literal;
  /** @brief Slot 121 (`0x3e8`): `PJRT_Buffer_CopyRawToHostFuture`. */
  PjrtApiFn pjrt_buffer_copy_raw_to_host_future;
  /** @brief Slot 122 (`0x3f0`): `PJRT_Device_PoisonExecution`. */
  PjrtApiFn pjrt_device_poison_execution;
  /** @brief Slot 123 (`0x3f8`): `PJRT_Device_CreateAsyncTrackingEvent`. */
  PjrtApiFn pjrt_device_create_async_tracking_event;
  /** @brief Slot 124 (`0x400`): `PJRT_AsyncTrackingEvent_Destroy`. */
  PjrtApiFn pjrt_async_tracking_event_destroy;
  /** @brief Slot 125 (`0x408`): `PJRT_Executable_GetCompileOptions`. */
  PjrtApiFn pjrt_executable_get_compile_options;
  /** @brief Slot 126 (`0x410`): `PJRT_Buffer_DonateWithControlDependency`. */
  PjrtApiFn pjrt_buffer_donate_with_control_dependency;
  /** @brief Slot 127 (`0x418`): `PJRT_Event_Create`. */
  PjrtApiFn pjrt_event_create;
  /** @brief Slot 128 (`0x420`): `PJRT_Event_Set`. */
  PjrtApiFn pjrt_event_set;
  /** @brief Slot 129 (`0x428`): `PJRT_Device_GetAttributes`. */
  PjrtApiFn pjrt_device_get_attributes;
  /** @brief Slot 130 (`0x430`): `PJRT_Client_Load`. */
  PjrtApiFn pjrt_client_load;
  /** @brief Slot 131 (`0x438`):
   * `PJRT_LoadedExecutable_AddressableDeviceLogicalIds`. */
  PjrtApiFn pjrt_loaded_executable_addressable_device_logical_ids;
  /** @brief Slot 132 (`0x440`): `PJRT_Buffer_Bitcast`. */
  PjrtApiFn pjrt_buffer_bitcast;
  /** @brief Slot 133 (`0x448`): `PJRT_Error_ForEachPayload`. */
  PjrtApiFn pjrt_error_for_each_payload;
  /** @brief Slot 134 (`0x450`): `PJRT_TopologyDescription_Fingerprint`. */
  PjrtApiFn pjrt_topology_description_fingerprint;
  /** @brief Slot 135 (`0x458`): `PJRT_Executable_ParameterMemoryKinds`. */
  PjrtApiFn pjrt_executable_parameter_memory_kinds;
  /** @brief Slot 136 (`0x460`): `PJRT_Device_ClearMemoryStats`. */
  PjrtApiFn pjrt_device_clear_memory_stats;
  /** @brief Slot 137 (`0x468`):
   * `PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace`. */
  PjrtApiFn pjrt_topology_description_make_canonical_shape_for_memory_space;
  /** @brief Slot 138 (`0x470`):
   * `PJRT_TopologyDescription_GetMemorySpaceKindIds`. */
  PjrtApiFn pjrt_topology_description_get_memory_space_kind_ids;
} PJRT_Api;

/**
 * @brief Argument structure for `PJRT_Error_Destroy` (`24` bytes).
 */
typedef struct PJRT_Error_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Error handle to destroy. */
  PJRT_Error *error;
} PJRT_Error_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_Error_Message` (`40` bytes).
 */
typedef struct PJRT_Error_Message_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Error handle to query. */
  const PJRT_Error *error;
  /** @brief Output pointer to UTF-8 message bytes. */
  const char *message;
  /** @brief Output byte length of `message`. */
  size_t message_size;
} PJRT_Error_Message_Args;

/**
 * @brief Argument structure for `PJRT_Error_GetCode` (`32` bytes).
 */
typedef struct PJRT_Error_GetCode_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Error handle to query. */
  const PJRT_Error *error;
  /** @brief Output integer status code (`PJRT_Error_Code`). */
  int32_t code;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
} PJRT_Error_GetCode_Args;

/**
 * @brief Program representation passed to `PJRT_Client_Compile` (`48` bytes).
 */
typedef struct PJRT_Program {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Pointer to program code bytes (`MLIR` or `HloModuleProto`). */
  const char *code;
  /** @brief Length of `code` in bytes. */
  size_t code_size;
  /** @brief Format string pointer (`"mlir"`, `"hlo"`, `"hlo_with_config"`). */
  const char *format;
  /** @brief Length of `format` string in bytes. */
  size_t format_size;
} PJRT_Program;

/**
 * @brief Argument structure for `PJRT_Client_Create` (`88` bytes).
 */
typedef struct PJRT_Client_Create_Args {
  /** @brief Size of this struct (`88`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Optional pointer to `PJRT_NamedValue` creation options. */
  const void *create_options;
  /** @brief Number of creation options. */
  size_t num_options;
  /** @brief Optional key-value get callback. */
  const void *kv_get_callback;
  /** @brief User argument for `kv_get_callback`. */
  void *kv_get_user_arg;
  /** @brief Optional key-value put callback. */
  const void *kv_put_callback;
  /** @brief User argument for `kv_put_callback`. */
  void *kv_put_user_arg;
  /** @brief Output created `PJRT_Client*`. */
  PJRT_Client *client;
  /** @brief Optional non-blocking key-value try-get callback. */
  const void *kv_try_get_callback;
  /** @brief User argument for `kv_try_get_callback`. */
  void *kv_try_get_user_arg;
} PJRT_Client_Create_Args;

/**
 * @brief Argument structure for `PJRT_Client_Destroy` (`24` bytes).
 */
typedef struct PJRT_Client_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle to destroy. */
  PJRT_Client *client;
} PJRT_Client_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_Client_Devices` and
 * `PJRT_Client_AddressableDevices` (`40` bytes).
 */
typedef struct PJRT_Client_Devices_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle. */
  PJRT_Client *client;
  /** @brief Output pointer to `PJRT_Device*` array. */
  PJRT_Device *const *devices;
  /** @brief Output number of devices. */
  size_t num_devices;
} PJRT_Client_Devices_Args;

/**
 * @brief Argument structure for `PJRT_Client_LookupDevice` (`40` bytes).
 */
typedef struct PJRT_Client_LookupDevice_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle. */
  PJRT_Client *client;
  /** @brief Target global device ID. */
  int32_t id;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
  /** @brief Output `PJRT_Device*`. */
  PJRT_Device *device;
} PJRT_Client_LookupDevice_Args;

/**
 * @brief Argument structure for `PJRT_Client_Compile` (`56` bytes).
 */
typedef struct PJRT_Client_Compile_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle. */
  PJRT_Client *client;
  /** @brief Input `PJRT_Program*`. */
  const PJRT_Program *program;
  /** @brief Serialized `CompileOptionsProto` bytes pointer. */
  const char *compile_options;
  /** @brief Byte length of `compile_options`. */
  size_t compile_options_size;
  /** @brief Output compiled `PJRT_LoadedExecutable*`. */
  PJRT_LoadedExecutable *executable;
} PJRT_Client_Compile_Args;

/**
 * @brief Argument structure for `PJRT_Client_BufferFromHostBuffer` (`120`
 * bytes).
 */
typedef struct PJRT_Client_BufferFromHostBuffer_Args {
  /** @brief Size of this struct (`120`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle. */
  PJRT_Client *client;
  /** @brief Host data pointer. */
  const void *data;
  /** @brief Element type (`PJRT_Buffer_Type`). */
  int32_t type;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad0;
  /** @brief Dimension sizes array pointer. */
  const int64_t *dims;
  /** @brief Number of dimensions. */
  size_t num_dims;
  /** @brief Optional byte strides array pointer. */
  const int64_t *byte_strides;
  /** @brief Number of byte strides. */
  size_t num_byte_strides;
  /** @brief Host buffer semantics. */
  int32_t host_buffer_semantics;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad1;
  /** @brief Target `PJRT_Device*` (`0x50`). */
  PJRT_Device *device;
  /** @brief Optional target `PJRT_Memory*` (`0x58`). */
  PJRT_Memory *memory;
  /** @brief Optional device memory layout pointer (`0x60`). */
  const void *device_layout;
  /** @brief Output host buffer completion `PJRT_Event*` (`0x68`). */
  PJRT_Event *done_with_host_buffer;
  /** @brief Output created `PJRT_Buffer*` (`0x70`). */
  PJRT_Buffer *buffer;
} PJRT_Client_BufferFromHostBuffer_Args;

/**
 * @brief Key-value property descriptor (`PJRT_NamedValue`, `64` bytes).
 */
typedef struct PJRT_NamedValue {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Property name C string pointer. */
  const char *name;
  /** @brief Property name byte length. */
  size_t name_size;
  /** @brief Value type discriminant (`PJRT_NamedValue_Type`). */
  int32_t value_type;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t kind_pad;
  /** @brief 64-bit union payload (or `float` bit-pattern in low 32 bits). */
  uint64_t value_payload;
  /** @brief Array length when `value_type` is an array type. */
  size_t value_size;
} PJRT_NamedValue;

/**
 * @brief Argument structure for `PJRT_Executable_GetCostAnalysis` (`40` bytes).
 */
typedef struct PJRT_Executable_GetCostAnalysis_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Executable handle. */
  const PJRT_Executable *executable;
  /** @brief Output pointer to `PJRT_NamedValue` array. */
  const void *properties;
  /** @brief Output number of properties. */
  size_t num_properties;
} PJRT_Executable_GetCostAnalysis_Args;

/**
 * @brief Argument structure for `PJRT_Executable_OutputMemoryKinds` (`48`
 * bytes).
 */
typedef struct PJRT_Executable_OutputMemoryKinds_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Executable handle. */
  const PJRT_Executable *executable;
  /** @brief Output number of outputs. */
  size_t num_outputs;
  /** @brief Output array of memory kind C string pointers. */
  const char *const *memory_kinds;
  /** @brief Output array of memory kind string lengths. */
  const size_t *memory_kind_sizes;
} PJRT_Executable_OutputMemoryKinds_Args;

/**
 * @brief Argument structure for `PJRT_Device_GetAttributes` (`56` bytes).
 */
typedef struct PJRT_Device_GetAttributes_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Device handle. */
  const PJRT_Device *device;
  /** @brief Output pointer to `PJRT_NamedValue` array. */
  const void *attributes;
  /** @brief Output number of attributes. */
  size_t num_attributes;
  /** @brief Reserved word 0. */
  size_t reserved0;
  /** @brief Reserved word 1. */
  size_t reserved1;
} PJRT_Device_GetAttributes_Args;

/**
 * @brief Argument structure for `PJRT_Event_Create` (`24` bytes).
 */
typedef struct PJRT_Event_Create_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Output created `PJRT_Event*`. */
  PJRT_Event *event;
} PJRT_Event_Create_Args;

/**
 * @brief Argument structure for `PJRT_Event_Destroy` (`24` bytes).
 */
typedef struct PJRT_Event_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Event handle to destroy. */
  PJRT_Event *event;
} PJRT_Event_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_Event_IsReady` (`32` bytes).
 */
typedef struct PJRT_Event_IsReady_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Event handle. */
  PJRT_Event *event;
  /** @brief Output readiness flag (`bool`). */
  bool is_ready;
  /** @brief Explicit 7-byte alignment padding. */
  uint8_t pad[7];
} PJRT_Event_IsReady_Args;

/**
 * @brief Argument structure for `PJRT_Event_Await` (`24` bytes).
 */
typedef struct PJRT_Event_Await_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Event handle. */
  PJRT_Event *event;
} PJRT_Event_Await_Args;

/**
 * @brief Argument structure for `PJRT_Event_Set` (`48` bytes).
 */
typedef struct PJRT_Event_Set_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Event handle. */
  PJRT_Event *event;
  /** @brief Status code (`0` = OK). */
  int32_t error_code;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
  /** @brief Optional error message pointer. */
  const char *error_message;
  /** @brief Error message byte length. */
  size_t error_message_size;
} PJRT_Event_Set_Args;

/**
 * @brief Callback function pointer for `PJRT_Event_OnReady`
 * (`PJRT_Event_OnReadyCallback`).
 */
typedef void (*PJRT_Event_OnReadyCallback)(PJRT_Error *error, void *user_arg);

/**
 * @brief Argument structure for `PJRT_Event_OnReady` (`40` bytes).
 */
typedef struct PJRT_Event_OnReady_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Event handle. */
  PJRT_Event *event;
  /** @brief Readiness callback function pointer. */
  PJRT_Event_OnReadyCallback callback;
  /** @brief Opaque user argument passed to `callback`. */
  void *user_arg;
} PJRT_Event_OnReady_Args;

/**
 * @brief Argument structure for `PJRT_Executable_OptimizedProgram` (`32`
 * bytes).
 */
typedef struct PJRT_Executable_OptimizedProgram_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Executable handle. */
  const PJRT_Executable *executable;
  /** @brief Output `PJRT_Program*` buffer. */
  PJRT_Program *program;
} PJRT_Executable_OptimizedProgram_Args;

/**
 * @brief Inline 80-byte output layout structure embedded in
 * `PJRT_Buffer_GetMemoryLayout_Args`.
 */
typedef struct PJRT_Buffer_MemoryLayout_Output {
  /** @brief Size of this struct (`80`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Nested `Tiled`/`Strides` sub-struct size (`56` or `32`). */
  size_t sub_struct_size;
  /** @brief Nested `Tiled`/`Strides` sub-struct extension pointer (`NULL`). */
  PJRT_Extension_Base *sub_extension_start;
  /** @brief Minor-to-major dimension ordering or byte strides pointer. */
  const int64_t *minor_to_major;
  /** @brief Number of minor-to-major dimensions or byte strides. */
  size_t minor_to_major_size;
  /** @brief Flattened tile dimensions pointer. */
  const int64_t *tile_dims;
  /** @brief Tile dimension counts array pointer. */
  const size_t *tile_dim_sizes;
  /** @brief Number of tiles. */
  size_t num_tiles;
  /** @brief Layout type discriminant (`0` = `Tiled`, `1` = `Strides`). */
  size_t layout_type;
} PJRT_Buffer_MemoryLayout_Output;

/**
 * @brief Argument structure for `PJRT_Buffer_GetMemoryLayout` (`104` bytes).
 */
typedef struct PJRT_Buffer_GetMemoryLayout_Args {
  /** @brief Size of this struct (`104`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Buffer handle. */
  const PJRT_Buffer *buffer;
  /** @brief Output inline `PJRT_Buffer_MemoryLayout_Output` (`80` bytes). */
  PJRT_Buffer_MemoryLayout_Output layout;
} PJRT_Buffer_GetMemoryLayout_Args;

/**
 * @brief Argument structure for `PJRT_Executable_Serialize` (`56` bytes).
 */
typedef struct PJRT_Executable_Serialize_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Executable handle. */
  const PJRT_Executable *executable;
  /** @brief Output serialized bytes pointer. */
  const char *serialized_bytes;
  /** @brief Output serialized byte length. */
  size_t serialized_bytes_size;
  /** @brief Output `PJRT_SerializedExecutable*`. */
  PJRT_SerializedExecutable *serialized_executable;
  /** @brief Output deleter callback (`void (*)(PJRT_SerializedExecutable*)`).
   */
  void (*serialized_executable_deleter)(PJRT_SerializedExecutable *exec);
} PJRT_Executable_Serialize_Args;

/**
 * @brief Argument structure for `PJRT_Executable_Destroy` (`24` bytes).
 */
typedef struct PJRT_Executable_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Executable handle to destroy. */
  PJRT_Executable *executable;
} PJRT_Executable_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_Executable_NumOutputs` (`32` bytes).
 */
typedef struct PJRT_Executable_NumOutputs_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Executable handle. */
  const PJRT_Executable *executable;
  /** @brief Output number of outputs. */
  size_t num_outputs;
} PJRT_Executable_NumOutputs_Args;

/**
 * @brief Argument structure for `PJRT_Buffer_UnsafePointer` (`32` bytes).
 */
typedef struct PJRT_Buffer_UnsafePointer_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Buffer handle. */
  const PJRT_Buffer *buffer;
  /** @brief Output raw device buffer address (`uintptr_t`). */
  uintptr_t buffer_pointer;
} PJRT_Buffer_UnsafePointer_Args;

/**
 * @brief Argument structure for `PJRT_Buffer_OpaqueDeviceMemoryDataPointer`
 * (`32` bytes).
 */
typedef struct PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Buffer handle. */
  const PJRT_Buffer *buffer;
  /** @brief Output opaque device memory data pointer (`void*`). */
  void *device_memory_ptr;
} PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args;

/**
 * @brief Argument structure for `PJRT_LoadedExecutable_Destroy` (`24` bytes).
 */
typedef struct PJRT_LoadedExecutable_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Loaded executable handle to destroy. */
  PJRT_LoadedExecutable *executable;
} PJRT_LoadedExecutable_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_LoadedExecutable_GetExecutable` (`32`
 * bytes).
 */
typedef struct PJRT_LoadedExecutable_GetExecutable_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Loaded executable handle. */
  const PJRT_LoadedExecutable *loaded_executable;
  /** @brief Output `PJRT_Executable*`. */
  PJRT_Executable *executable;
} PJRT_LoadedExecutable_GetExecutable_Args;

/**
 * @brief Argument structure for `PJRT_LoadedExecutable_AddressableDevices`
 * (`40` bytes).
 */
typedef struct PJRT_LoadedExecutable_AddressableDevices_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Loaded executable handle. */
  const PJRT_LoadedExecutable *executable;
  /** @brief Output array of addressable `PJRT_Device*` pointers. */
  PJRT_Device *const *addressable_devices;
  /** @brief Output number of addressable devices. */
  size_t num_addressable_devices;
} PJRT_LoadedExecutable_AddressableDevices_Args;

/**
 * @brief Argument structure for `PJRT_LoadedExecutable_Execute` (`80` bytes).
 */
typedef struct PJRT_LoadedExecutable_Execute_Args {
  /** @brief Size of this struct (`80`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Loaded executable handle. */
  PJRT_LoadedExecutable *executable;
  /** @brief Optional `PJRT_ExecuteOptions*`. */
  const void *options;
  /** @brief Per-device input buffer lists (`[num_devices][num_args]`). */
  const PJRT_Buffer *const *const *argument_lists;
  /** @brief Number of devices to execute across. */
  size_t num_devices;
  /** @brief Number of input arguments per device. */
  size_t num_args;
  /** @brief Per-device output buffer lists (`[num_devices][num_outputs]`). */
  PJRT_Buffer **const *output_lists;
  /** @brief Optional per-device completion events array (`PJRT_Event**`). */
  PJRT_Event **device_complete_events;
  /** @brief Optional single target `PJRT_Device*` for portable execution. */
  PJRT_Device *execute_device;
} PJRT_LoadedExecutable_Execute_Args;

/**
 * @brief Argument structure for `PJRT_Executable_DeserializeAndLoad` (`64`
 * bytes).
 */
typedef struct PJRT_Executable_DeserializeAndLoad_Args {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle. */
  PJRT_Client *client;
  /** @brief Serialized executable bytes pointer. */
  const char *serialized_executable;
  /** @brief Byte length of `serialized_executable`. */
  size_t serialized_executable_size;
  /** @brief Output loaded `PJRT_LoadedExecutable*`. */
  PJRT_LoadedExecutable *loaded_executable;
  /** @brief Optional overridden compile options pointer. */
  const char *overridden_serialized_compile_options;
  /** @brief Byte length of `overridden_serialized_compile_options`. */
  size_t overridden_serialized_compile_options_size;
} PJRT_Executable_DeserializeAndLoad_Args;

/**
 * @brief Argument structure for `PJRT_LoadedExecutable_Fingerprint` (`40`
 * bytes).
 */
typedef struct PJRT_LoadedExecutable_Fingerprint_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Loaded executable handle. */
  PJRT_LoadedExecutable *executable;
  /** @brief Output fingerprint string pointer. */
  const char *executable_fingerprint;
  /** @brief Output fingerprint string length. */
  size_t executable_fingerprint_size;
} PJRT_LoadedExecutable_Fingerprint_Args;

/**
 * @brief Argument structure for `PJRT_Buffer_Destroy` (`24` bytes).
 */
typedef struct PJRT_Buffer_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Buffer handle to destroy. */
  PJRT_Buffer *buffer;
} PJRT_Buffer_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_Buffer_ElementType` (`32` bytes).
 */
typedef struct PJRT_Buffer_ElementType_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Buffer handle. */
  const PJRT_Buffer *buffer;
  /** @brief Output element type (`PJRT_Buffer_Type`). */
  int32_t type;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
} PJRT_Buffer_ElementType_Args;

/**
 * @brief Argument structure for `PJRT_Buffer_Dimensions` (`40` bytes).
 */
typedef struct PJRT_Buffer_Dimensions_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Buffer handle. */
  const PJRT_Buffer *buffer;
  /** @brief Output dimension sizes array pointer. */
  const int64_t *dims;
  /** @brief Output number of dimensions. */
  size_t num_dims;
} PJRT_Buffer_Dimensions_Args;

/**
 * @brief Argument structure for `PJRT_Buffer_CopyToDevice` (`40` bytes).
 */
typedef struct PJRT_Buffer_CopyToDevice_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Source buffer handle. */
  PJRT_Buffer *buffer;
  /** @brief Destination device handle. */
  PJRT_Device *dst_device;
  /** @brief Output copied `PJRT_Buffer*`. */
  PJRT_Buffer *dst_buffer;
} PJRT_Buffer_CopyToDevice_Args;

/**
 * @brief Argument structure for `PJRT_Buffer_ToHostBuffer` (`56` bytes).
 */
typedef struct PJRT_Buffer_ToHostBuffer_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Source `PJRT_Buffer*`. */
  const PJRT_Buffer *src;
  /** @brief Optional host layout pointer. */
  const void *host_layout;
  /** @brief Destination host buffer pointer (or `NULL` to query size). */
  void *dst;
  /** @brief Destination host buffer byte size. */
  size_t dst_size;
  /** @brief Output completion `PJRT_Event*`. */
  PJRT_Event *event;
} PJRT_Buffer_ToHostBuffer_Args;

/**
 * @brief Complete 144-byte `LibtpuSdk_Api` vtable returned by
 * `GetLibtpuSdkApi()`.
 */
typedef struct LibtpuSdk_Api {
  /** @brief Packed version header (`0x0000000100000000`). */
  uint64_t version_header;
  /** @brief Slot 1 (`0x08`): `LibtpuSdk_Error_GetMessage` (returns `void`). */
  LibtpuSdkVoidFn error_get_message;
  /** @brief Slot 2 (`0x10`): `LibtpuSdk_Error_Destroy` (returns `void`). */
  LibtpuSdkVoidFn error_destroy;
  /** @brief Slot 3 (`0x18`): `LibtpuSdk_Error_GetCode`. */
  LibtpuSdkFn error_get_code;
  /** @brief Slot 4 (`0x20`): `LibtpuSdk_Client_Create`. */
  LibtpuSdkFn client_create;
  /** @brief Slot 5 (`0x28`): `LibtpuSdk_Client_Destroy`. */
  LibtpuSdkFn client_destroy;
  /** @brief Slot 6 (`0x30`): `LibtpuSdk_GetChipCoordinates`. */
  LibtpuSdkFn get_chip_coordinates;
  /** @brief Slot 7 (`0x38`): `LibtpuSdk_GetHostName`. */
  LibtpuSdkFn get_host_name;
  /** @brief Slot 8 (`0x40`): `LibtpuSdk_GetChipIndex`. */
  LibtpuSdkFn get_chip_index;
  /** @brief Slot 9 (`0x48`): `LibtpuSdk_GetCartesianCoordinates`. */
  LibtpuSdkFn get_cartesian_coordinates;
  /** @brief Slot 10 (`0x50`): `LibtpuSdk_GetMetric`. */
  LibtpuSdkFn get_metric;
  /** @brief Slot 11 (`0x58`): `LibtpuSdk_GetMetricDescription`. */
  LibtpuSdkFn get_metric_description;
  /** @brief Slot 12 (`0x60`): `LibtpuSdk_GetMetricValues`. */
  LibtpuSdkFn get_metric_values;
  /** @brief Slot 13 (`0x68`): `LibtpuSdk_GetRuntimeStatus`. */
  LibtpuSdkFn get_runtime_status;
  /** @brief Slot 14 (`0x70`): `LibtpuSdk_RuntimeStatus_GetCoreStateSummary`. */
  LibtpuSdkFn runtime_status_get_core_state_summary;
  /** @brief Slot 15 (`0x78`): `LibtpuSdk_RuntimeStatus_Destroy`. */
  LibtpuSdkFn runtime_status_destroy;
  /** @brief Slot 16 (`0x80`): `LibtpuSdk_RegisterDebugCallback`. */
  LibtpuSdkFn register_debug_callback;
  /** @brief Slot 17 (`0x88`): `LibtpuSdk_UnregisterDebugCallback`. */
  LibtpuSdkFn unregister_debug_callback;
} LibtpuSdk_Api;

/**
 * @brief Argument structure for `LibtpuSdk_Error_Destroy` (`8` bytes).
 */
typedef struct LibtpuSdk_Error_Destroy_Args {
  /** @brief Input `LibtpuSdk_Error*` handle to destroy. */
  LibtpuSdk_Error *error;
} LibtpuSdk_Error_Destroy_Args;

/**
 * @brief Argument structure for `LibtpuSdk_Client_Create` and
 * `LibtpuSdk_Client_Destroy` (`8` bytes).
 */
typedef struct LibtpuSdk_Client_Args {
  /** @brief In/out `LibtpuSdk_Client*` handle. */
  LibtpuSdk_Client *client;
} LibtpuSdk_Client_Args;

/**
 * @brief C-ABI structure representing a chip coordinate entry in
 * `LibtpuSdk_GetChipCoordinates` (`48` bytes).
 */
typedef struct LibtpuSdk_ChipLocationToCoordinates {
  /** @brief Pointer to null-terminated UTF-8 hostname string. */
  const char *host_name_ptr;
  /** @brief Byte length of hostname string. */
  size_t host_name_len;
  /** @brief Zero-based chip index on the host tray. */
  int32_t chip_index;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
  /** @brief 3D Cartesian coordinates `[x, y, z]`. */
  int64_t coordinates[3];
} LibtpuSdk_ChipLocationToCoordinates;

/**
 * @brief Argument structure for `LibtpuSdk_GetChipCoordinates` (`24` bytes).
 */
typedef struct LibtpuSdk_GetChipCoordinates_Args {
  /** @brief Input `LibtpuSdk_Client*`. */
  LibtpuSdk_Client *client;
  /** @brief Output pointer to `LibtpuSdk_ChipLocationToCoordinates` array. */
  const LibtpuSdk_ChipLocationToCoordinates *coords;
  /** @brief Output number of chip coordinate entries. */
  size_t num_coords;
} LibtpuSdk_GetChipCoordinates_Args;

/**
 * @brief Argument structure for `LibtpuSdk_GetMetric` (`24` bytes).
 */
typedef struct LibtpuSdk_GetMetric_Args {
  /** @brief Input `LibtpuSdk_Client*`. */
  LibtpuSdk_Client *client;
  /** @brief Null-terminated metric name string. */
  const char *metric_name;
  /** @brief Output `LibtpuSdk_Metric*` handle. */
  LibtpuSdk_Metric *metric;
} LibtpuSdk_GetMetric_Args;

/**
 * @brief Argument structure for `LibtpuSdk_GetMetricValues` (`24` bytes).
 */
typedef struct LibtpuSdk_GetMetricValues_Args {
  /** @brief Input `const LibtpuSdk_Metric*` handle. */
  const LibtpuSdk_Metric *metric;
  /** @brief Output pointer to array of metric values. */
  const char *const *values;
  /** @brief Output number of values. */
  size_t num_values;
} LibtpuSdk_GetMetricValues_Args;

/**
 * @brief Argument structure for `LibtpuSdk_GetRuntimeStatus` (`24` bytes).
 */
typedef struct LibtpuSdk_GetRuntimeStatus_Args {
  /** @brief Input `LibtpuSdk_Client*`. */
  LibtpuSdk_Client *client;
  /** @brief Flag requesting HLO metadata. */
  bool include_hlo_info;
  /** @brief Explicit 7-byte alignment padding. */
  uint8_t pad[7];
  /** @brief Output `LibtpuSdk_RuntimeStatus*`. */
  LibtpuSdk_RuntimeStatus *status;
} LibtpuSdk_GetRuntimeStatus_Args;

/**
 * @brief Argument structure for `LibtpuSdk_RuntimeStatus_GetCoreStateSummary`
 * (`24` bytes).
 */
typedef struct LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args {
  /** @brief Input `LibtpuSdk_RuntimeStatus*`. */
  const LibtpuSdk_RuntimeStatus *status;
  /** @brief Output summary string pointer. */
  const char *summary;
  /** @brief Output summary string byte length. */
  size_t summary_size;
} LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args;

/**
 * @brief Argument structure for `LibtpuSdk_RuntimeStatus_Destroy` (`8` bytes).
 */
typedef struct LibtpuSdk_RuntimeStatus_Destroy_Args {
  /** @brief `LibtpuSdk_RuntimeStatus*` to destroy. */
  LibtpuSdk_RuntimeStatus *status;
} LibtpuSdk_RuntimeStatus_Destroy_Args;

/**
 * @brief Argument structure for `LibtpuSdk_RegisterDebugCallback` (`32` bytes).
 */
typedef struct LibtpuSdk_RegisterDebugCallback_Args {
  /** @brief Input `LibtpuSdk_Client*`. */
  LibtpuSdk_Client *client;
  /** @brief Callback function pointer (`void (*)(void*)`). */
  const void *callback;
  /** @brief Opaque user context pointer. */
  void *user_data;
  /** @brief Output registered callback ID (`int64_t`). */
  int64_t callback_id;
} LibtpuSdk_RegisterDebugCallback_Args;

/**
 * @brief Argument structure for `LibtpuSdk_UnregisterDebugCallback` (`16`
 * bytes).
 */
typedef struct LibtpuSdk_UnregisterDebugCallback_Args {
  /** @brief Input `LibtpuSdk_Client*`. */
  LibtpuSdk_Client *client;
  /** @brief Callback ID to unregister. */
  int64_t callback_id;
} LibtpuSdk_UnregisterDebugCallback_Args;

/**
 * @brief Invokes all registered debug callbacks on `client`
 * (`LibtpuSdk_TriggerDebugCallbacks`).
 * @param client Pointer to `LibtpuSdk_Client`.
 * @return Number of invoked callbacks (`0` if `client` is `NULL`).
 */
size_t LibtpuSdk_TriggerDebugCallbacks(const LibtpuSdk_Client *client);

/**
 * @brief Status structure returned by `libtpu_rs_*` C FFI functions.
 */
typedef struct LibTpuCStatus {
  /** @brief Status code (`0` = OK, non-zero = `PjrtErrorCode`). */
  int32_t code;
  /** @brief Heap-allocated null-terminated error message (or `NULL` when `code
   * == 0`). */
  char *message;
} LibTpuCStatus;

/**
 * @brief Returns a pointer to the static 1,144-byte `PJRT_Api` vtable.
 * @return Pointer to the static `PJRT_Api` table.
 */
const PJRT_Api *GetPjrtApi(void);

/**
 * @brief Returns a pointer to the static 144-byte `LibtpuSdk_Api` vtable.
 * @return Pointer to the static `LibtpuSdk_Api` table.
 */
const LibtpuSdk_Api *GetLibtpuSdkApi(void);

/**
 * @brief Native CPython extension entrypoint exported by `sdk.so`
 * (`PyInit_sdk`).
 * @return Pointer to the static `LibtpuSdk_Api` table.
 */
const LibtpuSdk_Api *PyInit_sdk(void);

/**
 * @brief Returns a pointer to the global `TpuTopology` singleton
 * (`TpuUtil_GetTopologyPtr`).
 * @return Pointer to the singleton `TpuTopology`.
 */
const TpuTopology *TpuUtil_GetTopologyPtr(void);

/**
 * @brief Returns the XLA minor-dimension alignment pad size
 * (`TpuUtil_GetXlaPadSizeFromTpuTopology`).
 * @return XLA pad size (`128`).
 */
int32_t TpuUtil_GetXlaPadSizeFromTpuTopology(void);

/**
 * @brief Returns the number of logical devices per host
 * (`TpuTopology_LogicalDevicesPerHost`).
 * @param topo Pointer to `TpuTopology`.
 * @param core_type Core type discriminant (`0` = `kTensorCore`, `1` =
 * `kSparseCoreV0`).
 * @return Number of logical devices per host.
 */
int32_t TpuTopology_LogicalDevicesPerHost(const TpuTopology *topo,
                                          int32_t core_type);

/**
 * @brief Returns the X chip mesh bound (`TpuTopology_ChipBounds_X`).
 * @param topo Pointer to `TpuTopology`.
 * @return X mesh bound.
 */
int32_t TpuTopology_ChipBounds_X(const TpuTopology *topo);

/**
 * @brief Returns the Y chip mesh bound (`TpuTopology_ChipBounds_Y`).
 * @param topo Pointer to `TpuTopology`.
 * @return Y mesh bound.
 */
int32_t TpuTopology_ChipBounds_Y(const TpuTopology *topo);

/**
 * @brief Returns the Z chip mesh bound (`TpuTopology_ChipBounds_Z`).
 * @param topo Pointer to `TpuTopology`.
 * @return Z mesh bound.
 */
int32_t TpuTopology_ChipBounds_Z(const TpuTopology *topo);

/**
 * @brief Returns the `TpuVersionEnum` integer of the topology
 * (`TpuTopology_Version`).
 * @param topo Pointer to `TpuTopology`.
 * @return TPU version integer.
 */
int32_t TpuTopology_Version(const TpuTopology *topo);

/**
 * @brief Parameter structure for `TFNPD_InitPlugin` (`40` bytes).
 */
typedef struct TFNPD_PluginParams {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Private pointer (`NULL`). */
  void *priv_data;
  /** @brief Output device type C string (`"TPU"`). */
  const char *device_type;
  /** @brief Output compilation device name C string (`"XLA_TPU_JIT"`). */
  const char *compilation_device_name;
  /** @brief Output priority (`55`). */
  int32_t priority;
  /** @brief Output pluggable device flag (`false` in `0.0.55`). */
  bool is_pluggable_device;
  /** @brief Output on-demand PJRT compile flag (`true`). */
  bool use_pjrt_on_demand_compile;
  /** @brief Explicit 2-byte padding. */
  uint16_t pad;
} TFNPD_PluginParams;

/** @brief Opaque handle for `TFNPD_DeviceEvent`. */
typedef struct TFNPD_DeviceEvent TFNPD_DeviceEvent;

/** @brief Opaque handle for `TFNPD_DeviceAllocator`. */
typedef struct TFNPD_DeviceAllocator TFNPD_DeviceAllocator;

/** @brief Opaque handle for `TFNPD_DeviceContext`. */
typedef struct TFNPD_DeviceContext TFNPD_DeviceContext;

struct XLA_Shape;

/**
 * @brief `176`-byte (`0xb0`) `TFNPD_Api` vtable returned by `TFNPD_InitPlugin`
 * in `libtpu==0.0.55`.
 */
typedef struct TFNPD_Api {
  /** @brief Size of this struct (`176`). */
  size_t struct_size;
  /** @brief Private pointer (`NULL`). */
  void *priv_data;
  /** @brief Slot `0x10`: `TFNPD_NewDeviceEvent`. */
  TFNPD_DeviceEvent *(*tfnpd_new_device_event)(void);
  /** @brief Slot `0x18`: `TFNPD_DeviceEventAwait`. */
  void (*tfnpd_device_event_await)(TFNPD_DeviceEvent *event, TpuStatus *status);
  /** @brief Slot `0x20`: `TFNPD_DeviceEventIsReady`. */
  bool (*tfnpd_device_event_is_ready)(TFNPD_DeviceEvent *event);
  /** @brief Slot `0x28`: `TFNPD_DeviceEventAndThen`. */
  void (*tfnpd_device_event_and_then)(TFNPD_DeviceEvent *event,
                                      void (*callback)(void *), void *user_arg);
  /** @brief Slot `0x30`: `TFNPD_DeviceEventDelete`. */
  void (*tfnpd_device_event_delete)(TFNPD_DeviceEvent *event);
  /** @brief Slot `0x38`: `TFNPD_DeviceAllocatorCreate`. */
  TFNPD_DeviceAllocator *(*tfnpd_device_allocator_create)(
      int32_t device_ordinal);
  /** @brief Slot `0x40`: `TFNPD_DeviceAllocateRaw`. */
  void *(*tfnpd_device_allocate_raw)(TFNPD_DeviceAllocator *allocator,
                                     size_t alignment, size_t num_bytes);
  /** @brief Slot `0x48`: `TFNPD_DeviceDeallocateRaw`. */
  void (*tfnpd_device_deallocate_raw)(TFNPD_DeviceAllocator *allocator,
                                      void *ptr);
  /** @brief Slot `0x50`: `TFNPD_DeviceAllocatorName`. */
  const char *(*tfnpd_device_allocator_name)(TFNPD_DeviceAllocator *allocator);
  /** @brief Slot `0x58`: `TFNPD_DeviceAllocatorAllocatesOpaqueHandle`. */
  bool (*tfnpd_device_allocator_allocates_opaque_handle)(
      TFNPD_DeviceAllocator *allocator);
  /** @brief Slot `0x60`: `TFNPD_DeviceAllocatorDelete`. */
  void (*tfnpd_device_allocator_delete)(TFNPD_DeviceAllocator *allocator);
  /** @brief Slot `0x68`: `TFNPD_DeviceContextCreate`. */
  TFNPD_DeviceContext *(*tfnpd_device_context_create)(int32_t device_ordinal);
  /** @brief Slot `0x70`: `TFNPD_DeviceContextDelete`. */
  void (*tfnpd_device_context_delete)(TFNPD_DeviceContext *ctx);
  /** @brief Slot `0x78`: `TFNPD_DeviceTensorToHostTensor`. */
  TFNPD_DeviceEvent *(*tfnpd_device_tensor_to_host_tensor)(
      TFNPD_DeviceContext *ctx, const void *device_tensor, void *cpu_tensor,
      TpuStatus *status);
  /** @brief Slot `0x80`: `TFNPD_HostTensorToDeviceTensor`. */
  TFNPD_DeviceEvent *(*tfnpd_host_tensor_to_device_tensor)(
      TFNPD_DeviceContext *ctx, const void *cpu_tensor, void *device_tensor,
      TpuStatus *status);
  /** @brief Slot `0x88`: `TFNPD_SameDeviceTensorCopy`. */
  TFNPD_DeviceEvent *(*tfnpd_same_device_tensor_copy)(TFNPD_DeviceContext *ctx);
  /** @brief Slot `0x90`: Optional `TF_Tensor` -> `PJRT_Buffer` bridge (`NULL`).
   */
  const void *tfnpd_create_pjrt_buffer_from_tensor;
  /** @brief Slot `0x98`: `TFNPD_XlaShapeToDeviceShapeRepresentation`. */
  void (*tfnpd_xla_shape_to_device_shape_representation)(
      struct XLA_Shape *serialized_xla_shape, int32_t data_type,
      bool use_fast_memory, int32_t layout_preference,
      struct XLA_Shape *out_xla_shape, TpuStatus *status);
  /** @brief Slot `0xa0`: `TFNPD_GetDeviceCount`. */
  int32_t (*tfnpd_get_device_count)(TpuStatus *status);
  /** @brief Slot `0xa8`: `TFNPD_InitPluginInternalDeviceStates`. */
  void (*tfnpd_init_plugin_internal_device_states)(TpuStatus *status);
} TFNPD_Api;

/**
 * @brief Parameter structure for `TfTpu_GetTpuPartitionedCallParams` (`24`
 * bytes).
 */
typedef struct TpuPartitionedCall_Params {
  /** @brief Input shape optimization flag. */
  bool input_shape_opt;
  /** @brief Tensor packing flag. */
  bool group_tensors_for_packing;
  /** @brief Explicit 2-byte padding. */
  uint16_t pad0;
  /** @brief Minimum input tensors for packing. */
  int32_t minimum_input_tensors_packing;
  /** @brief Minimum output tensors for packing. */
  int32_t minimum_output_tensors_packing;
  /** @brief Automatic XLA input sharding flag. */
  bool enable_auto_xla_input_sharding;
  /** @brief Explicit 3-byte padding. */
  uint8_t pad1[3];
  /** @brief Automatic XLA input sharding dimension. */
  int32_t auto_xla_input_sharding_dim;
  /** @brief Scoped allocator flag. */
  bool scoped_allocator_for_tpu_anned_call;
  /** @brief Explicit 3-byte padding. */
  uint8_t pad2[3];
} TpuPartitionedCall_Params;

/**
 * @brief XLA shape structure for `TpuTransferManager_GetInfeedLayout` (`96`
 * bytes).
 */
typedef struct XLA_Shape {
  /** @brief Element type (`int32_t`). */
  int32_t element_type;
  /** @brief Rank (`int32_t`). */
  int32_t rank;
  /** @brief Dimensions array pointer. */
  const int64_t *dimensions;
  /** @brief Minor-to-major ordering (`int64_t[8]`). */
  int64_t minor_to_major[8];
  /** @brief Tile dimensions (`int64_t[2]`). */
  int64_t tile_dims[2];
} XLA_Shape;

/**
 * @brief Parameter structure for `TpuEmbeddingEngine_ExecutePartitioner` (`56`
 * bytes).
 */
typedef struct TpuEmbeddingEngine_Params {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Reserved private pointer (`NULL`). */
  void *priv_data;
  /** @brief Input config or table bytes pointer. */
  const char *input_bytes;
  /** @brief Input byte length or parameter count. */
  size_t input_size;
  /** @brief Output size pointer. */
  size_t *output_size;
  /** @brief Output buffer pointer. */
  char **output_bytes;
  /** @brief Optional status pointer. */
  TpuStatus *status;
} TpuEmbeddingEngine_Params;

/**
 * @brief Initializes the legacy TensorFlow TPU driver (`TfTpu_Initialize`).
 * @param init_library Whether to initialize the underlying driver library.
 * @param num_args Number of CLI string arguments in `args`.
 * @param args Optional array of CLI string pointers.
 */
void TfTpu_Initialize(bool init_library, int32_t num_args,
                      const char *const *args);

/**
 * @brief Initializes the TensorFlow NextPluggableDevice plugin
 * (`TFNPD_InitPlugin`).
 * @param params Pointer to `TFNPD_PluginParams` structure.
 * @param status Optional `TpuStatus*` pointer.
 * @return Pointer to the static `176`-byte `TFNPD_Api` vtable (or `NULL` if
 * `params` is null).
 */
const TFNPD_Api *TFNPD_InitPlugin(TFNPD_PluginParams *params,
                                  TpuStatus *status);

/**
 * @brief Queries TPU partitioned call runtime parameters
 * (`TfTpu_GetTpuPartitionedCallParams`).
 * @param params Pointer to `TpuPartitionedCall_Params` structure.
 * @return `0` on success, `-1` if `params` is null.
 */
int32_t TfTpu_GetTpuPartitionedCallParams(TpuPartitionedCall_Params *params);

/**
 * @brief Computes on-device TPU infeed layout
 * (`TpuTransferManager_GetInfeedLayout`).
 * @param host_shape Input host `XLA_Shape` pointer.
 * @param infeed_shape Output on-device `XLA_Shape` pointer.
 * @return `0` on success, `-1` if either pointer is null.
 */
int32_t TpuTransferManager_GetInfeedLayout(const XLA_Shape *host_shape,
                                           XLA_Shape *infeed_shape);

/**
 * @brief Queries SparseCore max IDs and uniques per partition
 * (`SparseCore_GetMaxIdsAndUniques`).
 * @param table_name Null-terminated embedding table name.
 * @param num_samples_per_sparse_core Batch samples per SparseCore.
 * @param feature_width Embedding feature width.
 * @param max_ids_per_partition Output pointer receiving max IDs per partition.
 * @param max_unique_ids_per_partition Output pointer receiving max unique IDs
 * per partition.
 * @param status Optional `TpuStatus*` pointer.
 * @return `128` on success, `-1` if any required pointer is null.
 */
int64_t SparseCore_GetMaxIdsAndUniques(const char *table_name,
                                       int64_t num_samples_per_sparse_core,
                                       int64_t feature_width,
                                       int64_t *max_ids_per_partition,
                                       int64_t *max_unique_ids_per_partition,
                                       TpuStatus *status);

/**
 * @brief Executes the TPU embedding partitioner
 * (`TpuEmbeddingEngine_ExecutePartitioner`).
 * @param params Pointer to `TpuEmbeddingEngine_Params` structure.
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t
TpuEmbeddingEngine_ExecutePartitioner(TpuEmbeddingEngine_Params *params);

/**
 * @brief TensorFlow kernel initialization hook (`TF_InitKernel`).
 * @return `0` on success.
 */
int32_t TF_InitKernel(void);

/**
 * @brief Configures global TPU topology array state
 * (`SetGlobalTPUArrayOp_DoWork`).
 * @param topology_len Length of `topology_proto` in bytes.
 * @param topology_proto Serialized `TpuTopologyArgsProto` bytes.
 * @param status Optional `TpuStatus*` pointer.
 * @return `0` on success, `-1` if `topology_proto` is null when `topology_len >
 * 0`.
 */
int32_t SetGlobalTPUArrayOp_DoWork(size_t topology_len,
                                   const char *topology_proto,
                                   TpuStatus *status);

/**
 * @brief Initializes global mesh state for distributed TensorFlow TPU execution
 * (`InitializeCreateMeshGlobalState`).
 * @param mesh_state_len Byte length of `mesh_state_proto`.
 * @param mesh_state_proto Pointer to serialized mesh state bytes (or null).
 * @param status Optional `TpuStatus*` pointer.
 * @return `0` on success, `-1` if `mesh_state_proto` is null when
 * `mesh_state_len > 0`.
 */
int32_t InitializeCreateMeshGlobalState(size_t mesh_state_len,
                                        const char *mesh_state_proto,
                                        TpuStatus *status);

/**
 * @brief Configures a distributed TensorFlow TPU cluster
 * (`ConfigureDistributedTpuOp_DoWork`).
 * @param num_cores_per_host_len Number of elements in `num_cores_per_host`.
 * @param num_cores_per_host Optional pointer to an array of core counts per
 * host.
 * @param output_config_len Optional output pointer receiving the serialized
 * config byte length.
 * @param output_config Optional output pointer receiving a heap-allocated
 * serialized config string.
 * @param status Optional `TpuStatus*` pointer.
 * @return `0` on success, `-1` on invalid arguments.
 */
int32_t ConfigureDistributedTpuOp_DoWork(size_t num_cores_per_host_len,
                                         const int32_t *num_cores_per_host,
                                         size_t *output_config_len,
                                         char **output_config,
                                         TpuStatus *status);

/**
 * @brief Allocates a `TfTpuOrdinalSelector` (`TfTpuOrdinalSelector_Create`).
 * @param selector_out Output pointer receiving the allocated
 * `TfTpuOrdinalSelector*`.
 * @param num_cores Number of cores to cycle across.
 */
void TfTpuOrdinalSelector_Create(TfTpuOrdinalSelector **selector_out,
                                 int32_t num_cores);

/**
 * @brief Destroys a `TfTpuOrdinalSelector` (`TfTpuOrdinalSelector_Destroy`).
 * @param selector Pointer to `TfTpuOrdinalSelector` to free.
 */
void TfTpuOrdinalSelector_Destroy(TfTpuOrdinalSelector *selector);

/**
 * @brief Selects the next device ordinal (`TfTpuOrdinalSelector_GetOrdinal`).
 * @param selector Pointer to `TfTpuOrdinalSelector`.
 * @param seed Optional seed pointer.
 * @param req_id Optional output request ID pointer.
 * @return Selected device ordinal (`0` if `selector` is null).
 */
int64_t TfTpuOrdinalSelector_GetOrdinal(TfTpuOrdinalSelector *selector,
                                        uint64_t *seed, int64_t *req_id);

/**
 * @brief Dequeues a reserved ordinal from the core selector
 * (`TfTpuOrdinalSelector_DequeueFromCoreSelector`).
 * @param selector Pointer to `TfTpuOrdinalSelector`.
 * @param device_ordinal Device ordinal.
 * @param req_id Request ID.
 */
void TfTpuOrdinalSelector_DequeueFromCoreSelector(
    TfTpuOrdinalSelector *selector, int32_t device_ordinal, int64_t req_id);

/**
 * @brief Allocates a `TpuStatus` with explicit code and message
 * (`TpuStatus_Create`).
 * @param code Status code (`0` = OK).
 * @param msg Optional null-terminated message string.
 * @return Heap-allocated `TpuStatus*`.
 */
TpuStatus *TpuStatus_Create(int32_t code, const char *msg);

/**
 * @brief Mutates an existing `TpuStatus` (`TpuStatus_Set`).
 * @param status Pointer to `TpuStatus`.
 * @param code Status code.
 * @param msg Message buffer pointer.
 * @param len Length of `msg` in bytes (or negative for null-terminated).
 */
void TpuStatus_Set(TpuStatus *status, int32_t code, const char *msg,
                   int32_t len);

/**
 * @brief Returns the number of logical devices per chip
 * (`TpuTopology_LogicalDevicesPerChip`).
 * @param topo Pointer to `TpuTopology`.
 * @param core_type Core type discriminant.
 * @return Number of logical devices per chip.
 */
int32_t TpuTopology_LogicalDevicesPerChip(const TpuTopology *topo,
                                          int32_t core_type);

/**
 * @brief Returns the total number of hosts in the TPU slice
 * (`TpuTopology_HostCount`).
 * @param topo Pointer to `TpuTopology`.
 * @return Host count.
 */
int32_t TpuTopology_HostCount(const TpuTopology *topo);

/**
 * @brief Returns the number of physical chips per host
 * (`TpuTopology_ChipsPerHost`).
 * @param topo Pointer to `TpuTopology`.
 * @return Chips per host.
 */
int32_t TpuTopology_ChipsPerHost(const TpuTopology *topo);

/**
 * @brief Checks whether chip `(x, y, z)` exists in the topology
 * (`TpuTopology_HasChip`).
 * @param topo Pointer to `TpuTopology`.
 * @param x X chip coordinate.
 * @param y Y chip coordinate.
 * @param z Z chip coordinate.
 * @return `true` if the chip exists, `false` otherwise.
 */
bool TpuTopology_HasChip(const TpuTopology *topo, int32_t x, int32_t y,
                         int32_t z);

/**
 * @brief Looks up a `TpuCoreLocation` by global core ID
 * (`TpuTopology_CoreForId`).
 * @param topo Pointer to `TpuTopology`.
 * @param core_type Core type discriminant.
 * @param id Global core ID.
 * @return Pointer to `TpuCoreLocation` or `NULL`.
 */
const TpuCoreLocation *TpuTopology_CoreForId(const TpuTopology *topo,
                                             int32_t core_type, int32_t id);

/**
 * @brief Looks up a `TpuCoreLocation` by `(core_type, x, y, z, index)`
 * (`TpuTopology_Core`).
 * @param topo Pointer to `TpuTopology`.
 * @param core_type Core type discriminant.
 * @param x X chip coordinate.
 * @param y Y chip coordinate.
 * @param z Z chip coordinate.
 * @param index Core index on chip.
 * @return Pointer to `TpuCoreLocation` or `NULL`.
 */
const TpuCoreLocation *TpuTopology_Core(const TpuTopology *topo,
                                        int32_t core_type, int32_t x, int32_t y,
                                        int32_t z, int32_t index);

/**
 * @brief Returns the total number of cores in the topology
 * (`TpuTopology_NumCores`).
 * @param topo Pointer to `TpuTopology`.
 * @param core_type Core type discriminant.
 * @return Total core count.
 */
int32_t TpuTopology_NumCores(const TpuTopology *topo, int32_t core_type);

/**
 * @brief Copies pointers to all `TpuCoreLocation` entries into `cores_out`
 * (`TpuTopology_Cores`).
 * @param topo Pointer to `TpuTopology`.
 * @param core_type Core type discriminant.
 * @param cores_out Caller-allocated array of `const TpuCoreLocation*`.
 */
void TpuTopology_Cores(const TpuTopology *topo, int32_t core_type,
                       const TpuCoreLocation **cores_out);

/**
 * @brief Returns the host ID for host coordinates `(x, y, z)`
 * (`TpuTopology_IdForHost`).
 * @param topo Pointer to `TpuTopology`.
 * @param x Host X coordinate.
 * @param y Host Y coordinate.
 * @param z Host Z coordinate.
 * @return Host ID (`>= 0`) or `-1` if out of bounds.
 */
int32_t TpuTopology_IdForHost(const TpuTopology *topo, int32_t x, int32_t y,
                              int32_t z);

/**
 * @brief Queries available core count (`TpuTopology_AvailableCoreCount`).
 * @param mesh_state Pointer to `TpuMeshState`.
 * @param core_type Core type discriminant (`0` = TensorCore, `1` = SparseCore).
 * @return Available core count (`-1` on invalid `core_type`).
 */
int32_t TpuTopology_AvailableCoreCount(const TpuMeshState *mesh_state,
                                       int32_t core_type);

/**
 * @brief Queries available cores per chip
 * (`TpuTopology_AvailableCoresPerChip`).
 * @param core_type Core type discriminant (`0` = TensorCore, `1` = SparseCore).
 * @return Cores per chip (`-1` on invalid `core_type`).
 */
int32_t TpuTopology_AvailableCoresPerChip(int32_t core_type);

/**
 * @brief Queries SparseCore count per logical device
 * (`TpuTopology_MaybeAvailableSparseCoresPerLogicalDevice`).
 * @param core_type Core type discriminant (`0` = TensorCore, `1` = SparseCore).
 * @return SparseCore count (`-1` on invalid `core_type`).
 */
int32_t
TpuTopology_MaybeAvailableSparseCoresPerLogicalDevice(int32_t core_type);

/**
 * @brief Writes the `(x, y, z)` chip coordinates of `loc`
 * (`TpuCoreLocation_ChipCoordinates`).
 * @param loc Pointer to `TpuCoreLocation`.
 * @param x Optional output pointer for X coordinate.
 * @param y Optional output pointer for Y coordinate.
 * @param z Optional output pointer for Z coordinate.
 */
void TpuCoreLocation_ChipCoordinates(const TpuCoreLocation *loc, int32_t *x,
                                     int32_t *y, int32_t *z);

/**
 * @brief Writes the `(x, y, z)` host coordinates of `loc`
 * (`TpuCoreLocation_HostCoordinates`).
 * @param loc Pointer to `TpuCoreLocation`.
 * @param x Optional output pointer for X coordinate.
 * @param y Optional output pointer for Y coordinate.
 * @param z Optional output pointer for Z coordinate.
 */
void TpuCoreLocation_HostCoordinates(const TpuCoreLocation *loc, int32_t *x,
                                     int32_t *y, int32_t *z);

/**
 * @brief Returns the core index on chip (`TpuCoreLocation_Index`).
 * @param loc Pointer to `TpuCoreLocation`.
 * @return Core index on chip.
 */
int32_t TpuCoreLocation_Index(const TpuCoreLocation *loc);

/**
 * @brief Returns the global core ID (`TpuCoreLocation_Id`).
 * @param loc Pointer to `TpuCoreLocation`.
 * @return Global core ID.
 */
int32_t TpuCoreLocation_Id(const TpuCoreLocation *loc);

/**
 * @brief Returns the host ID (`TpuHostLocation_Id`).
 * @param host Pointer to `TpuHostLocation`.
 * @return Host ID.
 */
int32_t TpuHostLocation_Id(const TpuHostLocation *host);

/**
 * @brief Returns the number of cores on `host` (`TpuHostLocation_NumCores`).
 * @param host Pointer to `TpuHostLocation`.
 * @param core_type Core type discriminant.
 * @return Number of cores on host.
 */
int32_t TpuHostLocation_NumCores(const TpuHostLocation *host,
                                 int32_t core_type);

/**
 * @brief Copies core pointers on `host` into `cores_out`
 * (`TpuHostLocation_Cores`).
 * @param host Pointer to `TpuHostLocation`.
 * @param core_type Core type discriminant.
 * @param cores_out Caller-allocated array of `const TpuCoreLocation*`.
 */
void TpuHostLocation_Cores(const TpuHostLocation *host, int32_t core_type,
                           const TpuCoreLocation **cores_out);

/**
 * @brief Allocates a `TpuMeshState` (`TpuMeshState_Create`).
 * @return Heap-allocated `TpuMeshState*`.
 */
TpuMeshState *TpuMeshState_Create(void);

/**
 * @brief Frees a `TpuMeshState` (`TpuMeshState_Free`).
 * @param state Pointer to `TpuMeshState` to free.
 */
void TpuMeshState_Free(TpuMeshState *state);

/**
 * @brief Returns the internal mesh common state pointer
 * (`TpuMeshState_MeshCommonState`).
 * @param state Pointer to `TpuMeshState`.
 * @return Mesh common state pointer.
 */
const void *TpuMeshState_MeshCommonState(const TpuMeshState *state);

/**
 * @brief Creates a `TpuEmbeddingEngineState`
 * (`TpuEmbeddingEngineState_Create`).
 * @return Heap-allocated `TpuEmbeddingEngineState*`.
 */
TpuEmbeddingEngineState *TpuEmbeddingEngineState_Create(void);

/**
 * @brief Frees a `TpuEmbeddingEngineState` (`TpuEmbeddingEngineState_Free`).
 * @param state Pointer to `TpuEmbeddingEngineState` to free.
 */
void TpuEmbeddingEngineState_Free(TpuEmbeddingEngineState *state);

/**
 * @brief Returns internal state pointer (`TpuEmbeddingEngineState_GetState`).
 * @param state Pointer to `TpuEmbeddingEngineState`.
 * @return Internal state pointer.
 */
const void *
TpuEmbeddingEngineState_GetState(const TpuEmbeddingEngineState *state);

/**
 * @brief Configures host embedding communication
 * (`TpuEmbeddingEngine_ConfigureHost`).
 * @param params Pointer to `TpuEmbeddingEngine_ConfigureHost_Params` (or
 * generic `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_ConfigureHost(void *params);

/**
 * @brief Connects inter-host embedding channels
 * (`TpuEmbeddingEngine_ConnectHosts`).
 * @param params Pointer to `TpuEmbeddingEngine_ConnectHosts_Params` (or generic
 * `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_ConnectHosts(void *params);

/**
 * @brief Finalizes embedding engine configuration
 * (`TpuEmbeddingEngine_Finalize`).
 * @param params Pointer to `TpuEmbeddingEngine_Finalize_Params` (or generic
 * `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_Finalize(void *params);

/**
 * @brief Checks whether embedding engine is initialized
 * (`TpuEmbeddingEngine_IsInitialized`).
 * @param params Pointer to `TpuEmbeddingEngine_IsInitialized_Params` (or
 * generic `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_IsInitialized(void *params);

/**
 * @brief Writes embedding parameters (`TpuEmbeddingEngine_WriteParameters`).
 * @param params Pointer to `TpuEmbeddingEngine_WriteParameters_Params` (or
 * generic `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_WriteParameters(void *params);

/**
 * @brief Reads embedding parameters (`TpuEmbeddingEngine_ReadParameters`).
 * @param params Pointer to `TpuEmbeddingEngine_ReadParameters_Params` (or
 * generic `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_ReadParameters(void *params);

/**
 * @brief Creates tensor batch fixed state
 * (`TpuEmbeddingTensorBatchFixedState_Create`).
 * @param status Optional `TpuStatus*`.
 * @return Heap-allocated `TpuEmbeddingEngineState*`.
 */
TpuEmbeddingEngineState *
TpuEmbeddingTensorBatchFixedState_Create(TpuStatus *status);

/**
 * @brief Destroys tensor batch fixed state
 * (`TpuEmbeddingTensorBatchFixedState_Destroy`).
 * @param state Pointer to `TpuEmbeddingEngineState` to free.
 */
void TpuEmbeddingTensorBatchFixedState_Destroy(TpuEmbeddingEngineState *state);

/**
 * @brief Enqueues sparse embedding lookup batch
 * (`TpuEmbeddingEngine_EnqueueTensorBatch`).
 * @param params Pointer to `TpuEmbeddingEngine_EnqueueTensorBatch_Params` (or
 * generic `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_EnqueueTensorBatch(void *params);

/**
 * @brief Builds XLA computation for receiving embedding activations
 * (`TpuEmbeddingEngine_RecvActivationsComputation`).
 * @param params Pointer to `TpuEmbeddingEngine_Computation_Params` (or generic
 * `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_RecvActivationsComputation(void *params);

/**
 * @brief Builds XLA computation for receiving deduplication data
 * (`TpuEmbeddingEngine_RecvTPUEmbeddingDeduplicationDataComputation`).
 * @param params Pointer to `TpuEmbeddingEngine_Computation_Params` (or generic
 * `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t
TpuEmbeddingEngine_RecvTPUEmbeddingDeduplicationDataComputation(void *params);

/**
 * @brief Builds XLA computation for sending embedding gradients
 * (`TpuEmbeddingEngine_SendTPUEmbeddingGradientsComputation`).
 * @param params Pointer to `TpuEmbeddingEngine_Computation_Params` (or generic
 * `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_SendTPUEmbeddingGradientsComputation(void *params);

/**
 * @brief Builds XLA computation for deduplication data byte size
 * (`TpuEmbeddingEngine_DedupDataSizeComputation`).
 * @param params Pointer to `TpuEmbeddingEngine_Computation_Params` (or generic
 * `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_DedupDataSizeComputation(void *params);

/**
 * @brief Builds XLA computation for deduplication tuple mask
 * (`TpuEmbeddingEngine_DedupDataTupleMaskComputation`).
 * @param params Pointer to `TpuEmbeddingEngine_Computation_Params` (or generic
 * `void*`).
 * @return `0` on success, `-1` on invalid struct size.
 */
int32_t TpuEmbeddingEngine_DedupDataTupleMaskComputation(void *params);

/**
 * @brief Frees a heap-allocated `char*` array
 * (`TpuConfigurationApi_FreeCharArray`).
 * @param ptr Pointer previously returned by a configuration or embedding API.
 */
void TpuConfigurationApi_FreeCharArray(char *ptr);

/**
 * @brief Function pointer table stored at offset `0x00` of `TpuDriver` (`224`
 * bytes, 28 slots).
 */
typedef struct TpuDriverFn {
  /** @brief Slot 0 (`0x00`): `TpuDriver_Open`. */
  const void *open;
  /** @brief Slot 1 (`0x08`): `TpuDriver_Close`. */
  const void *close;
  /** @brief Slot 2 (`0x10`): `TpuDriver_ComputeLinearizedBytesFromShape`. */
  const void *compute_linearized_bytes_from_shape;
  /** @brief Slot 3 (`0x18`): `TpuDriver_LinearizeShape`. */
  const void *linearize_shape;
  /** @brief Slot 4 (`0x20`): `TpuDriver_DelinearizeShape`. */
  const void *delinearize_shape;
  /** @brief Slot 5 (`0x28`): `TpuDriver_CompileProgram`. */
  const void *compile_program;
  /** @brief Slot 6 (`0x30`): `TpuDriver_CompileProgramFromText`. */
  const void *compile_program_from_text;
  /** @brief Slot 7 (`0x38`): `TpuDriver_GetCompiledProgramShape`. */
  const void *get_compiled_program_shape;
  /** @brief Slot 8 (`0x40`): `TpuDriver_LoadProgram`. */
  const void *load_program;
  /** @brief Slot 9 (`0x48`): `TpuDriver_UnloadProgram`. */
  const void *unload_program;
  /** @brief Slot 10 (`0x50`): `TpuDriver_ExecuteProgram`. */
  const void *execute_program;
  /** @brief Slot 11 (`0x58`): `TpuDriver_AllocateTuple`. */
  const void *allocate_tuple;
  /** @brief Slot 12 (`0x60`): `TpuDriver_Allocate`. */
  const void *allocate;
  /** @brief Slot 13 (`0x68`): `TpuDriver_AllocateShape`. */
  const void *allocate_shape;
  /** @brief Slot 14 (`0x70`): `TpuDriver_Deallocate`. */
  const void *deallocate;
  /** @brief Slot 15 (`0x78`): `TpuDriver_TransferToDevice`. */
  const void *transfer_to_device;
  /** @brief Slot 16 (`0x80`): `TpuDriver_TransferFromDevice`. */
  const void *transfer_from_device;
  /** @brief Slot 17 (`0x88`): `TpuDriver_TransferFromDeviceToDevice`. */
  const void *transfer_from_device_to_device;
  /** @brief Slot 18 (`0x90`): `TpuDriver_CreateEvent`. */
  const void *create_event;
  /** @brief Slot 19 (`0x98`): `TpuDriver_FreeEvent`. */
  const void *free_event;
  /** @brief Slot 20 (`0xa0`): `TpuDriver_AddCallback`. */
  const void *add_callback;
  /** @brief Slot 21 (`0xa8`): `TpuDriver_WaitForEvent`. */
  const void *wait_for_event;
  /** @brief Slot 22 (`0xb0`): `TpuDriver_FreeStatus`. */
  const void *free_status;
  /** @brief Slot 23 (`0xb8`): `TpuDriver_Reset`. */
  const void *reset;
  /** @brief Slot 24 (`0xc0`): `TpuDriver_QuerySystemInfo`. */
  const void *query_system_info;
  /** @brief Slot 25 (`0xc8`): `TpuDriver_FreeSystemInfo`. */
  const void *free_system_info;
  /** @brief Slot 26 (`0xd0`): `TpuDriver_FreeCompiledProgramShape`. */
  const void *free_compiled_program_shape;
  /** @brief Slot 27 (`0xd8`): `TpuDriver_Version`. */
  const void *version;
} TpuDriverFn;

/** @brief Handle representing a `TpuDriver` instance with `fn_table` at offset
 * `0x00`. */
typedef struct TpuDriver {
  /** @brief Pointer to the static 28-slot `TpuDriverFn` vtable. */
  const TpuDriverFn *fn_table;
} TpuDriver;

/** @brief Opaque handle representing a `TpuDriver` synchronization event. */
typedef struct TpuEvent TpuEvent;

/** @brief Opaque handle representing a `TpuDriver` system info structure. */
typedef struct TpuSystemInfo TpuSystemInfo;

/** @brief Opaque handle representing a compiled program in `TpuDriver`. */
typedef struct TpuCompiledProgramHandle TpuCompiledProgramHandle;

/** @brief Opaque handle representing a loaded program in `TpuDriver`. */
typedef struct TpuLoadedProgramHandle TpuLoadedProgramHandle;

/** @brief Opaque handle representing a device buffer in `TpuDriver`. */
typedef struct TpuBufferHandle TpuBufferHandle;

/**
 * @brief Serialized HLO program descriptor passed to `TpuDriver_Compile` (`16`
 * bytes).
 */
typedef struct HloProto {
  /** @brief Pointer to serialized `HloModuleProto` or HLO text bytes. */
  const void *buffer;
  /** @brief Byte length of `buffer`. */
  int64_t size;
} HloProto;

/**
 * @brief Logical device assignment passed to `TpuDriver_ExecuteProgram` (`8`
 * bytes).
 */
typedef struct DeviceAssignment {
  /** @brief Number of replicas. */
  int32_t replica_count;
  /** @brief Number of computations (partitions). */
  int32_t computation_count;
} DeviceAssignment;

/**
 * @brief Populates a `TpuDriverFn` function table (`TpuDriver_Initialize`).
 * @param driver_fn Output pointer to `TpuDriverFn` to populate.
 * @param initialize Whether to initialize the global TPU runtime.
 */
void TpuDriver_Initialize(TpuDriverFn *driver_fn, bool initialize);

/**
 * @brief Opens a `TpuDriver` instance (`TpuDriver_Open`).
 * @param worker Null-terminated worker address (e.g., `"local://"`).
 * @return Heap-allocated `TpuDriver*` handle.
 */
TpuDriver *TpuDriver_Open(const char *worker);

/**
 * @brief Closes and frees a `TpuDriver` instance (`TpuDriver_Close`).
 * @param driver Pointer returned by `TpuDriver_Open`.
 */
void TpuDriver_Close(TpuDriver *driver);

/**
 * @brief Allocates a device buffer on a `TpuDriver` (`TpuDriver_Allocate`).
 * @param driver Pointer to `TpuDriver`.
 * @param core_id Target core ordinal.
 * @param memory_region Memory region (`0` = HBM, `1` = VMEM).
 * @param num_bytes Allocation size in bytes.
 * @param num_ains Number of prerequisite events.
 * @param ains Array of prerequisite `TpuEvent*` pointers.
 * @return Allocated `TpuBufferHandle*`.
 */
TpuBufferHandle *TpuDriver_Allocate(TpuDriver *driver, int32_t core_id,
                                    int32_t memory_region, int64_t num_bytes,
                                    int32_t num_ains, TpuEvent *const *ains);

/**
 * @brief Deallocates a device buffer on a `TpuDriver` (`TpuDriver_Deallocate`).
 * @param driver Pointer to `TpuDriver`.
 * @param buf Buffer handle returned by `TpuDriver_Allocate`.
 * @param num_ains Number of prerequisite events.
 * @param ains Array of prerequisite `TpuEvent*` pointers.
 * @return Completion `TpuEvent*`.
 */
TpuEvent *TpuDriver_Deallocate(TpuDriver *driver, TpuBufferHandle *buf,
                               int32_t num_ains, TpuEvent *const *ains);

/**
 * @brief Frees a `TpuEvent` (`TpuDriver_FreeEvent`).
 * @param event Event handle to free.
 */
void TpuDriver_FreeEvent(TpuEvent *event);

/**
 * @brief Resets all devices managed by `driver` (`TpuDriver_Reset`).
 * @param driver Pointer to `TpuDriver`.
 * @return Heap-allocated `TpuStatus*` (`TpuDriver_FreeStatus` /
 * `TpuStatus_Free`).
 */
TpuStatus *TpuDriver_Reset(TpuDriver *driver);

/**
 * @brief Returns the `TpuDriver` API version string (`"0.0.55"`)
 * (`TpuDriver_Version`).
 * @return Non-null static C string `"0.0.55"`.
 */
const char *TpuDriver_Version(void);

/**
 * @brief Compiles a textual HLO program on `driver`
 * (`TpuDriver_CompileProgramFromText`).
 * @param driver Pointer to `TpuDriver`.
 * @param hlo_text Null-terminated HLO text string.
 * @param num_replicas Number of replicas.
 * @param num_ains Number of prerequisite events.
 * @param ains Optional array of prerequisite `TpuEvent*` pointers.
 * @return Heap-allocated `TpuCompiledProgramHandle*`.
 */
TpuCompiledProgramHandle *
TpuDriver_CompileProgramFromText(TpuDriver *driver, const char *hlo_text,
                                 int32_t num_replicas, int32_t num_ains,
                                 TpuEvent *const *ains);

/**
 * @brief Frees a `TpuCompiledProgramHandle`
 * (`TpuDriver_FreeCompiledProgramHandle`).
 * @param handle Compiled program handle to free.
 */
void TpuDriver_FreeCompiledProgramHandle(TpuCompiledProgramHandle *handle);

/**
 * @brief Queries an independent `TpuCompiledProgramShape*` for `handle`
 * (`TpuDriver_GetCompiledProgramShape`).
 * @param driver Pointer to `TpuDriver`.
 * @param handle Pointer to `const TpuCompiledProgramHandle`.
 * @return Heap-allocated `TpuCompiledProgramShape*`.
 */
TpuCompiledProgramShape *
TpuDriver_GetCompiledProgramShape(TpuDriver *driver,
                                  const TpuCompiledProgramHandle *handle);

/**
 * @brief Frees a `TpuCompiledProgramShape` allocated by
 * `TpuDriver_GetCompiledProgramShape` (`TpuDriver_FreeCompiledProgramShape`).
 * @param shape Compiled program shape handle to free.
 */
void TpuDriver_FreeCompiledProgramShape(TpuCompiledProgramShape *shape);

/**
 * @brief Loads a compiled program onto `core_id` (`TpuDriver_LoadProgram`).
 * @param driver Pointer to `TpuDriver`.
 * @param core_id Target core ordinal.
 * @param compiled_program_handle Pointer to `const TpuCompiledProgramHandle`.
 * @param num_ains Number of prerequisite events.
 * @param ains Optional array of prerequisite `TpuEvent*` pointers.
 * @return Heap-allocated `TpuLoadedProgramHandle*`.
 */
TpuLoadedProgramHandle *
TpuDriver_LoadProgram(TpuDriver *driver, int32_t core_id,
                      const TpuCompiledProgramHandle *compiled_program_handle,
                      int32_t num_ains, TpuEvent *const *ains);

/**
 * @brief Unloads and frees a loaded program (`TpuDriver_UnloadProgram`).
 * @param driver Pointer to `TpuDriver`.
 * @param loaded_program_handle Loaded program handle to unload.
 * @param num_ains Number of prerequisite events.
 * @param ains Optional array of prerequisite `TpuEvent*` pointers.
 * @return Completion `TpuEvent*`.
 */
TpuEvent *TpuDriver_UnloadProgram(TpuDriver *driver,
                                  TpuLoadedProgramHandle *loaded_program_handle,
                                  int32_t num_ains, TpuEvent *const *ains);

/**
 * @brief Allocates a new OK `TpuStatus`.
 * @return Heap-allocated `TpuStatus*`.
 */
TpuStatus *TpuStatus_New(void);

/**
 * @brief Frees a `TpuStatus` allocated by `TpuStatus_New`.
 * @param status Pointer to the `TpuStatus` to free.
 */
void TpuStatus_Free(TpuStatus *status);

/**
 * @brief Checks whether `status` represents success (`code == 0`).
 * @param status Pointer to `TpuStatus`.
 * @return `true` if `status` is OK, `false` otherwise.
 */
bool TpuStatus_Ok(const TpuStatus *status);

/**
 * @brief Returns the numeric status code of `status`.
 * @param status Pointer to `TpuStatus`.
 * @return Integer status code (`0` = OK).
 */
int32_t TpuStatus_Code(const TpuStatus *status);

/**
 * @brief Returns the null-terminated error message of `status`.
 * @param status Pointer to `TpuStatus`.
 * @return Pointer to null-terminated C string.
 */
const char *TpuStatus_Message(const TpuStatus *status);

/**
 * @brief Creates a `TpuProfiler` session.
 * @param profiler_out Output pointer receiving the created `TpuProfiler*`.
 * @param status Optional `TpuStatus*` to record any error.
 */
void TpuProfiler_Create(TpuProfiler **profiler_out, TpuStatus *status);

/**
 * @brief Destroys a `TpuProfiler` session.
 * @param profiler Pointer to `TpuProfiler` to destroy.
 */
void TpuProfiler_Destroy(TpuProfiler *profiler);

/**
 * @brief Starts trace collection on `profiler`.
 * @param profiler Pointer to `TpuProfiler`.
 * @param status Optional `TpuStatus*` to record any error.
 */
void TpuProfiler_Start(TpuProfiler *profiler, TpuStatus *status);

/**
 * @brief Stops trace collection on `profiler`.
 * @param profiler Pointer to `TpuProfiler`.
 * @param status Optional `TpuStatus*` to record any error.
 */
void TpuProfiler_Stop(TpuProfiler *profiler, TpuStatus *status);

/**
 * @brief Collects serialized `XSpace` trace bytes from `profiler`.
 * @param profiler Pointer to `TpuProfiler`.
 * @param status Optional `TpuStatus*` to record any error.
 * @param buffer Destination byte buffer (or `NULL` to query byte size).
 * @param size_in_bytes In/out pointer receiving the serialized byte length.
 */
void TpuProfiler_CollectData(TpuProfiler *profiler, TpuStatus *status,
                             uint8_t *buffer, size_t *size_in_bytes);

/**
 * @brief Frees the error message inside a `LibTpuCStatus`.
 * @param status Status structure whose `message` buffer should be freed.
 */
void libtpu_rs_status_free(LibTpuCStatus status);

/**
 * @brief Creates a new `PJRT_Client` instance.
 * @param client_out Output pointer receiving the created `PJRT_Client*`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus libtpu_rs_client_create(PJRT_Client **client_out);

/**
 * @brief Destroys a `PJRT_Client` instance.
 * @param client Pointer to `PJRT_Client` to destroy.
 */
void libtpu_rs_client_destroy(PJRT_Client *client);

/**
 * @brief Queries the number of addressable TPU devices on `client`.
 * @param client Pointer to `PJRT_Client`.
 * @return Number of addressable devices, or `-1` if `client` is null.
 */
int32_t libtpu_rs_client_device_count(const PJRT_Client *client);

/**
 * @brief Allocates a `PJRT_Buffer` on `device_id` and transfers `host_data` to
 * HBM.
 * @param client Pointer to `PJRT_Client`.
 * @param device_id Target logical TPU device ID.
 * @param element_type Raw `PJRT_Buffer_Type` integer (`11` = `F32`, `4` =
 * `S32`).
 * @param dims Pointer to dimension extents array.
 * @param num_dims Number of dimensions.
 * @param host_data Pointer to source host bytes.
 * @param host_data_len Number of bytes in `host_data`.
 * @param buffer_out Output pointer receiving the allocated `PJRT_Buffer*`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus
libtpu_rs_buffer_from_host(PJRT_Client *client, uint32_t device_id,
                           int32_t element_type, const int64_t *dims,
                           size_t num_dims, const uint8_t *host_data,
                           size_t host_data_len, PJRT_Buffer **buffer_out);

/**
 * @brief Reads a `PJRT_Buffer` from HBM into `host_out`.
 * @param buffer Pointer to source `PJRT_Buffer`.
 * @param host_out Destination host byte buffer.
 * @param host_out_len Number of bytes to read into `host_out`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus libtpu_rs_buffer_to_host(const PJRT_Buffer *buffer,
                                       uint8_t *host_out, size_t host_out_len);

/**
 * @brief Deletes and frees a `PJRT_Buffer`.
 * @param buffer Pointer to `PJRT_Buffer` to destroy.
 */
void libtpu_rs_buffer_destroy(PJRT_Buffer *buffer);

/**
 * @brief Compiles and loads an HLO or `StableHLO` program.
 * @param client Pointer to `PJRT_Client`.
 * @param format Null-terminated program format string (`"mlir"` or `"hlo"`).
 * @param code Pointer to program source bytes.
 * @param code_len Length of `code` in bytes.
 * @param exec_out Output pointer receiving the `PJRT_LoadedExecutable*`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus libtpu_rs_compile(PJRT_Client *client, const char *format,
                                const uint8_t *code, size_t code_len,
                                PJRT_LoadedExecutable **exec_out);

/**
 * @brief Executes a `PJRT_LoadedExecutable` on `device_id`.
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @param device_id Target logical TPU device ID.
 * @param inputs Array of input `const PJRT_Buffer*` pointers.
 * @param num_inputs Number of input buffers.
 * @param output_out Output pointer receiving the primary output `PJRT_Buffer*`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus libtpu_rs_execute(const PJRT_LoadedExecutable *executable,
                                uint32_t device_id,
                                const PJRT_Buffer *const *inputs,
                                size_t num_inputs, PJRT_Buffer **output_out);

/**
 * @brief Destroys a `PJRT_LoadedExecutable`.
 * @param executable Pointer to `PJRT_LoadedExecutable` to destroy.
 */
void libtpu_rs_executable_destroy(PJRT_LoadedExecutable *executable);

/**
 * @brief Queries the rank and dimension extents of a `PJRT_Buffer`.
 * @param buffer Pointer to `PJRT_Buffer`.
 * @param out_dims Optional output buffer for `int64_t` dimensions (may be
 * `NULL`).
 * @param max_dims Capacity of `out_dims` in elements.
 * @param out_num_dims Output pointer receiving the rank of `buffer`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus libtpu_rs_buffer_dimensions(const PJRT_Buffer *buffer,
                                          int64_t *out_dims, size_t max_dims,
                                          size_t *out_num_dims);

/**
 * @brief Queries the raw `PJRT_Buffer_Type` integer of a `PJRT_Buffer`.
 * @param buffer Pointer to `PJRT_Buffer`.
 * @return Element type integer (`11` = `F32`, `4` = `S32`, `0` if `buffer` is
 * `NULL`).
 */
int32_t libtpu_rs_buffer_element_type(const PJRT_Buffer *buffer);

/**
 * @brief Copies a `PJRT_Buffer` to `dst_device_id` on `client`.
 * @param client Pointer to `PJRT_Client`.
 * @param buffer Source `PJRT_Buffer*`.
 * @param dst_device_id Destination logical TPU device ID.
 * @param out_buffer Output pointer receiving the copied `PJRT_Buffer*`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus libtpu_rs_buffer_copy_to_device(PJRT_Client *client,
                                              const PJRT_Buffer *buffer,
                                              uint32_t dst_device_id,
                                              PJRT_Buffer **out_buffer);

/**
 * @brief Executes a `PJRT_LoadedExecutable` with arbitrary `num_inputs` and
 * `num_outputs`.
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @param device_id Target logical TPU device ID.
 * @param inputs Array of input `const PJRT_Buffer*` pointers.
 * @param num_inputs Number of input buffers.
 * @param outputs_out Caller-allocated array of `PJRT_Buffer*` of length
 * `num_outputs`.
 * @param num_outputs Number of output buffer slots in `outputs_out`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus libtpu_rs_execute_multi(const PJRT_LoadedExecutable *executable,
                                      uint32_t device_id,
                                      const PJRT_Buffer *const *inputs,
                                      size_t num_inputs,
                                      PJRT_Buffer **outputs_out,
                                      size_t num_outputs);

/**
 * @brief Serializes a `PJRT_LoadedExecutable` into `out_bytes`.
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @param out_bytes Optional output buffer (pass `NULL` to query size).
 * @param max_len Capacity of `out_bytes` in bytes.
 * @param out_len Output pointer receiving the serialized byte length.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus
libtpu_rs_executable_serialize(const PJRT_LoadedExecutable *executable,
                               uint8_t *out_bytes, size_t max_len,
                               size_t *out_len);

/**
 * @brief Deserializes and loads a `PJRT_LoadedExecutable` on `client`.
 * @param client Pointer to `PJRT_Client`.
 * @param bytes Pointer to serialized executable bytes.
 * @param bytes_len Length of `bytes` in bytes.
 * @param exec_out Output pointer receiving the loaded `PJRT_LoadedExecutable*`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus
libtpu_rs_executable_deserialize(PJRT_Client *client, const uint8_t *bytes,
                                 size_t bytes_len,
                                 PJRT_LoadedExecutable **exec_out);

/**
 * @brief Copies the 32-character hex fingerprint of `executable` into
 * `out_buf`.
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Length of the fingerprint in bytes (`32`, or `0` if `executable` is
 * `NULL`).
 */
size_t libtpu_rs_executable_fingerprint(const PJRT_LoadedExecutable *executable,
                                        char *out_buf, size_t buf_len);

/**
 * @brief Returns the estimated FLOPs of `executable`.
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @return Estimated FLOPs (`0.0f` if `executable` is `NULL`).
 */
float libtpu_rs_executable_flops(const PJRT_LoadedExecutable *executable);

/**
 * @brief Compiles and executes an N-dimensional program over two typed host
 * buffers.
 * @param client Pointer to `PJRT_Client`.
 * @param device_id Target logical TPU device ID.
 * @param format Null-terminated format string (`"mlir"` or `"hlo"`).
 * @param code Pointer to program source or bytecode bytes.
 * @param code_len Byte length of `code`.
 * @param element_type Raw `PJRT_Buffer_Type` integer (`11` = `F32`, etc.).
 * @param dims Pointer to N-dimensional extent array.
 * @param num_dims Rank (`number of dimensions`).
 * @param in0_data First input host byte buffer.
 * @param in1_data Second input host byte buffer.
 * @param byte_len Byte length of `in0_data`, `in1_data`, and `out_data`.
 * @param out_data Destination host byte buffer of length `byte_len`.
 * @return `LibTpuCStatus` indicating success or failure.
 */
LibTpuCStatus libtpu_rs_compile_and_execute_nd(
    PJRT_Client *client, uint32_t device_id, const char *format,
    const uint8_t *code, size_t code_len, int32_t element_type,
    const int64_t *dims, size_t num_dims, const uint8_t *in0_data,
    const uint8_t *in1_data, size_t byte_len, uint8_t *out_data);

/**
 * @brief Argument structure for `PJRT_HostMemoryAllocator_Allocate` (`64`
 * bytes, `host_memory_allocator_extension.h`).
 */
typedef struct PJRT_HostMemoryAllocator_Allocate_Args {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle. */
  void *client;
  /** @brief Requested allocation size in bytes. */
  size_t size;
  /** @brief Preferred NUMA node index. */
  int32_t numa_node;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
  /** @brief Output allocated host memory pointer. */
  void *ptr;
  /** @brief Output deleter callback function pointer. */
  const void *deleter;
  /** @brief Output deleter user argument. */
  void *deleter_arg;
} PJRT_HostMemoryAllocator_Allocate_Args;

/**
 * @brief Serialized executable metadata structure (`16` bytes,
 * `executable_metadata_extension.h`).
 */
typedef struct PJRT_ExecutableMetadata {
  /** @brief Pointer to serialized `xla.PjRtExecutableMetadata` protobuf bytes.
   */
  const char *serialized_metadata;
  /** @brief Byte length of `serialized_metadata`. */
  size_t serialized_metadata_size;
} PJRT_ExecutableMetadata;

/**
 * @brief Argument structure for `PJRT_DeviceDescription_MemoryDescriptions`
 * (`48` bytes, `pjrt_c_api_memory_descriptions_extension.h`).
 */
typedef struct PJRT_DeviceDescription_MemoryDescriptions_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Device description handle. */
  const void *device_description;
  /** @brief Output array of `PJRT_MemoryDescription*` handles. */
  const void *const *memory_descriptions;
  /** @brief Output number of memory descriptions (`4`). */
  size_t num_memory_descriptions;
  /** @brief Output index of default memory space (`0` = HBM). */
  ptrdiff_t default_memory_index;
} PJRT_DeviceDescription_MemoryDescriptions_Args;

/**
 * @brief Argument structure for `PJRT_MemoryDescription_Kind` (`48` bytes,
 * `pjrt_c_api_memory_descriptions_extension.h`).
 */
typedef struct PJRT_MemoryDescription_Kind_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Memory description handle. */
  const void *memory_description;
  /** @brief Output memory space kind string pointer. */
  const char *kind;
  /** @brief Output memory space kind string byte length. */
  size_t kind_size;
  /** @brief Output numeric kind ID (`0` = device, `1` = vmem, `2` = smem, `3` =
   * pinned_host). */
  int32_t kind_id;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
} PJRT_MemoryDescription_Kind_Args;

/**
 * @brief Queries device memory space descriptions
 * (`PJRT_MemoryDescriptions_Get`).
 * @param raw_args Pointer to `PJRT_DeviceDescription_MemoryDescriptions_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_MemoryDescriptions_Get(void *raw_args);

/**
 * @brief Destroys memory space descriptions
 * (`PJRT_MemoryDescriptions_Destroy`).
 * @param raw_args Pointer to `PJRT_Metadata_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_MemoryDescriptions_Destroy(void *raw_args);

/**
 * @brief Queries memory space kind (`PJRT_MemoryDescription_Kind`).
 * @param raw_args Pointer to `PJRT_MemoryDescription_Kind_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_MemoryDescription_Kind(void *raw_args);

/**
 * @brief Argument structure for `PJRT_PhaseCompile_GetCompiler` (`32` bytes).
 */
typedef struct PJRT_PhaseCompile_GetCompiler_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input topology or client handle. */
  void *client;
  /** @brief Output phase compiler handle. */
  size_t compiler_out;
} PJRT_PhaseCompile_GetCompiler_Args;

/**
 * @brief Argument structure for `PJRT_PhaseCompile_DestroyCompiler` (`24`
 * bytes).
 */
typedef struct PJRT_PhaseCompile_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Phase compiler handle to destroy. */
  void *handle;
} PJRT_PhaseCompile_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_PhaseCompile_GetPhaseNames` (`48` bytes).
 */
typedef struct PJRT_PhaseCompile_GetPhaseNames_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Phase compiler handle. */
  const void *phase_compiler;
  /** @brief Output array of phase name C string pointers. */
  const char *const *phase_names;
  /** @brief Output array of phase name byte lengths. */
  const size_t *phase_names_sizes;
  /** @brief Output number of compilation phases. */
  size_t num_phase_names;
} PJRT_PhaseCompile_GetPhaseNames_Args;

/**
 * @brief Argument structure for `PJRT_PhaseCompile_RunPhase` (`56` bytes).
 */
typedef struct PJRT_PhaseCompile_RunPhase_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Phase compiler handle. */
  void *phase_compiler;
  /** @brief Input program bytes pointer. */
  const char *input_bytes;
  /** @brief Input program byte length. */
  size_t input_size;
  /** @brief Phase name C string pointer. */
  const char *phase_name;
  /** @brief Output serialized partial program byte size. */
  size_t output_status;
} PJRT_PhaseCompile_RunPhase_Args;

/**
 * @brief Argument structure for `PJRT_Megascale_*` 24-byte lifecycle operations
 * (`24` bytes).
 */
typedef struct PJRT_Megascale_Handle_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Megascale context or config handle. */
  void *handle;
} PJRT_Megascale_Handle_Args;

/**
 * @brief Argument structure for `PJRT_Megascale_*` 32-byte query/create
 * operations (`32` bytes).
 */
typedef struct PJRT_Megascale_Query_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input Megascale handle or slice parameter. */
  size_t handle;
  /** @brief Output value, count, or created handle. */
  size_t out_value;
} PJRT_Megascale_Query_Args;

/**
 * @brief Acquires a phased TPU compiler handle
 * (`PJRT_PhaseCompile_GetCompiler`).
 * @param raw_args Pointer to `PJRT_PhaseCompile_GetCompiler_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_PhaseCompile_GetCompiler(void *raw_args);

/**
 * @brief Destroys a phased TPU compiler handle
 * (`PJRT_PhaseCompile_DestroyCompiler`).
 * @param raw_args Pointer to `PJRT_PhaseCompile_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_PhaseCompile_DestroyCompiler(void *raw_args);

/**
 * @brief Queries supported TPU compilation phase names
 * (`PJRT_PhaseCompile_GetPhaseNames`).
 * @param raw_args Pointer to `PJRT_PhaseCompile_GetPhaseNames_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_PhaseCompile_GetPhaseNames(void *raw_args);

/**
 * @brief Executes a named TPU compilation phase (`PJRT_PhaseCompile_RunPhase`).
 * @param raw_args Pointer to `PJRT_PhaseCompile_RunPhase_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_PhaseCompile_RunPhase(void *raw_args);

/**
 * @brief Creates a Megascale client context
 * (`PJRT_Megascale_CreateClientContext`).
 * @param raw_args Pointer to `PJRT_Megascale_Query_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Megascale_CreateClientContext(void *raw_args);

/**
 * @brief Deletes a Megascale client context
 * (`PJRT_Megascale_DeleteClientContext`).
 * @param raw_args Pointer to `PJRT_Megascale_Handle_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Megascale_DeleteClientContext(void *raw_args);

/**
 * @brief Executes a Megascale multi-slice barrier (`PJRT_Megascale_Barrier`).
 * @param raw_args Pointer to `PJRT_Megascale_Query_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Megascale_Barrier(void *raw_args);

/**
 * @brief Queries the total Megascale slice count
 * (`PJRT_Megascale_GetNumSlices`).
 * @param raw_args Pointer to `PJRT_Megascale_Query_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Megascale_GetNumSlices(void *raw_args);

/**
 * @brief Argument structure for `PJRT_Collectives_CreateCommunicator` (`48`
 * bytes).
 */
typedef struct PJRT_Collectives_CreateCommunicator_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Collectives instance handle. */
  void *collectives;
  /** @brief Clique device IDs pointer. */
  const int32_t *device_ids;
  /** @brief Number of devices in clique. */
  size_t num_devices;
  /** @brief Output communicator handle. */
  void *communicator;
} PJRT_Collectives_CreateCommunicator_Args;

/**
 * @brief Argument structure for `PJRT_Communicator_Destroy` (`24` bytes).
 */
typedef struct PJRT_Communicator_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Communicator handle to destroy. */
  void *communicator;
} PJRT_Communicator_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_Communicator_AllReduce` (`64` bytes).
 */
typedef struct PJRT_Communicator_AllReduce_Args {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Communicator handle. */
  void *communicator;
  /** @brief Send buffer pointer. */
  void *send_buffer;
  /** @brief Receive buffer pointer. */
  void *recv_buffer;
  /** @brief Reduction operation code (`CollectiveReductionOp`). */
  int32_t reduction_op;
  /** @brief Alignment padding. */
  int32_t pad;
  /** @brief Element count. */
  size_t count;
  /** @brief Output completion event. */
  void *event;
} PJRT_Communicator_AllReduce_Args;

/**
 * @brief Argument structure for `PJRT_Communicator_AllGather` (`56` bytes).
 */
typedef struct PJRT_Communicator_AllGather_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Communicator handle. */
  void *communicator;
  /** @brief Send buffer pointer. */
  void *send_buffer;
  /** @brief Receive buffer pointer. */
  void *recv_buffer;
  /** @brief Element count. */
  size_t count;
  /** @brief Output completion event. */
  void *event;
} PJRT_Communicator_AllGather_Args;

/**
 * @brief Argument structure for `PJRT_Communicator_CollectivePermute` and
 * `AllToAll` (`64` bytes).
 */
typedef struct PJRT_Communicator_CollectivePermute_Args {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Communicator handle. */
  void *communicator;
  /** @brief Send buffer pointer. */
  void *send_buffer;
  /** @brief Receive buffer pointer. */
  void *recv_buffer;
  /** @brief Target ranks pointer. */
  const int32_t *target_ranks;
  /** @brief Number of target ranks or elements. */
  size_t count;
  /** @brief Output completion event. */
  void *event;
} PJRT_Communicator_CollectivePermute_Args;

/**
 * @brief Argument structure for `PJRT_Communicator_ToString` (`40` bytes).
 */
typedef struct PJRT_Communicator_ToString_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Communicator handle. */
  const void *communicator;
  /** @brief Output string pointer word. */
  size_t str_out;
  /** @brief Output string byte length. */
  size_t str_size;
} PJRT_Communicator_ToString_Args;

/**
 * @brief Argument structure for `PJRT_Client_CreateBuffersForAsyncHostToDevice`
 * (`72` bytes).
 */
typedef struct PJRT_Client_CreateBuffersForAsyncHostToDevice_Args {
  /** @brief Size of this struct (`72`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle. */
  PJRT_Client *client;
  /** @brief Shape specs array pointer. */
  const void *shape_specs;
  /** @brief Number of shape specs. */
  size_t num_shape_specs;
  /** @brief Optional device layouts array pointer. */
  const void *device_layouts;
  /** @brief Number of device layouts. */
  size_t num_device_layouts;
  /** @brief Target `PJRT_Memory*` (or `PJRT_Device*`). */
  PJRT_Memory *memory;
  /** @brief Output `PJRT_AsyncHostToDeviceTransferManager*`. */
  PJRT_AsyncHostToDeviceTransferManager *transfer_manager;
} PJRT_Client_CreateBuffersForAsyncHostToDevice_Args;

/**
 * @brief Argument structure for `PJRT_AsyncHostToDeviceTransferManager_Destroy`
 * (`24` bytes).
 */
typedef struct PJRT_AsyncHostToDeviceTransferManager_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Transfer manager handle to destroy. */
  PJRT_AsyncHostToDeviceTransferManager *transfer_manager;
} PJRT_AsyncHostToDeviceTransferManager_Destroy_Args;

/**
 * @brief Argument structure for
 * `PJRT_AsyncHostToDeviceTransferManager_TransferData` (`72` bytes).
 */
typedef struct PJRT_AsyncHostToDeviceTransferManager_TransferData_Args {
  /** @brief Size of this struct (`72`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Transfer manager handle. */
  PJRT_AsyncHostToDeviceTransferManager *transfer_manager;
  /** @brief Target buffer index. */
  int32_t buffer_index;
  /** @brief Explicit padding. */
  int32_t pad;
  /** @brief Source host data pointer. */
  const void *data;
  /** @brief Byte offset into target buffer. */
  int64_t offset;
  /** @brief Number of bytes to transfer. */
  int64_t transfer_size;
  /** @brief Whether this chunk completes the transfer for `buffer_index`. */
  bool is_last_transfer;
  /** @brief Explicit 7-byte padding. */
  uint8_t pad1[7];
  /** @brief Output completion `PJRT_Event*`. */
  PJRT_Event *done_with_h2d_transfer;
} PJRT_AsyncHostToDeviceTransferManager_TransferData_Args;

/**
 * @brief Argument structure for
 * `PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer` (`40` bytes).
 */
typedef struct PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Transfer manager handle. */
  PJRT_AsyncHostToDeviceTransferManager *transfer_manager;
  /** @brief Buffer index. */
  int32_t buffer_index;
  /** @brief Explicit padding. */
  int32_t pad;
  /** @brief Output `PJRT_Buffer*`. */
  PJRT_Buffer *buffer_out;
} PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args;

/**
 * @brief Argument structure for `PJRT_AsyncHostToDeviceTransferManager_Device`
 * (`32` bytes).
 */
typedef struct PJRT_AsyncHostToDeviceTransferManager_Device_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Transfer manager handle. */
  const PJRT_AsyncHostToDeviceTransferManager *transfer_manager;
  /** @brief Output `PJRT_Device*`. */
  PJRT_Device *device_out;
} PJRT_AsyncHostToDeviceTransferManager_Device_Args;

/**
 * @brief Argument structure for
 * `PJRT_AsyncHostToDeviceTransferManager_BufferSize` (`40` bytes).
 */
typedef struct PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Transfer manager handle. */
  const PJRT_AsyncHostToDeviceTransferManager *transfer_manager;
  /** @brief Buffer index. */
  int32_t buffer_index;
  /** @brief Explicit padding. */
  int32_t pad;
  /** @brief Output `buffer_size`. */
  size_t buffer_size;
} PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args;

/**
 * @brief Creates a collective communicator
 * (`PJRT_Collectives_CreateCommunicator`).
 * @param raw_args Pointer to `PJRT_Collectives_CreateCommunicator_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Collectives_CreateCommunicator(void *raw_args);

/**
 * @brief Destroys a collective communicator (`PJRT_Communicator_Destroy`).
 * @param raw_args Pointer to `PJRT_Communicator_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Communicator_Destroy(void *raw_args);

/**
 * @brief Executes an ICI/DCN `AllReduce` collective
 * (`PJRT_Communicator_AllReduce`).
 * @param raw_args Pointer to `PJRT_Communicator_AllReduce_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Communicator_AllReduce(void *raw_args);

/**
 * @brief Executes an ICI/DCN `ReduceScatter` collective
 * (`PJRT_Communicator_ReduceScatter`).
 * @param raw_args Pointer to `PJRT_Communicator_AllReduce_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Communicator_ReduceScatter(void *raw_args);

/**
 * @brief Executes an ICI/DCN `AllGather` collective
 * (`PJRT_Communicator_AllGather`).
 * @param raw_args Pointer to `PJRT_Communicator_AllGather_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Communicator_AllGather(void *raw_args);

/**
 * @brief Executes an ICI/DCN `AllToAll` collective
 * (`PJRT_Communicator_AllToAll`).
 * @param raw_args Pointer to `PJRT_Communicator_CollectivePermute_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Communicator_AllToAll(void *raw_args);

/**
 * @brief Executes an ICI/DCN `CollectivePermute` collective
 * (`PJRT_Communicator_CollectivePermute`).
 * @param raw_args Pointer to `PJRT_Communicator_CollectivePermute_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Communicator_CollectivePermute(void *raw_args);

/**
 * @brief Queries the communicator description string
 * (`PJRT_Communicator_ToString`).
 * @param raw_args Pointer to `PJRT_Communicator_ToString_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Communicator_ToString(void *raw_args);

/**
 * @brief Parameter structure for `TpuEmbeddingEngine_WriteParameters` and
 * `TpuEmbeddingEngine_ReadParameters` (`72` bytes).
 */
typedef struct TpuEmbeddingEngine_WriteParameters_Params {
  /** @brief Size of this struct (`72`). */
  size_t struct_size;
  /** @brief Reserved private pointer (`NULL`). */
  void *priv_data;
  /** @brief Embedding table name pointer (or `NULL` for `"default_table"`). */
  const char *table_name;
  /** @brief Embedding table name byte length. */
  size_t table_name_len;
  /** @brief Embedding table input float parameters pointer. */
  const void *parameters;
  /** @brief Embedding table output float parameters pointer. */
  float *parameters_out;
  /** @brief Number of `float` parameters to write or read. */
  size_t num_parameters;
  /** @brief Output pointer receiving number of `float` parameters written/read.
   */
  size_t *num_parameters_written_or_read;
  /** @brief Optional status pointer. */
  TpuStatus *status;
} TpuEmbeddingEngine_WriteParameters_Params;

/**
 * @brief Serialized protobuf buffer descriptor (`TpuSerializedProto`, `16`
 * bytes).
 */
typedef struct TpuSerializedProto {
  /** @brief Heap-allocated protobuf bytes pointer. */
  char *bytes;
  /** @brief Number of bytes. */
  size_t size;
} TpuSerializedProto;

/**
 * @brief Parameter structure for `TpuEmbeddingEngine_ConfigureMemory` (`64`
 * bytes).
 */
typedef struct TpuEmbeddingEngine_ConfigureMemory_Params {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Reserved private pointer (`NULL`). */
  void *priv_data;
  /** @brief Number of embedding inputs. */
  int32_t num_inputs;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
  /** @brief Input common configuration byte pointer. */
  const char *common_config_string;
  /** @brief Input common configuration byte length. */
  size_t common_config_string_size;
  /** @brief Output byte length pointer (`task_host_config_size`). */
  size_t *task_host_config_size;
  /** @brief Output heap-allocated `char*` pointer (`task_host_config`). */
  char **task_host_config;
  /** @brief Optional status pointer. */
  TpuStatus *status;
} TpuEmbeddingEngine_ConfigureMemory_Params;

/**
 * @brief Parameter structure for `TpuEmbeddingEngine_CollateMemory` (`56`
 * bytes).
 */
typedef struct TpuEmbeddingEngine_CollateMemory_Params {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Reserved private pointer (`NULL`). */
  void *priv_data;
  /** @brief Number of per-task `TpuSerializedProto` memory configs. */
  size_t memory_configs_size;
  /** @brief Pointer to array of `TpuSerializedProto` descriptors. */
  const TpuSerializedProto *memory_configs;
  /** @brief Output merged memory configuration byte length pointer. */
  size_t *merged_memory_config_size;
  /** @brief Output heap-allocated merged memory configuration `char*` pointer.
   */
  char **merged_memory_config;
  /** @brief Optional status pointer. */
  TpuStatus *status;
} TpuEmbeddingEngine_CollateMemory_Params;

/**
 * @brief Configures SparseCore embedding HBM memory
 * (`TpuEmbeddingEngine_ConfigureMemory`).
 * @param params Pointer to `TpuEmbeddingEngine_ConfigureMemory_Params`.
 * @return `0` on success, `-1` on invalid struct size or empty config.
 */
int32_t TpuEmbeddingEngine_ConfigureMemory(
    TpuEmbeddingEngine_ConfigureMemory_Params *params);

/**
 * @brief Collates per-task SparseCore HBM memory configurations
 * (`TpuEmbeddingEngine_CollateMemory`).
 * @param params Pointer to `TpuEmbeddingEngine_CollateMemory_Params`.
 * @return `0` on success, `-1` on invalid struct size or malformed input.
 */
int32_t TpuEmbeddingEngine_CollateMemory(
    TpuEmbeddingEngine_CollateMemory_Params *params);

/**
 * @brief Parameter structure for `TpuEmbeddingEngine_*Computation` entrypoints
 * (`96` bytes).
 */
typedef struct TpuEmbeddingEngine_Computation_Params {
  /** @brief Size of this struct (`96`). */
  size_t struct_size;
  /** @brief Reserved private pointer (`NULL`). */
  void *priv_data;
  /** @brief `TpuEmbeddingConfigurationProto` bytes pointer. */
  const char *tpu_embedding_config_bytes;
  /** @brief `TpuEmbeddingConfigurationProto` byte length. */
  size_t tpu_embedding_config_size;
  /** @brief Deduplication tuple mask bytes pointer. */
  const char *deduplication_tuple_mask_bytes;
  /** @brief Deduplication tuple mask byte length. */
  size_t deduplication_tuple_mask_size;
  /** @brief HBM buffers config bytes pointer. */
  const char *hbm_buffers_config_bytes;
  /** @brief HBM buffers config byte length. */
  size_t hbm_buffers_config_size;
  /** @brief TPU topology bytes pointer. */
  const char *tpu_topology_bytes;
  /** @brief TPU topology byte length. */
  size_t tpu_topology_size;
  /** @brief Output serialized XLA computation proto pointer. */
  TpuSerializedProto *xla_computation_out;
  /** @brief Optional status pointer. */
  TpuStatus *status;
} TpuEmbeddingEngine_Computation_Params;

/**
 * @brief Argument structure for `PJRT_Layouts_Topology_GetDefaultLayout` (`56`
 * bytes).
 */
typedef struct PJRT_Layouts_DefaultLayout_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input topology or client handle. */
  void *topology;
  /** @brief Element type (`PJRT_Buffer_Type`). */
  int32_t elem_type;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
  /** @brief Dimension array pointer. */
  const int64_t *dims;
  /** @brief Number of dimensions. */
  size_t num_dims;
  /** @brief Output layout handle (`PJRT_Layouts_MemoryLayout*`). */
  void *layout_out;
} PJRT_Layouts_DefaultLayout_Args;

/**
 * @brief Argument structure for `PJRT_CrossHostTransfers_SendBuffers` and
 * `ReceiveBuffers` (`56` bytes).
 */
typedef struct PJRT_CrossHostTransfers_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Client handle (`PJRT_Client*`). */
  PJRT_Client *client;
  /** @brief Pointer to array of `PJRT_Buffer*` handles. */
  PJRT_Buffer *const *buffers;
  /** @brief Number of buffers in `buffers`. */
  size_t num_buffers;
  /** @brief Cross-host rendez-vous transfer key/tag. */
  size_t transfer_key;
  /** @brief Output completion `PJRT_Event*` handle. */
  PJRT_Event *out_event;
} PJRT_CrossHostTransfers_Args;

/**
 * @brief Argument structure for `PJRT_Layouts_MemoryLayout_Destroy` (`24`
 * bytes).
 */
typedef struct PJRT_Layouts_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Layout handle to destroy (`PJRT_Layouts_MemoryLayout*`). */
  PJRT_Layouts_MemoryLayout *layout;
} PJRT_Layouts_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_RawBuffer_CreateRawAliasOfBuffer` (`32`
 * bytes).
 */
typedef struct PJRT_RawBuffer_Create_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Source `const PJRT_Buffer*` handle. */
  const PJRT_Buffer *buffer;
  /** @brief Output `PJRT_RawBuffer*` handle. */
  PJRT_RawBuffer *raw_buffer_out;
} PJRT_RawBuffer_Create_Args;

/**
 * @brief Argument structure for `PJRT_RawBuffer_Destroy` (`24` bytes).
 */
typedef struct PJRT_RawBuffer_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Raw buffer handle to destroy (`PJRT_RawBuffer*`). */
  PJRT_RawBuffer *raw_buffer;
} PJRT_RawBuffer_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_RawBuffer_GetHostPointer` (`32` bytes).
 */
typedef struct PJRT_RawBuffer_GetHostPointer_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `const PJRT_RawBuffer*` handle. */
  const PJRT_RawBuffer *raw_buffer;
  /** @brief Output device/host data pointer (`void*`). */
  void *host_pointer_out;
} PJRT_RawBuffer_GetHostPointer_Args;

/**
 * @brief Argument structure for `PJRT_RawBuffer_GetOnDeviceSizeInBytes` (`32`
 * bytes).
 */
typedef struct PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `const PJRT_RawBuffer*` handle. */
  const PJRT_RawBuffer *raw_buffer;
  /** @brief Output on-device byte size (`size_t`). */
  size_t on_device_size_in_bytes;
} PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args;

/**
 * @brief Argument structure for `PJRT_RawBuffer_GetMemorySpace` (`32` bytes).
 */
typedef struct PJRT_RawBuffer_GetMemorySpace_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `const PJRT_RawBuffer*` handle. */
  const PJRT_RawBuffer *raw_buffer;
  /** @brief Output `PJRT_Memory*` memory space handle. */
  PJRT_Memory *memory_space_out;
} PJRT_RawBuffer_GetMemorySpace_Args;

/**
 * @brief Argument structure for `PJRT_RawBuffer_CopyRawHostToDevice` and
 * `CopyRawDeviceToHost` (`56` bytes).
 */
typedef struct PJRT_RawBuffer_CopyRaw_Args {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Target or source `PJRT_RawBuffer*` handle. */
  PJRT_RawBuffer *buffer;
  /** @brief Source (`const void*` cast) or destination (`void*`) host pointer.
   */
  void *host_ptr;
  /** @brief Byte offset within the raw buffer (`>= 0`). */
  int64_t offset;
  /** @brief Number of bytes to transfer (`>= 0`). */
  int64_t transfer_size;
  /** @brief Output completion `PJRT_Event*` handle. */
  PJRT_Event *event;
} PJRT_RawBuffer_CopyRaw_Args;

/**
 * @brief Queries default TPU memory layout
 * (`PJRT_Layouts_Topology_GetDefaultLayout`).
 * @param raw_args Pointer to `PJRT_Layouts_DefaultLayout_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Layouts_Topology_GetDefaultLayout(void *raw_args);

/**
 * @brief Destroys a `PJRT_Layouts_MemoryLayout`
 * (`PJRT_Layouts_MemoryLayout_Destroy`).
 * @param raw_args Pointer to `PJRT_Layouts_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Layouts_MemoryLayout_Destroy(void *raw_args);

/**
 * @brief Creates a `PJRT_RawBuffer` alias of a `PJRT_Buffer`
 * (`PJRT_RawBuffer_CreateRawAliasOfBuffer`).
 * @param raw_args Pointer to `PJRT_RawBuffer_Create_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_RawBuffer_CreateRawAliasOfBuffer(void *raw_args);

/**
 * @brief Destroys a `PJRT_RawBuffer` (`PJRT_RawBuffer_Destroy`).
 * @param raw_args Pointer to `PJRT_RawBuffer_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_RawBuffer_Destroy(void *raw_args);

/**
 * @brief Queries the host/device pointer of a `PJRT_RawBuffer`
 * (`PJRT_RawBuffer_GetHostPointer`).
 * @param raw_args Pointer to `PJRT_RawBuffer_GetHostPointer_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_RawBuffer_GetHostPointer(void *raw_args);

/**
 * @brief Queries the on-device byte size of a `PJRT_RawBuffer`
 * (`PJRT_RawBuffer_GetOnDeviceSizeInBytes`).
 * @param raw_args Pointer to `PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_RawBuffer_GetOnDeviceSizeInBytes(void *raw_args);

/**
 * @brief Queries the `PJRT_Memory*` space of a `PJRT_RawBuffer`
 * (`PJRT_RawBuffer_GetMemorySpace`).
 * @param raw_args Pointer to `PJRT_RawBuffer_GetMemorySpace_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_RawBuffer_GetMemorySpace(void *raw_args);

/**
 * @brief Copies `transfer_size` bytes from host memory into a `PJRT_RawBuffer`
 * at `offset` (`PJRT_RawBuffer_CopyRawHostToDevice`).
 * @param raw_args Pointer to `PJRT_RawBuffer_CopyRaw_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_RawBuffer_CopyRawHostToDevice(void *raw_args);

/**
 * @brief Copies `transfer_size` bytes from a `PJRT_RawBuffer` at `offset` into
 * host memory (`PJRT_RawBuffer_CopyRawDeviceToHost`).
 * @param raw_args Pointer to `PJRT_RawBuffer_CopyRaw_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_RawBuffer_CopyRawDeviceToHost(void *raw_args);

/**
 * @brief Initiates a cross-host DCN send transfer
 * (`PJRT_CrossHostTransfers_SendBuffers`).
 * @param raw_args Pointer to `PJRT_CrossHostTransfers_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_CrossHostTransfers_SendBuffers(void *raw_args);

/**
 * @brief Initiates a cross-host DCN receive transfer
 * (`PJRT_CrossHostTransfers_ReceiveBuffers`).
 * @param raw_args Pointer to `PJRT_CrossHostTransfers_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_CrossHostTransfers_ReceiveBuffers(void *raw_args);

/**
 * @brief Argument structure for `PJRT_Megascale_CreateDefaultConfig` (`32`
 * bytes).
 */
typedef struct PJRT_Megascale_CreateDefaultConfig_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Optional `const PJRT_TopologyDescription*` handle. */
  const PJRT_TopologyDescription *topology;
  /** @brief Output `PJRT_MultiSlice_Config*` handle. */
  PJRT_MultiSlice_Config *config_out;
} PJRT_Megascale_CreateDefaultConfig_Args;

/**
 * @brief Argument structure for `PJRT_MultiSlice_Config_Destroy` (`24` bytes).
 */
typedef struct PJRT_MultiSlice_Config_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Multi-slice configuration handle to destroy. */
  PJRT_MultiSlice_Config *config;
} PJRT_MultiSlice_Config_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_MultiSlice_Config_NumSlices` (`32`
 * bytes).
 */
typedef struct PJRT_MultiSlice_Config_NumSlices_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `const PJRT_MultiSlice_Config*` handle. */
  const PJRT_MultiSlice_Config *config;
  /** @brief Output number of slices. */
  size_t num_slices;
} PJRT_MultiSlice_Config_NumSlices_Args;

/**
 * @brief Argument structure for `PJRT_MultiSlice_Config_NumDevicesPerSlice`
 * (`40` bytes).
 */
typedef struct PJRT_MultiSlice_Config_NumDevicesPerSlice_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `const PJRT_MultiSlice_Config*` handle. */
  const PJRT_MultiSlice_Config *config;
  /** @brief Output number of devices per slice. */
  size_t num_devices_per_slice_map;
  /** @brief Output number of slices. */
  size_t num_slices;
} PJRT_MultiSlice_Config_NumDevicesPerSlice_Args;

/**
 * @brief Argument structure for `PJRT_MultiSlice_Config_SliceId` (`32` bytes).
 */
typedef struct PJRT_MultiSlice_Config_SliceId_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `const PJRT_MultiSlice_Config*` handle. */
  const PJRT_MultiSlice_Config *config;
  /** @brief Output local slice ID. */
  size_t slice_id;
} PJRT_MultiSlice_Config_SliceId_Args;

/**
 * @brief Argument structure for `PJRT_MultiSlice_Config_Serialize` (`48`
 * bytes).
 */
typedef struct PJRT_MultiSlice_Config_Serialize_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `const PJRT_MultiSlice_Config*` handle. */
  const PJRT_MultiSlice_Config *config;
  /** @brief Output serialized protobuf byte pointer. */
  const char *serialized_bytes;
  /** @brief Output serialized protobuf byte length. */
  size_t serialized_bytes_size;
  /** @brief Output metadata holder handle (`PJRT_ExecutableMetadata_Destroy`).
   */
  PJRT_ExecutableMetadata_Handle *serialized_config;
} PJRT_MultiSlice_Config_Serialize_Args;

/**
 * @brief Creates a default `PJRT_MultiSlice_Config`
 * (`PJRT_Megascale_CreateDefaultConfig`).
 * @param raw_args Pointer to `PJRT_Megascale_CreateDefaultConfig_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Megascale_CreateDefaultConfig(void *raw_args);

/**
 * @brief Destroys a `PJRT_MultiSlice_Config`
 * (`PJRT_MultiSlice_Config_Destroy`).
 * @param raw_args Pointer to `PJRT_MultiSlice_Config_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_MultiSlice_Config_Destroy(void *raw_args);

/**
 * @brief Queries slice count on `PJRT_MultiSlice_Config`
 * (`PJRT_MultiSlice_Config_NumSlices`).
 * @param raw_args Pointer to `PJRT_MultiSlice_Config_NumSlices_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_MultiSlice_Config_NumSlices(void *raw_args);

/**
 * @brief Queries devices-per-slice count on `PJRT_MultiSlice_Config`
 * (`PJRT_MultiSlice_Config_NumDevicesPerSlice`).
 * @param raw_args Pointer to `PJRT_MultiSlice_Config_NumDevicesPerSlice_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_MultiSlice_Config_NumDevicesPerSlice(void *raw_args);

/**
 * @brief Queries local slice ID on `PJRT_MultiSlice_Config`
 * (`PJRT_MultiSlice_Config_SliceId`).
 * @param raw_args Pointer to `PJRT_MultiSlice_Config_SliceId_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_MultiSlice_Config_SliceId(void *raw_args);

/**
 * @brief Serializes a `PJRT_MultiSlice_Config` to protobuf bytes
 * (`PJRT_MultiSlice_Config_Serialize`).
 * @param raw_args Pointer to `PJRT_MultiSlice_Config_Serialize_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_MultiSlice_Config_Serialize(void *raw_args);

/**
 * @brief Argument structure for `PJRT_XlaTransform_Register` (`40` bytes).
 */
typedef struct PJRT_XlaTransform_Register_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief UTF-8 pass name pointer. */
  const char *name;
  /** @brief Byte length of `name`. */
  size_t name_size;
  /** @brief Transform callback/pass identifier word. */
  size_t transform_fn;
} PJRT_XlaTransform_Register_Args;

/**
 * @brief Argument structure for `PJRT_XlaTransform_Unregister` (`32` bytes).
 */
typedef struct PJRT_XlaTransform_Unregister_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief UTF-8 pass name pointer. */
  const char *name;
  /** @brief Byte length of `name`. */
  size_t name_size;
} PJRT_XlaTransform_Unregister_Args;

/**
 * @brief Argument structure for `PJRT_XlaTransform_List` (`40` bytes).
 */
typedef struct PJRT_XlaTransform_List_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Output array of registered transform C-string pointers. */
  const char *const *names_out;
  /** @brief Output number of registered transforms. */
  size_t num_names_out;
  /** @brief Output array of transform name byte lengths. */
  const size_t *name_sizes_out;
} PJRT_XlaTransform_List_Args;

/**
 * @brief Registers a custom XLA compiler transform pass
 * (`PJRT_XlaTransform_Register`).
 * @param raw_args Pointer to `PJRT_XlaTransform_Register_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_XlaTransform_Register(void *raw_args);

/**
 * @brief Unregisters a custom XLA compiler transform pass
 * (`PJRT_XlaTransform_Unregister`).
 * @param raw_args Pointer to `PJRT_XlaTransform_Unregister_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_XlaTransform_Unregister(void *raw_args);

/**
 * @brief Lists registered custom XLA compiler transform passes
 * (`PJRT_XlaTransform_List`).
 * @param raw_args Pointer to `PJRT_XlaTransform_List_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_XlaTransform_List(void *raw_args);

/**
 * @brief Binary slice configuration record returned by
 * `PJRT_TpuTopology_GetSliceConfig` and `GetSliceConfigs` (`56` bytes).
 */
typedef struct PJRT_TpuTopology_SliceConfig {
  /** @brief Pointer to slice configuration name UTF-8 bytes. */
  const char *name;
  /** @brief Byte length of `name`. */
  size_t name_len;
  /** @brief Mesh dimensions along up to 4 axes (`[x, y, z, w]`). */
  int32_t dimensions[4];
  /** @brief Torus wrap-around flags along up to 4 axes. */
  bool wraps[4];
  /** @brief Number of active dimensions (`2` or `3`). */
  size_t num_dimensions;
  /** @brief Whether twisted torus routing is enabled. */
  bool twist;
  /** @brief Trailing 7-byte alignment padding (`56` bytes total). */
  uint8_t pad[7];
} PJRT_TpuTopology_SliceConfig;

/**
 * @brief Argument structure for `PJRT_TpuTopology_ComputeSubsliceForDevices`
 * (`64` bytes).
 */
typedef struct PJRT_TpuTopology_ComputeSubsliceForDevices_Args {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Topology description handle. */
  const void *topology;
  /** @brief Subslice dimension bounds array pointer (`int32_t*`). */
  const int32_t *subslice_dims;
  /** @brief Number of subslice dimensions. */
  size_t num_subslice_dims;
  /** @brief Device ID array pointer (`int32_t*`). */
  const int32_t *device_ids;
  /** @brief Number of devices in `device_ids`. */
  size_t num_devices;
  /** @brief Output subslice origin coordinates array pointer (`int32_t*`). */
  int32_t *subslice_origin_out;
} PJRT_TpuTopology_ComputeSubsliceForDevices_Args;

/**
 * @brief Argument structure for `PJRT_TpuTopology_ProcessCoordFromId` and
 * `PJRT_TpuTopology_ChipIdFromCoord` (`48` bytes).
 */
typedef struct PJRT_TpuTopology_MappingQuery_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Topology description handle. */
  const void *topology;
  /** @brief Input process ID or `const int32_t[3]` coordinate pointer. */
  size_t param0;
  /** @brief Output primary coordinate pointer or chip ID. */
  size_t out_first;
  /** @brief Output secondary coordinate count or index. */
  size_t out_second;
} PJRT_TpuTopology_MappingQuery_Args;

/**
 * @brief Queries 3D process coordinates `(x, y, z)` for a process ID
 * (`PJRT_TpuTopology_ProcessCoordFromId`).
 * @param raw_args Pointer to `PJRT_TpuTopology_MappingQuery_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_TpuTopology_ProcessCoordFromId(void *raw_args);

/**
 * @brief Queries the global chip ID for 3D chip coordinates `(x, y, z)`
 * (`PJRT_TpuTopology_ChipIdFromCoord`).
 * @param raw_args Pointer to `PJRT_TpuTopology_MappingQuery_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_TpuTopology_ChipIdFromCoord(void *raw_args);

/**
 * @brief Computes subslice origin coordinates for a subset of TPU devices
 * (`PJRT_TpuTopology_ComputeSubsliceForDevices`).
 * @param raw_args Pointer to `PJRT_TpuTopology_ComputeSubsliceForDevices_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_TpuTopology_ComputeSubsliceForDevices(void *raw_args);

/**
 * @brief Argument structure for `PJRT_TpuExecutable_GetTargetArguments` and
 * `GetHloModuleWithConfig` (`48` bytes).
 */
typedef struct PJRT_TpuExecutable_ProtoQuery_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `PJRT_Executable*` handle. */
  void *executable;
  /** @brief Output serialized bytes pointer word. */
  size_t serialized_bytes;
  /** @brief Output serialized byte length. */
  size_t serialized_bytes_size;
  /** @brief Output metadata holder handle. */
  void *holder;
} PJRT_TpuExecutable_ProtoQuery_Args;

/**
 * @brief Argument structure for `PJRT_ExecutableMetadata_Destroy` (`24` bytes).
 */
typedef struct PJRT_Metadata_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Metadata holder handle to destroy. */
  void *metadata;
} PJRT_Metadata_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_TpuExecutable_GetCompiledMemoryStats`
 * (`64` bytes).
 */
typedef struct PJRT_TpuExecutable_GetCompiledMemoryStats_Args {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `PJRT_Executable*` handle. */
  void *executable;
  /** @brief Output generated code size in bytes. */
  int64_t generated_code_size_in_bytes;
  /** @brief Output argument size in bytes. */
  int64_t argument_size_in_bytes;
  /** @brief Output result size in bytes. */
  int64_t output_size_in_bytes;
  /** @brief Output aliased size in bytes. */
  int64_t alias_size_in_bytes;
  /** @brief Output temporary scratchpad size in bytes. */
  int64_t temp_size_in_bytes;
} PJRT_TpuExecutable_GetCompiledMemoryStats_Args;

/**
 * @brief Argument structure for `PJRT_Megascale_*` 40-byte data/query
 * operations (`40` bytes).
 */
typedef struct PJRT_Megascale_Data_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input handle or field tag. */
  size_t handle;
  /** @brief Output primary pointer or value word. */
  size_t out_first;
  /** @brief Output secondary length or value word. */
  size_t out_second;
} PJRT_Megascale_Data_Args;

/**
 * @brief Argument structure for `PJRT_Shardings_ParameterShardings` and
 * `OutputShardings` (`48` bytes).
 */
typedef struct PJRT_Shardings_PJRT_Executable_Shardings_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input `PJRT_Executable*` handle. */
  void *executable;
  /** @brief Output number of sharding items. */
  size_t num_items;
  /** @brief Output array of serialized `OpSharding` byte pointers. */
  const char *const *shardings;
  /** @brief Output array of serialized `OpSharding` byte lengths. */
  const size_t *sharding_sizes;
} PJRT_Shardings_PJRT_Executable_Shardings_Args;

/**
 * @brief Queries serialized `TargetArgumentsProto` for an executable
 * (`PJRT_TpuExecutable_GetTargetArguments`).
 * @param raw_args Pointer to `PJRT_TpuExecutable_ProtoQuery_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_TpuExecutable_GetTargetArguments(void *raw_args);

/**
 * @brief Queries serialized `HloModuleProtoWithConfig` for an executable
 * (`PJRT_TpuExecutable_GetHloModuleWithConfig`).
 * @param raw_args Pointer to `PJRT_TpuExecutable_ProtoQuery_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_TpuExecutable_GetHloModuleWithConfig(void *raw_args);

/**
 * @brief Queries compiled memory statistics for a TPU executable
 * (`PJRT_TpuExecutable_GetCompiledMemoryStats`).
 * @param raw_args Pointer to `PJRT_TpuExecutable_GetCompiledMemoryStats_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_TpuExecutable_GetCompiledMemoryStats(void *raw_args);

/**
 * @brief Sets a `TpuCompilationEnvironmentProto` field override
 * (`PJRT_TpuExecutable_SetTpuCompilationEnv`).
 * @param raw_args Pointer to `PJRT_Megascale_Query_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_TpuExecutable_SetTpuCompilationEnv(void *raw_args);

/**
 * @brief Queries a `TpuCompilationEnvironmentProto` field as a string
 * (`PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString`).
 * @param raw_args Pointer to `PJRT_TpuExecutable_ProtoQuery_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *
PJRT_TpuExecutable_GetTpuCompilationEnvFieldAsString(void *raw_args);

/**
 * @brief Destroys an `ExecutableMetadata` holder
 * (`PJRT_ExecutableMetadata_Destroy`).
 * @param raw_args Pointer to `PJRT_Metadata_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_ExecutableMetadata_Destroy(void *raw_args);

/**
 * @brief Argument structure for `PJRT_ExecutableMetadata_Get` and
 * `PJRT_AbiVersion_*` 32-byte queries (`32` bytes).
 */
typedef struct PJRT_Metadata_Get_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Input handle (`PJRT_Executable*` or `PJRT_Client*`). */
  const void *handle;
  /** @brief Output metadata or ABI version handle word. */
  size_t metadata_out;
} PJRT_Metadata_Get_Args;

/**
 * @brief Queries `PJRT_ExecutableMetadata` for an executable
 * (`PJRT_ExecutableMetadata_Get`).
 * @param raw_args Pointer to `PJRT_Metadata_Get_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_ExecutableMetadata_Get(void *raw_args);

/**
 * @brief Allocates pinned host memory via `PJRT_HostMemoryAllocator_Extension`
 * (`PJRT_HostMemoryAllocator_Allocate`).
 * @param raw_args Pointer to `PJRT_HostMemoryAllocator_Allocate_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_HostMemoryAllocator_Allocate(void *raw_args);

/**
 * @brief Deleter callback for host memory buffers allocated via
 * `PJRT_HostMemoryAllocator_Allocate` (`pjrt_host_memory_deleter`).
 * @param holder Opaque holder pointer returned in `deleter_arg`.
 */
void pjrt_host_memory_deleter(void *holder);

/**
 * @brief Argument structure for `PJRT_TpuExecutable_SetTpuCompilationEnv`
 * (`40` bytes).
 */
typedef struct PJRT_TpuExecutable_SetTpuCompilationEnv_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Optional `PJRT_Executable*` handle. */
  PJRT_Executable *executable;
  /** @brief Optional serialized `TpuCompilationEnvironmentProto` bytes. */
  const uint8_t *serialized_env;
  /** @brief Input byte length (overwritten with updated override count). */
  size_t serialized_env_size;
} PJRT_TpuExecutable_SetTpuCompilationEnv_Args;

/**
 * @brief Argument structure for `PJRT_AbiVersion_ClientRuntime` and
 * `ExecutableGet` (`32` bytes).
 */
typedef struct PJRT_AbiVersion_Get_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Client or executable handle (`const void*`). */
  const void *handle;
  /** @brief Output `PJRT_AbiVersion*` handle. */
  PJRT_AbiVersion *abi_version_out;
} PJRT_AbiVersion_Get_Args;

/**
 * @brief Argument structure for `PJRT_AbiVersion_RuntimeDestroy` and
 * `ExecutableDestroy` (`24` bytes).
 */
typedef struct PJRT_AbiVersion_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief `PJRT_AbiVersion*` handle to destroy. */
  PJRT_AbiVersion *abi_version;
} PJRT_AbiVersion_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_AbiVersion_RuntimeCompatibleWith*` (`40`
 * bytes).
 */
typedef struct PJRT_AbiVersion_IsCompatible_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Runtime `const PJRT_AbiVersion*` handle. */
  const PJRT_AbiVersion *abi_version;
  /** @brief Peer runtime or executable `const PJRT_AbiVersion*` handle. */
  const PJRT_AbiVersion *other_abi_version;
  /** @brief Output compatibility flag (`1` = compatible, `0` = incompatible).
   */
  size_t is_compatible_out;
} PJRT_AbiVersion_IsCompatible_Args;

/**
 * @brief Argument structure for `PJRT_AbiVersion_RuntimeFromProto` and
 * `ExecutableFromProto` (`40` bytes).
 */
typedef struct PJRT_AbiVersion_FromProto_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Serialized ABI version protobuf bytes pointer. */
  const char *serialized_proto;
  /** @brief Byte length of `serialized_proto`. */
  size_t serialized_proto_size;
  /** @brief Output `PJRT_AbiVersion*` handle. */
  PJRT_AbiVersion *abi_version_out;
} PJRT_AbiVersion_FromProto_Args;

/**
 * @brief Queries runtime ABI version for a client
 * (`PJRT_AbiVersion_ClientRuntime`).
 * @param raw_args Pointer to `PJRT_AbiVersion_Get_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_ClientRuntime(void *raw_args);

/**
 * @brief Queries ABI version for an executable
 * (`PJRT_AbiVersion_ExecutableGet`).
 * @param raw_args Pointer to `PJRT_AbiVersion_Get_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_ExecutableGet(void *raw_args);

/**
 * @brief Destroys a runtime `PJRT_AbiVersion` handle
 * (`PJRT_AbiVersion_RuntimeDestroy`).
 * @param raw_args Pointer to `PJRT_AbiVersion_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_RuntimeDestroy(void *raw_args);

/**
 * @brief Destroys an executable `PJRT_AbiVersion` handle
 * (`PJRT_AbiVersion_ExecutableDestroy`).
 * @param raw_args Pointer to `PJRT_AbiVersion_Destroy_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_ExecutableDestroy(void *raw_args);

/**
 * @brief Checks compatibility between two runtime ABI versions
 * (`PJRT_AbiVersion_RuntimeCompatibleWithRuntime`).
 * @param raw_args Pointer to `PJRT_AbiVersion_IsCompatible_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_RuntimeCompatibleWithRuntime(void *raw_args);

/**
 * @brief Checks compatibility between runtime and executable ABI versions
 * (`PJRT_AbiVersion_RuntimeCompatibleWithExecutable`).
 * @param raw_args Pointer to `PJRT_AbiVersion_IsCompatible_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_RuntimeCompatibleWithExecutable(void *raw_args);

/**
 * @brief Deserializes a runtime `PJRT_AbiVersion` from protobuf bytes
 * (`PJRT_AbiVersion_RuntimeFromProto`).
 * @param raw_args Pointer to `PJRT_AbiVersion_FromProto_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_RuntimeFromProto(void *raw_args);

/**
 * @brief Deserializes an executable `PJRT_AbiVersion` from protobuf bytes
 * (`PJRT_AbiVersion_ExecutableFromProto`).
 * @param raw_args Pointer to `PJRT_AbiVersion_FromProto_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_ExecutableFromProto(void *raw_args);

/**
 * @brief Serializes runtime ABI version to protobuf
 * (`PJRT_AbiVersion_RuntimeToProto`).
 * @param raw_args Pointer to `PJRT_TpuExecutable_ProtoQuery_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_RuntimeToProto(void *raw_args);

/**
 * @brief Serializes executable ABI version to protobuf
 * (`PJRT_AbiVersion_ExecutableToProto`).
 * @param raw_args Pointer to `PJRT_TpuExecutable_ProtoQuery_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_ExecutableToProto(void *raw_args);

/**
 * @brief Queries platform ID from runtime ABI version
 * (`PJRT_AbiVersion_RuntimePlatformId`).
 * @param raw_args Pointer to `PJRT_Metadata_Get_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_AbiVersion_RuntimePlatformId(void *raw_args);

/**
 * @brief Queries parameter `OpSharding` protos for an executable
 * (`PJRT_Shardings_ParameterShardings`).
 * @param raw_args Pointer to `PJRT_Shardings_PJRT_Executable_Shardings_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Shardings_ParameterShardings(void *raw_args);

/**
 * @brief Queries output shardings for an executable
 * (`PJRT_Shardings_OutputShardings`).
 * @param raw_args Pointer to `PJRT_Shardings_PJRT_Executable_Shardings_Args`.
 * @return `nullptr` on success or `PJRT_Error*` on failure.
 */
PJRT_Error *PJRT_Shardings_OutputShardings(void *raw_args);

/**
 * @brief Emits a canonical `proto3` `.proto` schema string for
 * `full_message_name` into `out_buf` (`libtpu_rs_emit_proto_schema`).
 * @param full_message_name Null-terminated fully-qualified protobuf message
 * name (e.g., `"xla.TileProto"`).
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes (including null terminator).
 * @return Full UTF-8 byte length of the emitted `.proto` schema, or `0` if
 * `full_message_name` is null or unknown.
 */
size_t libtpu_rs_emit_proto_schema(const char *full_message_name, char *out_buf,
                                   size_t buf_len);

/**
 * @brief Creates a new in-memory `DistributedCoordinator` handle
 * (`libtpu_rs_coordinator_create`).
 * @return Newly allocated coordinator handle pointer.
 */
void *libtpu_rs_coordinator_create(void);

/**
 * @brief Destroys a coordinator handle created by
 * `libtpu_rs_coordinator_create` (`libtpu_rs_coordinator_destroy`).
 * @param coordinator Coordinator handle pointer (may be `nullptr`).
 */
void libtpu_rs_coordinator_destroy(void *coordinator);

/**
 * @brief Inserts a key-value entry into a coordinator handle
 * (`libtpu_rs_coordinator_put_kv`).
 * @param coordinator Coordinator handle pointer.
 * @param key Null-terminated UTF-8 key string.
 * @param val Value byte buffer pointer.
 * @param val_len Byte length of `val`.
 * @return `LibTpuCStatus` indicating success or error.
 */
LibTpuCStatus libtpu_rs_coordinator_put_kv(void *coordinator, const char *key,
                                           const uint8_t *val, size_t val_len);

/**
 * @brief Looks up a key-value entry from a coordinator handle
 * (`libtpu_rs_coordinator_get_kv`).
 * @param coordinator Coordinator handle pointer.
 * @param key Null-terminated UTF-8 key string.
 * @param out_buf Optional destination byte buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Byte length of the value, or `0` if missing or invalid.
 */
size_t libtpu_rs_coordinator_get_kv(const void *coordinator, const char *key,
                                    uint8_t *out_buf, size_t buf_len);

/**
 * @brief Disassembles a `PJRT_LoadedExecutable` into a multi-line `DeepSea` LLO
 * assembly listing (`libtpu_rs_disassemble_executable_llo`).
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Full UTF-8 byte length of the LLO listing, or `0` on invalid input.
 */
size_t
libtpu_rs_disassemble_executable_llo(const PJRT_LoadedExecutable *executable,
                                     char *out_buf, size_t buf_len);

/**
 * @brief Decodes a raw or Riegeli-framed `asic_sw.CoreDump` payload into
 * canonical JSON (`libtpu_rs_read_core_dump`).
 * @param raw_bytes Pointer to raw or Riegeli-framed `CoreDump` bytes.
 * @param raw_len Byte length of `raw_bytes`.
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Full UTF-8 byte length of the JSON output, or `0` on invalid input.
 */
size_t libtpu_rs_read_core_dump(const uint8_t *raw_bytes, size_t raw_len,
                                char *out_buf, size_t buf_len);

/**
 * @brief Decodes a raw or Riegeli-framed `AllCoreStateSummaries` payload into
 * canonical JSON (`libtpu_rs_read_stall_summaries`).
 * @param raw_bytes Pointer to raw or Riegeli-framed `AllCoreStateSummaries`
 * bytes.
 * @param raw_len Byte length of `raw_bytes`.
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Full UTF-8 byte length of the JSON output, or `0` on invalid input.
 */
size_t libtpu_rs_read_stall_summaries(const uint8_t *raw_bytes, size_t raw_len,
                                      char *out_buf, size_t buf_len);

/**
 * @brief Decodes a raw or Riegeli-framed `CompilerMetadata` payload into
 * canonical JSON (`libtpu_rs_read_compiler_metadata`).
 * @param raw_bytes Pointer to raw or Riegeli-framed `CompilerMetadata` bytes.
 * @param raw_len Byte length of `raw_bytes`.
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Full UTF-8 byte length of the JSON output, or `0` on invalid input.
 */
size_t libtpu_rs_read_compiler_metadata(const uint8_t *raw_bytes,
                                        size_t raw_len, char *out_buf,
                                        size_t buf_len);

/**
 * @brief OpenXLA Typed FFI API version structure (`XLA_FFI_Api_Version`, `24`
 * bytes, v0.2).
 */
typedef struct XLA_FFI_Api_Version {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Major version (`0`). */
  int32_t major_version;
  /** @brief Minor version (`2`). */
  int32_t minor_version;
} XLA_FFI_Api_Version;

/**
 * @brief OpenXLA Typed FFI buffer descriptor passed inside `XLA_FFI_CallFrame`
 * (`XLA_FFI_Buffer`, `40` bytes).
 */
typedef struct XLA_FFI_Buffer {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Element data type (`PJRT_Buffer_Type`). */
  int32_t dtype;
  /** @brief Rank of the buffer (`dims` length). */
  int32_t rank;
  /** @brief Mutable device/host data pointer. */
  void *data;
  /** @brief Pointer to `rank` dimension extents (`const int64_t*`). */
  const int64_t *dims;
} XLA_FFI_Buffer;

struct XLA_FFI_Api;

/**
 * @brief OpenXLA Typed FFI call frame passed to `XLA_FFI_Handler` callbacks
 * (`XLA_FFI_CallFrame`, `64` bytes).
 */
typedef struct XLA_FFI_CallFrame {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Pointer to the host `XLA_FFI_Api` vtable. */
  const struct XLA_FFI_Api *api;
  /** @brief Opaque execution context pointer. */
  void *ctx;
  /** @brief Execution stage (`0 = Instantiate`, `3 = Execute`). */
  int32_t stage;
  /** @brief Number of input `XLA_FFI_Buffer` arguments. */
  uint32_t num_args;
  /** @brief Array of `num_args` input `XLA_FFI_Buffer` pointers. */
  const XLA_FFI_Buffer *const *args;
  /** @brief Number of output `XLA_FFI_Buffer` return slots. */
  size_t num_rets;
  /** @brief Array of `num_rets` output `XLA_FFI_Buffer` pointers. */
  XLA_FFI_Buffer *const *rets;
} XLA_FFI_CallFrame;

/**
 * @brief OpenXLA Typed FFI handler callback signature (`XLA_FFI_Handler`).
 */
typedef PJRT_Error *(*XLA_FFI_Handler)(XLA_FFI_CallFrame *);

/**
 * @brief OpenXLA Typed FFI vtable (`XLA_FFI_Api`, `56` bytes, v0.2).
 */
typedef struct XLA_FFI_Api {
  /** @brief Size of this struct (`56`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Embedded `XLA_FFI_Api_Version` (`0.2`). */
  XLA_FFI_Api_Version api_version;
  /** @brief Handler registration entrypoint (`PJRT_FFI_Register_Handler`). */
  PjrtApiFn register_handler;
  /** @brief Type ID registration entrypoint (`PJRT_FFI_TypeID_Register`). */
  PjrtApiFn register_type_id;
} XLA_FFI_Api;

/**
 * @brief Registers an OpenXLA Typed FFI v0.2 `XLA_FFI_Handler` callback under
 * `target_name` (`libtpu_rs_register_ffi_handler`).
 * @param target_name Null-terminated UTF-8 custom-call target name.
 * @param handler Function pointer matching `XLA_FFI_Handler`.
 * @return `LibTpuCStatus` indicating success (`code == 0`) or error.
 */
LibTpuCStatus libtpu_rs_register_ffi_handler(const char *target_name,
                                             XLA_FFI_Handler handler);

/**
 * @brief Formats a human-readable physical register allocation and `VMEM` spill
 * summary for `executable` (`libtpu_rs_inspect_register_allocation`).
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Full UTF-8 byte length of the summary string, or `0` on invalid
 * input.
 */
size_t
libtpu_rs_inspect_register_allocation(const PJRT_LoadedExecutable *executable,
                                      char *out_buf, size_t buf_len);

/**
 * @brief Serializes the wire-compatible `xla.BufferAssignmentProto` for
 * `executable` into `out_buf`
 * (`libtpu_rs_executable_buffer_assignment_proto`).
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @param out_buf Optional destination byte buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Full encoded byte length of `BufferAssignmentProto`, or `0` on
 * invalid input.
 */
size_t libtpu_rs_executable_buffer_assignment_proto(
    const PJRT_LoadedExecutable *executable, uint8_t *out_buf, size_t buf_len);

/**
 * @brief Formats a canonical hardware chip configuration summary for the active
 * TPU generation (`libtpu_rs_query_chip_config_summary`).
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Full UTF-8 byte length of the summary string.
 */
size_t libtpu_rs_query_chip_config_summary(char *out_buf, size_t buf_len);

/**
 * @brief Computes the shortest 3D Torus optical ICI hop count between
 * `(src_x, src_y, src_z)` and `(dst_x, dst_y, dst_z)`
 * (`libtpu_rs_compute_ici_route`).
 * @param src_x Source X chip coordinate.
 * @param src_y Source Y chip coordinate.
 * @param src_z Source Z chip coordinate.
 * @param dst_x Destination X chip coordinate.
 * @param dst_y Destination Y chip coordinate.
 * @param dst_z Destination Z chip coordinate.
 * @param wrap_around Non-zero (`1`) to enable twisted-torus wrap-around links.
 * @return Shortest hop count along the 3D Torus mesh.
 */
uint32_t libtpu_rs_compute_ici_route(uint32_t src_x, uint32_t src_y,
                                     uint32_t src_z, uint32_t dst_x,
                                     uint32_t dst_y, uint32_t dst_z,
                                     int32_t wrap_around);

/**
 * @brief Resolves a hierarchical `DeepSea` CSR path in the 13,261+ CSR catalog
 * (`libtpu_rs_lookup_csr_by_path`).
 * @param path Null-terminated hierarchical CSR path string.
 * @return Physical BAR0 MMIO byte offset, or `UINT64_MAX` if not found.
 */
uint64_t libtpu_rs_lookup_csr_by_path(const char *path);

/**
 * @brief Resolves a physical BAR0 MMIO byte offset in the 13,261+ CSR catalog
 * (`libtpu_rs_lookup_csr_by_offset`).
 * @param byte_offset Physical BAR0 MMIO byte offset.
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return UTF-8 byte length of the CSR register path, or `0` if not found.
 */
size_t libtpu_rs_lookup_csr_by_offset(uint64_t byte_offset, char *out_buf,
                                      size_t buf_len);

/**
 * @brief Encodes a textual MLIR module into a standard upstream `ML\xefR`
 * bytecode container and compiles it into `exec_out`
 * (`libtpu_rs_compile_standard_mlir_bytecode`).
 * @param client Pointer to `PJRT_Client`.
 * @param mlir_source Null-terminated UTF-8 MLIR module text.
 * @param exec_out Output pointer receiving `PJRT_LoadedExecutable*`.
 * @return `LibTpuCStatus` indicating compilation success or failure.
 */
LibTpuCStatus
libtpu_rs_compile_standard_mlir_bytecode(PJRT_Client *client,
                                         const char *mlir_source,
                                         PJRT_LoadedExecutable **exec_out);

/**
 * @brief Invokes one of the 19 `tensorflow.CoordinationService` RPC methods
 * using 5-byte gRPC Length-Prefixed-Message framing
 * (`libtpu_rs_coordinator_invoke_grpc_method`).
 * @param coordinator Coordinator handle pointer.
 * @param grpc_path Null-terminated HTTP/2 gRPC method path.
 * @param req_frame Pointer to 5-byte gRPC-framed request message.
 * @param req_len Byte length of `req_frame`.
 * @param out_buf Optional destination byte buffer for the gRPC response frame.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Byte length of the gRPC response frame, or `0` on error.
 */
size_t libtpu_rs_coordinator_invoke_grpc_method(
    const void *coordinator, const char *grpc_path, const uint8_t *req_frame,
    size_t req_len, uint8_t *out_buf, size_t buf_len);

/**
 * @brief Generates serialized `tensorflow.ProfileToolData` payload bytes for
 * `tool_name` (`libtpu_rs_profiler_collect_tool_data`).
 * @param tool_name Null-terminated tool name string.
 * @param out_buf Optional destination byte buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Byte length of the tool data payload, or `0` if `tool_name` is null.
 */
size_t libtpu_rs_profiler_collect_tool_data(const char *tool_name,
                                            uint8_t *out_buf, size_t buf_len);

/**
 * @brief Verifies all 293 embedded `protodesc_cold` descriptor catalog mappings
 * (`libtpu_rs_verify_all_293_protodesc_catalog`).
 * @param out_catalog_count Output pointer receiving the verified catalog entry
 * count (`293`).
 * @return `LibTpuCStatus` indicating verification status.
 */
LibTpuCStatus
libtpu_rs_verify_all_293_protodesc_catalog(size_t *out_catalog_count);

/**
 * @brief Executes a compiled `PJRT_LoadedExecutable` on a dual-`TensorCore` +
 * quad-`SparseCore` `MultiCoreChipVmState` (`libtpu_rs_multicore_vm_execute`).
 * @param executable Pointer to `const PJRT_LoadedExecutable`.
 * @param core0_in Pointer to `tc_0` input bytes.
 * @param core0_len Byte length of `core0_in`.
 * @param core1_in Pointer to `tc_1` input bytes.
 * @param core1_len Byte length of `core1_in`.
 * @param out_core0 Destination buffer receiving `tc_0` output bytes.
 * @param max_out0 Capacity of `out_core0` in bytes.
 * @param out_sparse_lookups Optional output pointer receiving completed
 * `SparseCore` lookup count.
 * @return `LibTpuCStatus` indicating execution status.
 */
LibTpuCStatus libtpu_rs_multicore_vm_execute(
    const PJRT_LoadedExecutable *executable, const uint8_t *core0_in,
    size_t core0_len, const uint8_t *core1_in, size_t core1_len,
    uint8_t *out_core0, size_t max_out0, uint64_t *out_sparse_lookups);

/**
 * @brief Assembles a multi-line `DeepSea` LLO VLIW text listing into 64-byte
 * `IMEM` binary words (`libtpu_assemble_llo_vliw`).
 * @param listing Null-terminated UTF-8 `DeepSea` LLO VLIW assembly text.
 * @param out_bytes Optional destination byte buffer (`NULL` to query size).
 * @param max_len Capacity of `out_bytes` in bytes.
 * @param out_len Output pointer receiving the assembled `IMEM` byte length.
 * @return `LibTpuCStatus` indicating assembly success or failure.
 */
LibTpuCStatus libtpu_assemble_llo_vliw(const char *listing, uint8_t *out_bytes,
                                       size_t max_len, size_t *out_len);

/**
 * @brief Disassembles 64-byte `IMEM` binary words into a canonical `DeepSea`
 * LLO VLIW text listing (`libtpu_disassemble_llo_vliw`).
 * @param imem_bytes Pointer to 64-byte-aligned `IMEM` bundle words.
 * @param imem_len Byte length of `imem_bytes`.
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes.
 * @return Full UTF-8 byte length of the disassembled listing, or `0` if empty.
 */
size_t libtpu_disassemble_llo_vliw(const uint8_t *imem_bytes, size_t imem_len,
                                   char *out_buf, size_t buf_len);

/**
 * @brief Records a hardware execution step into a `TpuProfiler` handle
 * (`libtpu_rs_profiler_record_hardware_step`).
 * @param profiler Pointer to `TpuProfiler`.
 * @param bundles_retired Number of 64-byte VLIW bundles retired.
 * @param flops Floating-point operations executed.
 * @param bytes_accessed Total HBM/VMEM bytes accessed.
 * @param vmem_bytes Scoped VMEM bytes used by the step.
 * @param dma_transfers Number of async DMA descriptors completed.
 * @return `LibTpuCStatus` indicating recording success or failure.
 */
LibTpuCStatus libtpu_rs_profiler_record_hardware_step(
    TpuProfiler *profiler, uint64_t bundles_retired, uint64_t flops,
    uint64_t bytes_accessed, uint64_t vmem_bytes, uint64_t dma_transfers);

/**
 * @brief Dispatches a wire-encoded `HostCommandEnvelopeProto` on the TPU
 * continuation queue (`libtpu_rs_service_host_command`).
 * @param envelope_bytes Pointer to wire-encoded `HostCommandEnvelopeProto`
 * bytes.
 * @param envelope_len Byte length of `envelope_bytes`.
 * @param out_ack_sync Output pointer receiving the acknowledged BAR0 `SyncFlag`
 * value.
 * @return `LibTpuCStatus` indicating continuation servicing status.
 */
LibTpuCStatus libtpu_rs_service_host_command(const uint8_t *envelope_bytes,
                                             size_t envelope_len,
                                             uint64_t *out_ack_sync);

/**
 * @brief Runs HLO rematerialization and input-output buffer donation alias
 * analysis on `executable` (`libtpu_rs_query_rematerialization_report`).
 * @param executable Pointer to `const PJRT_LoadedExecutable`.
 * @param memory_limit_bytes Target peak memory budget in bytes (`>= 256`).
 * @param out_buf Optional destination character buffer.
 * @param buf_len Capacity of `out_buf` in bytes (including null terminator).
 * @return Full UTF-8 byte length of the summary string, or `0` if `executable`
 * is null.
 */
size_t libtpu_rs_query_rematerialization_report(
    const PJRT_LoadedExecutable *executable, uint64_t memory_limit_bytes,
    char *out_buf, size_t buf_len);

/**
 * @brief Executes the lowered `BarnacoreExecutableProto` `SparseCore` (`SCS` /
 * `TAC` / `TEC`) embedding program for `executable` across all subcores
 * (`libtpu_rs_execute_barnacore_program`).
 * @param executable Pointer to `const PJRT_LoadedExecutable`.
 * @param optimizer_algorithm `SparseCoreOptimizer` ordinal (`0..=17`).
 * @param out_sparse_ops Output pointer receiving the executed sparse operation
 * count.
 * @return `LibTpuCStatus` indicating execution status.
 */
LibTpuCStatus
libtpu_rs_execute_barnacore_program(const PJRT_LoadedExecutable *executable,
                                    int32_t optimizer_algorithm,
                                    uint64_t *out_sparse_ops);

/**
 * @brief Phase 5 hardware sequencer, optical ICI link-health, `SparseCore`
 * subcore utilization, and `Blake3` schedule autotuner telemetry snapshot (`88`
 * bytes).
 */
typedef struct LibTpuPhase5Telemetry {
  /** @brief 64-bit bitmask of logical TPU devices with HIB/PLL sequencer ready.
   */
  uint64_t sequencer_ready_mask;
  /** @brief Latest combined `IciLinkHealthFlags` bitmask across optical ports.
   */
  uint64_t ici_link_health_bits;
  /** @brief Cumulative optical ICI FEC corrected symbol error count. */
  uint64_t ici_fec_symbol_errors;
  /** @brief Cumulative optical ICI virtual-channel credit stall cycles. */
  uint64_t ici_credit_stall_cycles;
  /** @brief Cumulative live BFS fault-bypass optical ICI reroute count. */
  uint64_t ici_bypass_reroutes;
  /** @brief Active `SparseCore` subcore bitmask (`0x01..=0x0F` for `SC0..SC3`).
   */
  uint64_t sparsecore_subcore_active_mask;
  /** @brief Cumulative `SparseCore` V2/V3 hardware stream dispatch count. */
  uint64_t sparsecore_dispatches;
  /** @brief Cumulative retired `SparseCore` execution cycles. */
  uint64_t sparsecore_cycles;
  /** @brief Cumulative `Blake3` schedule autotuner cache hit count. */
  uint64_t autotuner_cache_hits;
  /** @brief Cumulative `Blake3` schedule autotuner cache miss count. */
  uint64_t autotuner_cache_misses;
  /** @brief Cumulative candidate tile/pipeline schedules evaluated. */
  uint64_t autotuner_candidates_evaluated;
} LibTpuPhase5Telemetry;

/**
 * @brief Queries an atomic `LibTpuPhase5Telemetry` (`88` bytes) snapshot from
 * `SharedTpuRuntimeState` (`libtpu_rs_query_phase5_telemetry`).
 * @param out_telemetry Output pointer receiving the `LibTpuPhase5Telemetry`
 * snapshot.
 * @return `LibTpuCStatus` (`code == 0` on success, non-zero if `out_telemetry`
 * is null).
 */
LibTpuCStatus
libtpu_rs_query_phase5_telemetry(LibTpuPhase5Telemetry *out_telemetry);

/**
 * @brief Sets the process-wide `--xla_tpu_autotune_level` (`0`, `1`, or `2`)
 * (`libtpu_rs_set_autotune_level`).
 * @param level Target autotune level (`0` = analytical, `1` = micro-sweep, `2`
 * = exhaustive hardware).
 * @return `LibTpuCStatus` (`code == 0` on success, non-zero if `level > 2`).
 */
LibTpuCStatus libtpu_rs_set_autotune_level(uint32_t level);

/**
 * @brief Queries the active process-wide `--xla_tpu_autotune_level` (`0`, `1`,
 * or `2`) (`libtpu_rs_get_autotune_level`).
 * @return Active autotune level (`0`, `1`, or `2`).
 */
uint32_t libtpu_rs_get_autotune_level(void);

/**
 * @brief Argument structure for `PJRT_Plugin_Initialize` (`16` bytes).
 */
typedef struct PJRT_Plugin_Initialize_Args {
  /** @brief Size of this struct (`16`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
} PJRT_Plugin_Initialize_Args;

/**
 * @brief Argument structure for `PJRT_Plugin_Attributes` (`32` bytes).
 */
typedef struct PJRT_Plugin_Attributes_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Output pointer to `PJRT_NamedValue` array. */
  const PJRT_NamedValue *attributes;
  /** @brief Output number of attributes. */
  size_t num_attributes;
} PJRT_Plugin_Attributes_Args;

/**
 * @brief Argument structure for `PJRT_ExecuteContext_Create` (`24` bytes).
 */
typedef struct PJRT_ExecuteContext_Create_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Output created `PJRT_ExecuteContext*`. */
  PJRT_ExecuteContext *context;
} PJRT_ExecuteContext_Create_Args;

/**
 * @brief Argument structure for `PJRT_ExecuteContext_Destroy` (`24` bytes).
 */
typedef struct PJRT_ExecuteContext_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Execution context handle to destroy. */
  PJRT_ExecuteContext *context;
} PJRT_ExecuteContext_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_DeviceDescription_Id` (`32` bytes).
 */
typedef struct PJRT_DeviceDescription_Id_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Device description handle. */
  const PJRT_DeviceDescription *device_description;
  /** @brief Output device ID. */
  int32_t id;
  /** @brief Explicit alignment padding. */
  int32_t pad;
} PJRT_DeviceDescription_Id_Args;

/**
 * @brief Argument structure for `PJRT_DeviceDescription_ProcessIndex` (`32`
 * bytes).
 */
typedef struct PJRT_DeviceDescription_ProcessIndex_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Device description handle. */
  const PJRT_DeviceDescription *device_description;
  /** @brief Output host process index. */
  int32_t process_index;
  /** @brief Explicit alignment padding. */
  int32_t pad;
} PJRT_DeviceDescription_ProcessIndex_Args;

/**
 * @brief Argument structure for `PJRT_DeviceDescription_Kind` (`40` bytes).
 */
typedef struct PJRT_DeviceDescription_Kind_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Device description handle. */
  const PJRT_DeviceDescription *device_description;
  /** @brief Output kind string pointer. */
  const char *device_kind;
  /** @brief Output kind string byte length. */
  size_t device_kind_size;
} PJRT_DeviceDescription_Kind_Args;

/**
 * @brief Argument structure for `PJRT_DeviceDescription_ToString` (`40` bytes).
 */
typedef struct PJRT_DeviceDescription_ToString_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Device description handle. */
  const PJRT_DeviceDescription *device_description;
  /** @brief Output string pointer. */
  const char *to_string;
  /** @brief Output string byte length. */
  size_t to_string_size;
} PJRT_DeviceDescription_ToString_Args;

/**
 * @brief Host data chunk descriptor for `PJRT_CopyToDeviceStream_AddChunk`
 * (`32` bytes).
 */
typedef struct PJRT_Chunk {
  /** @brief Pointer to host chunk data bytes. */
  void *data;
  /** @brief Byte size of `data`. */
  size_t size;
  /** @brief Optional chunk deleter callback (`void (*)(void*, void*)`). */
  void (*deleter)(void *data, void *deleter_arg);
  /** @brief Opaque argument forwarded to `deleter`. */
  void *deleter_arg;
} PJRT_Chunk;

/**
 * @brief Argument structure for `PJRT_CopyToDeviceStream_Destroy` (`24` bytes).
 */
typedef struct PJRT_CopyToDeviceStream_Destroy_Args {
  /** @brief Size of this struct (`24`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Stream handle to destroy. */
  PJRT_CopyToDeviceStream *stream;
} PJRT_CopyToDeviceStream_Destroy_Args;

/**
 * @brief Argument structure for `PJRT_CopyToDeviceStream_AddChunk` (`40`
 * bytes).
 */
typedef struct PJRT_CopyToDeviceStream_AddChunk_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Stream handle. */
  PJRT_CopyToDeviceStream *stream;
  /** @brief Input `const PJRT_Chunk*` descriptor. */
  const PJRT_Chunk *chunk;
  /** @brief Output completion `PJRT_Event*`. */
  PJRT_Event *transfer_complete;
} PJRT_CopyToDeviceStream_AddChunk_Args;

/**
 * @brief Argument structure for `PJRT_CopyToDeviceStream_TotalBytes` (`32`
 * bytes).
 */
typedef struct PJRT_CopyToDeviceStream_TotalBytes_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Stream handle. */
  const PJRT_CopyToDeviceStream *stream;
  /** @brief Output total expected bytes. */
  int64_t total_bytes;
} PJRT_CopyToDeviceStream_TotalBytes_Args;

/**
 * @brief Argument structure for `PJRT_CopyToDeviceStream_GranuleSize` (`32`
 * bytes).
 */
typedef struct PJRT_CopyToDeviceStream_GranuleSize_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Stream handle. */
  const PJRT_CopyToDeviceStream *stream;
  /** @brief Output granule size in bytes. */
  int64_t granule_size_in_bytes;
} PJRT_CopyToDeviceStream_GranuleSize_Args;

/**
 * @brief Argument structure for `PJRT_CopyToDeviceStream_CurrentBytes` (`32`
 * bytes).
 */
typedef struct PJRT_CopyToDeviceStream_CurrentBytes_Args {
  /** @brief Size of this struct (`32`). */
  size_t struct_size;
  /** @brief Extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Stream handle. */
  const PJRT_CopyToDeviceStream *stream;
  /** @brief Output currently transferred bytes. */
  int64_t current_bytes;
} PJRT_CopyToDeviceStream_CurrentBytes_Args;

/**
 * @brief Argument structure for `PJRT_FFI_TypeID_Register` (`40` bytes).
 */
typedef struct PJRT_FFI_TypeID_Register_Args {
  /** @brief Size of this struct (`40`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Custom type name UTF-8 pointer. */
  const char *type_name;
  /** @brief Byte length of `type_name`. */
  size_t type_name_size;
  /** @brief Registered custom type ID (`>= 1`). */
  int64_t type_id;
} PJRT_FFI_TypeID_Register_Args;

/**
 * @brief Argument structure for `PJRT_FFI_UserData_Add` (`48` bytes).
 */
typedef struct PJRT_FFI_UserData_Add_Args {
  /** @brief Size of this struct (`48`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Target `PJRT_ExecuteContext*` handle. */
  void *context;
  /** @brief Registered custom type ID. */
  int64_t type_id;
  /** @brief Opaque user data pointer. */
  void *data;
  /** @brief Optional C deleter callback (`void (*)(void*)`). */
  void (*deleter)(void *);
} PJRT_FFI_UserData_Add_Args;

/**
 * @brief Argument structure for `PJRT_FFI_Register_Handler` (`64` bytes).
 */
typedef struct PJRT_FFI_Register_Handler_Args {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Optional chained `PJRT_Extension_Base*`. */
  PJRT_Extension_Base *extension_start;
  /** @brief Custom-call target name UTF-8 pointer. */
  const char *target_name;
  /** @brief Byte length of `target_name`. */
  size_t target_name_size;
  /** @brief Typed `XLA_FFI_Handler` function pointer (`const void*`). */
  const void *handler;
  /** @brief Platform name UTF-8 pointer (`"TPU"`). */
  const char *platform_name;
  /** @brief Byte length of `platform_name`. */
  size_t platform_name_size;
  /** @brief Handler traits bitmask (`0` = default). */
  uint32_t traits;
  /** @brief Alignment padding (`0`). */
  uint32_t pad;
} PJRT_FFI_Register_Handler_Args;

/**
 * @brief `OpenXLA` Typed FFI extension descriptor (`PJRT_FFI_Extension`,
 * `ext_type = 3`, `48` bytes).
 */
typedef struct PJRT_FFI_Extension {
  /** @brief 24-byte `PJRT_Extension_Base` header (`ext_type = 3`). */
  PJRT_Extension_Base base;
  /** @brief Slot 1 (`0x18`): `PJRT_FFI_TypeID_Register`. */
  PjrtApiFn type_id_register;
  /** @brief Slot 2 (`0x20`): `PJRT_FFI_UserData_Add`. */
  PjrtApiFn user_data_add;
  /** @brief Slot 3 (`0x28`): `PJRT_FFI_Register_Handler`. */
  PjrtApiFn register_handler;
} PJRT_FFI_Extension;

/**
 * @brief Returns the static `PJRT_FFI_Extension` descriptor (`ext_type = 3`,
 * `48` bytes).
 * @return Non-null pointer to static `const PJRT_FFI_Extension`.
 */
const PJRT_FFI_Extension *PJRT_FFI_GetExtension(void);

/**
 * @brief Registers an `OpenXLA` Typed FFI (`xla::ffi`) user-data type ID
 * (`PJRT_FFI_TypeID_Register`).
 * @param raw_args Pointer to `PJRT_FFI_TypeID_Register_Args`.
 * @return `NULL` on success or `PJRT_Error*` on invalid struct size.
 */
PJRT_Error *PJRT_FFI_TypeID_Register(void *raw_args);

/**
 * @brief Attaches typed user data to a `PJRT_ExecuteContext`
 * (`PJRT_FFI_UserData_Add`).
 * @param raw_args Pointer to `PJRT_FFI_UserData_Add_Args`.
 * @return `NULL` on success or `PJRT_Error*` on invalid struct size.
 */
PJRT_Error *PJRT_FFI_UserData_Add(void *raw_args);

/**
 * @brief Registers an `OpenXLA` Typed FFI (`xla::ffi`) custom-call handler
 * (`PJRT_FFI_Register_Handler`).
 * @param raw_args Pointer to `PJRT_FFI_Register_Handler_Args`.
 * @return `NULL` on success or `PJRT_Error*` on invalid struct size.
 */
PJRT_Error *PJRT_FFI_Register_Handler(void *raw_args);

/**
 * @brief Frees a compiled Triton kernel buffer allocated by
 * `PJRT_Triton_FreeAsm` (`PJRT_Triton_FreeAsm`).
 * @param asm_ptr `out_asm` pointer returned by `PJRT_Triton_Compile`.
 * @param asm_size `out_asm_size` byte length returned by `PJRT_Triton_Compile`.
 */
void PJRT_Triton_FreeAsm(const char *asm_ptr, size_t asm_size);

/** @brief Opaque `PJRT_Buffer_MemoryLayout` forward handle for view creation.
 */
typedef struct PJRT_Buffer_MemoryLayout PJRT_Buffer_MemoryLayout;

/**
 * @brief Argument structure for `PJRT_Client_Load` (`56` bytes in `0.0.54`).
 */
typedef struct PJRT_Client_Load_Args {
  /** @brief Size of this structure (`56`). */
  size_t struct_size;
  /** @brief Optional extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Target `PJRT_Client*`. */
  PJRT_Client *client;
  /** @brief Input `PJRT_Executable*` to load. */
  PJRT_Executable *executable;
  /** @brief Optional serialized `CompileOptionsProto` bytes. */
  const char *compile_options;
  /** @brief Byte length of `compile_options`. */
  size_t compile_options_size;
  /** @brief Output `PJRT_LoadedExecutable*`. */
  PJRT_LoadedExecutable *loaded_executable;
} PJRT_Client_Load_Args;

/**
 * @brief Callback invoked when a `PJRT_Client_CreateViewOfDeviceBuffer` view is
 * released (`PJRT_CreateViewOfDeviceBuffer_DeleteCallback`).
 * @param device_buffer_ptr External device buffer pointer being released.
 * @param user_arg Opaque caller-supplied callback context pointer.
 */
typedef void (*PJRT_CreateViewOfDeviceBuffer_DeleteCallback)(
    void *device_buffer_ptr, void *user_arg);

/**
 * @brief Argument structure for `PJRT_Client_CreateViewOfDeviceBuffer` (`120`
 * bytes in `PJRT_Api` `v0.119`).
 */
typedef struct PJRT_Client_CreateViewOfDeviceBuffer_Args {
  /** @brief Size of this structure (`120` in `v0.119`). */
  size_t struct_size;
  /** @brief Optional extension pointer (`NULL`). */
  PJRT_Extension_Base *extension_start;
  /** @brief Owning `PJRT_Client*`. */
  PJRT_Client *client;
  /** @brief External device buffer address. */
  const void *device_buffer_ptr;
  /** @brief Dimension extents array. */
  const int64_t *dims;
  /** @brief Rank (`num_dims`). */
  size_t num_dims;
  /** @brief `PJRT_Buffer_Type` discriminant. */
  int32_t element_type;
  /** @brief Explicit 4-byte alignment padding. */
  int32_t pad;
  /** @brief Optional `PJRT_Buffer_MemoryLayout*`. */
  const PJRT_Buffer_MemoryLayout *layout;
  /** @brief Target `PJRT_Device*` (deprecated when `memory` is provided). */
  PJRT_Device *device;
  /** @brief Optional deletion callback (`0x48`). */
  PJRT_CreateViewOfDeviceBuffer_DeleteCallback on_delete_callback;
  /** @brief Optional user argument forwarded to `on_delete_callback` (`0x50`).
   */
  void *on_delete_callback_arg;
  /** @brief Optional platform stream handle (`0x58`). */
  intptr_t stream;
  /** @brief Output `PJRT_Buffer*` (`0x60`). */
  PJRT_Buffer *buffer;
  /** @brief Optional target `PJRT_Memory*` (`0x68`). */
  PJRT_Memory *memory;
  /** @brief Whether the buffer view may be mutated (`0x70`, added in `v0.119`).
   */
  bool is_mutable;
} PJRT_Client_CreateViewOfDeviceBuffer_Args;

/**
 * @brief Returns the null-terminated semantic version string (`"0.0.55"`) of
 * the linked `libtpu-rs` runtime (`libtpu_rs_version`).
 * @return Non-null static C string `"0.0.55"`.
 */
const char *libtpu_rs_version(void);

/**
 * @brief Fixed-size `256`-byte summary of a `libtpu==0.0.54`
 * `MegascaleErrorDigestEvent` (`LibTpuMegascaleErrorDigestSummary`).
 */
typedef struct LibTpuMegascaleErrorDigestSummary {
  /** @brief Null-terminated `first_error_type` (e.g., `"HANG_DETECTED"`). */
  char first_error_type[32];
  /** @brief Null-terminated `potential_cause` (e.g., `"BAD_TPU_CHIP"`). */
  char potential_cause[32];
  /** @brief Null-terminated primary culprit `worker_id`. */
  char primary_culprit_worker_id[32];
  /** @brief Null-terminated primary culprit `hostname`. */
  char primary_culprit_hostname[32];
  /** @brief Null-terminated primary culprit `physical_location`. */
  char primary_culprit_location[16];
  /** @brief Primary culprit `chip_id` (`-1` when absent). */
  int32_t primary_culprit_chip_id;
  /** @brief Primary culprit `core_idx` (`-1` when absent). */
  int32_t primary_culprit_core_idx;
  /** @brief Null-terminated first faulty network link source `worker_id`. */
  char faulty_src_worker_id[24];
  /** @brief Null-terminated first faulty network link destination `worker_id`.
   */
  char faulty_dst_worker_id[24];
  /** @brief Null-terminated first worker `error_message`. */
  char first_error_message[32];
  /** @brief Number of culprit workers reported in the digest. */
  uint32_t culprit_worker_count;
  /** @brief Number of faulty network links reported in the digest. */
  uint32_t faulty_link_count;
  /** @brief Number of worker error messages reported in the digest. */
  uint32_t worker_error_count;
  /** @brief Explicit 4-byte alignment padding. */
  uint32_t reserved_pad;
  /** @brief Earliest observed error timestamp in Unix epoch milliseconds. */
  int64_t first_error_timestamp_ms;
} LibTpuMegascaleErrorDigestSummary;

/**
 * @brief Serializes a synthetic `0.0.54` `DeviceDebugEvent` carrying a
 * `MegascaleErrorDigestEvent` into `out_bytes`
 * (`libtpu_rs_build_megascale_error_digest_test_event`).
 * @param is_sparse When `true`, emits the sparse digest fixture.
 * @param out_bytes Caller byte buffer receiving serialized protobuf wire bytes.
 * @param capacity Byte capacity of `out_bytes`.
 * @param out_written Non-null output pointer receiving the encoded byte length.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus libtpu_rs_build_megascale_error_digest_test_event(
    bool is_sparse, uint8_t *out_bytes, size_t capacity, size_t *out_written);

/**
 * @brief Decodes a serialized `0.0.54` `DeviceDebugEvent` or
 * `MegascaleErrorDigestEvent` into `out_summary`
 * (`libtpu_rs_inspect_megascale_error_digest`).
 * @param callback_id Registered SDK debug callback handle receiving the event.
 * @param wire_bytes Pointer to `wire_len` protobuf wire bytes.
 * @param wire_len Byte length of `wire_bytes`.
 * @param out_summary Writable pointer to `LibTpuMegascaleErrorDigestSummary`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus libtpu_rs_inspect_megascale_error_digest(
    int64_t callback_id, const uint8_t *wire_bytes, size_t wire_len,
    LibTpuMegascaleErrorDigestSummary *out_summary);

/**
 * @brief Fixed-layout 64-byte silicon graduation, NUMA SIMD worker pool, fusion
 * pass, compilation cache, and buffer-donation telemetry snapshot
 * (`LibTpuGraduationTelemetry`).
 */
typedef struct LibTpuGraduationTelemetry {
  /** @brief Active `SequencerGraduationPolicy` discriminant (`0..=2`). */
  uint8_t graduation_policy;
  /** @brief Observed `VfioFlrResetState` discriminant (`0..=2`). */
  uint8_t vfio_flr_reset_state;
  /** @brief Active `HardwareDispatchMode` discriminant (`0..=2`). */
  uint8_t hw_dispatch_mode;
  /** @brief Detected host `SimdIsaLevel` discriminant (`0..=5`). */
  uint8_t host_simd_isa_level;
  /** @brief NUMA-capped host `GemmWorkerPool` thread count (`>= 1`). */
  uint16_t numa_gemm_workers;
  /** @brief Currently resident entries in `TfnpdExecutableCache` (`0..=256`).
   */
  uint16_t executable_cache_entries;
  /** @brief Cumulative `TfnpdExecutableCache` hits. */
  uint64_t executable_cache_hits;
  /** @brief Cumulative `TfnpdExecutableCache` misses. */
  uint64_t executable_cache_misses;
  /** @brief Cumulative `FlashAttentionPatternFusionPass` fused subgraphs. */
  uint64_t flash_attention_fusions;
  /** @brief Cumulative `SparseCoreEmbeddingUpdateFusionPass` fused subgraphs.
   */
  uint64_t sparsecore_embedding_fusions;
  /** @brief Cumulative zero-copy in-place `PJRT_Buffer` donation hits. */
  uint64_t buffer_donation_hits;
  /** @brief Cumulative rejected or conflicting `PJRT_Buffer` donation attempts.
   */
  uint64_t buffer_donation_conflicts;
  /** @brief Monotonic process-wide HAL HBM write epoch. */
  uint64_t hbm_write_epoch;
} LibTpuGraduationTelemetry;

/**
 * @brief Queries whether `buffer` is null or has been logically deleted
 * (`libtpu_rs_buffer_is_deleted`).
 * @param buffer Pointer to `PJRT_Buffer` (or `NULL`).
 * @return `true` if `buffer` is `NULL` or logically deleted (e.g., donated).
 */
bool libtpu_rs_buffer_is_deleted(const PJRT_Buffer *buffer);

/**
 * @brief Executes `executable` on `device_id` honoring zero-copy buffer
 * donation and `non_donatable_indices` overrides
 * (`libtpu_rs_execute_with_options`).
 * @param executable Pointer to `PJRT_LoadedExecutable`.
 * @param device_id Target logical TPU device ID.
 * @param inputs Array of `num_inputs` `const PJRT_Buffer*` handles.
 * @param num_inputs Number of input buffers.
 * @param non_donatable_indices Optional array of 0-based input indices excluded
 * from donation.
 * @param num_non_donatable_indices Number of elements in
 * `non_donatable_indices`.
 * @param outputs_out Caller-allocated array of `num_outputs` `PJRT_Buffer*`
 * slots.
 * @param num_outputs Number of output buffer slots in `outputs_out`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus libtpu_rs_execute_with_options(
    const PJRT_LoadedExecutable *executable, uint32_t device_id,
    const PJRT_Buffer *const *inputs, size_t num_inputs,
    const int64_t *non_donatable_indices, size_t num_non_donatable_indices,
    PJRT_Buffer **outputs_out, size_t num_outputs);

/**
 * @brief Streams a Safetensors / Orbax checkpoint slice directly into a
 * `PJRT_Buffer` on `device_id` via zero-CPU-copy `dma-buf` + `io_uring`
 * `O_DIRECT` BAR2 P2P (or transparent NUMA hugepage fallback when
 * `strict_p2p == false`) (`libtpu_rs_load_tensor_from_file_p2p`).
 * @param client Pointer to `PJRT_Client`.
 * @param device_id Target logical TPU device ID.
 * @param element_type Raw `PJRT_Buffer_Type` integer (`11` = `F32`, `13` =
 * `BF16`).
 * @param dims Pointer to `num_dims` 64-bit dimension extents (`NULL` for
 * scalars).
 * @param num_dims Number of dimensions.
 * @param file_path Null-terminated UTF-8 filesystem path to checkpoint file.
 * @param file_offset_bytes Byte offset inside `file_path`.
 * @param strict_p2p When `true`, rejects non-P2P topologies instead of NUMA
 * staging fallback.
 * @param buffer_out Output pointer receiving the allocated `PJRT_Buffer*`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus libtpu_rs_load_tensor_from_file_p2p(
    PJRT_Client *client, uint32_t device_id, int32_t element_type,
    const int64_t *dims, size_t num_dims, const char *file_path,
    uint64_t file_offset_bytes, bool strict_p2p, PJRT_Buffer **buffer_out);

/**
 * @brief Copies a 64-byte `LibTpuGraduationTelemetry` snapshot into
 * `out_telemetry` (`libtpu_rs_query_graduation_telemetry`).
 * @param out_telemetry Writable pointer to `LibTpuGraduationTelemetry`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_query_graduation_telemetry(LibTpuGraduationTelemetry *out_telemetry);

/**
 * @brief Fixed-layout 64-byte post-FLR microcode handshake, hugepage H2D
 * staging, hardware ICI ring, `SC0..SC3` COO DMA, Megatron-TP fusion, and
 * un-elided vs. algebraically-elided FLOPs provenance snapshot
 * (`LibTpuSiliconFrontierTelemetry`).
 */
typedef struct LibTpuSiliconFrontierTelemetry {
  /** @brief Post-FLR microcode handshake state (`0` = Cold, `1` = Skip, `2` =
   * Uploaded). */
  uint8_t microcode_handshake_state;
  /** @brief Active HIB firmware slot ordinal (`0` or `1`). */
  uint8_t active_hib_firmware_slot;
  /** @brief Dead-output elision mode (`0` = AlgebraicallyOptimized, `1` =
   * UnelidedFullSilicon). */
  uint8_t unelided_execution_mode;
  /** @brief Active `SparseCore` subcore bitmask (`0x0F` = `SC0..SC3`). */
  uint8_t active_sparsecore_subcore_mask;
  /** @brief Currently resident hugepage H2D staging slabs (`0..=64`). */
  uint16_t hugepage_active_slabs;
  /** @brief Active bidirectional hardware ICI ring channels (`0..=16`). */
  uint16_t ici_active_ring_channels;
  /** @brief Cumulative hugepage H2D staging slab hits. */
  uint64_t hugepage_h2d_staging_hits;
  /** @brief Cumulative hugepage H2D staged byte volume. */
  uint64_t hugepage_h2d_staged_bytes;
  /** @brief Cumulative hardware HBM-to-HBM ICI ring collective dispatches. */
  uint64_t hardware_ici_ring_collectives;
  /** @brief Cumulative `SC0..SC3` un-elided COO/CSR DMA batches executed. */
  uint64_t sparsecore_coo_dma_batches;
  /** @brief Cumulative `MegatronTpBlockFusionPass` fused subgraphs. */
  uint64_t megatron_tp_fusions;
  /** @brief Cumulative un-elided physical/emulated silicon FLOPs retired. */
  uint64_t unelided_silicon_flops_retired;
  /** @brief Cumulative algebraically-elided FLOPs retired. */
  uint64_t elided_algebraic_flops_retired;
} LibTpuSiliconFrontierTelemetry;

/**
 * @brief Copies a 64-byte `LibTpuSiliconFrontierTelemetry` snapshot into
 * `out_telemetry` (`libtpu_rs_query_silicon_frontier_telemetry`).
 * @param out_telemetry Writable pointer to `LibTpuSiliconFrontierTelemetry`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus libtpu_rs_query_silicon_frontier_telemetry(
    LibTpuSiliconFrontierTelemetry *out_telemetry);

/**
 * @brief Fixed-layout 152-byte per-chip hardware `PMU` and systolic `XSpace`
 * counter snapshot (`LibTpuPmuTelemetrySnapshot`).
 */
typedef struct LibTpuPmuTelemetrySnapshot {
  /** @brief Logical TPU device ordinal (`0..64`). */
  uint32_t device_id;
  /** @brief `MXU` systolic utilization in basis points (`0..=10000`). */
  uint16_t mxu_utilization_bps;
  /** @brief `HBM` bandwidth occupancy vs. SKU peak in basis points
   * (`0..=10000`). */
  uint16_t hbm_occupancy_bps;
  /** @brief Active systolic `MXU` multiply-accumulate cycles. */
  uint64_t mxu_busy_cycles;
  /** @brief Active `VPU` vector / `EUP` pipeline cycles. */
  uint64_t vpu_busy_cycles;
  /** @brief Total elapsed device step clock cycles. */
  uint64_t total_step_cycles;
  /** @brief Cumulative `HBM` read byte volume. */
  uint64_t hbm_read_bytes;
  /** @brief Cumulative `HBM` write byte volume. */
  uint64_t hbm_write_bytes;
  /** @brief Effective `HBM` bandwidth in hundredths of `GB/s` (`GB/s * 100`).
   */
  uint64_t hbm_bw_gbps_x100;
  /** @brief Cumulative `VMEM` scratchpad SRAM bank-conflict stall cycles. */
  uint64_t vmem_bank_conflict_stalls;
  /** @brief High-water mark of scoped `VMEM` scratchpad bytes used. */
  uint64_t vmem_peak_bytes;
  /** @brief Deduplicated unique embedding row IDs processed by `SC0..SC3`. */
  uint64_t sc_unique_ids;
  /** @brief Raw COO scatter updates coalesced by `SC0..SC3`. */
  uint64_t sc_coalesced_updates;
  /** @brief Active `SC0..SC3` `SPMEM` DMA clock cycles. */
  uint64_t sc_spmem_dma_cycles;
  /** @brief Cumulative outbound `ICI` router payload bytes across ports `0..6`.
   */
  uint64_t ici_tx_bytes;
  /** @brief Cumulative inbound `ICI` router payload bytes across ports `0..6`.
   */
  uint64_t ici_rx_bytes;
  /** @brief Cumulative `ICI` virtual-channel credit backpressure stall cycles.
   */
  uint64_t ici_credit_stall_cycles;
  /** @brief Cumulative corrected optical `ICI` FEC symbol errors. */
  uint64_t ici_fec_corrected;
  /** @brief Cumulative host-to-device bytes transferred via pinned `VFIO` BAR2
   * / hugepage windows. */
  uint64_t h2d_pinned_bytes;
  /** @brief Cumulative zero-copy direct BAR2 P2P and buffer-donation hits. */
  uint64_t h2d_zero_copy_hits;
  /** @brief Cumulative `HugepageStagingPool` arena hits. */
  uint64_t h2d_hugepage_arena_hits;
  /** @brief Calibrated BAR0 `PMU` reference PLL clock frequency in kilohertz.
   */
  uint32_t pll_frequency_khz;
  /** @brief Cumulative BAR0 `PMU` hardware trace ring overflow count. */
  uint32_t ring_overflow_count;
  /** @brief Exact rational `u128`-calibrated step wall-clock duration in
   * nanoseconds. */
  uint64_t calibrated_wall_duration_ns;
  /** @brief Signed IEEE-1588 PTP host-to-OCS clock offset in nanoseconds. */
  int64_t ptp_clock_offset_ns;
  /** @brief Optical Circuit Switch (`OCS`) global sync beacon epoch. */
  uint64_t ocs_sync_epoch;
} LibTpuPmuTelemetrySnapshot;

/**
 * @brief Copies a 184-byte `LibTpuPmuTelemetrySnapshot` for `device_id`
 * (`0..64`) into `out_snapshot` (`libtpu_rs_get_pmu_telemetry_snapshot`).
 * @param device_id Target logical TPU device ordinal (`0..64`).
 * @param out_snapshot Writable pointer to `LibTpuPmuTelemetrySnapshot`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_get_pmu_telemetry_snapshot(uint32_t device_id,
                                     LibTpuPmuTelemetrySnapshot *out_snapshot);

/**
 * @brief Fixed-layout 48-byte `VFIO_IOMMU_MAP_DMA` / `GASKET` BAR2 hugepage
 * pinning statistics (`LibTpuVfioBar2PinningStats`).
 */
typedef struct LibTpuVfioBar2PinningStats {
  /** @brief Number of active pinned BAR2 hugepage windows across all chips. */
  uint32_t pinned_windows_active;
  /** @brief Number of per-chip arenas bound strictly to chip-local NUMA sockets
   * via `MPOL_BIND`. */
  uint32_t numa_bound_arenas;
  /** @brief Peak BAR VMA count observed on any single chip (`<= 2`). */
  uint32_t max_bar_vmas_per_chip;
  /** @brief Explicit 4-byte alignment padding (`0`). */
  uint32_t reserved_pad;
  /** @brief Total bytes currently pinned across active BAR2 windows. */
  uint64_t pinned_bytes_total;
  /** @brief Count of `>= 16 MiB` H2D transfers routed through direct BAR2 P2P
   * windows. */
  uint64_t direct_p2p_transfers;
  /** @brief Cumulative payload bytes transferred via direct BAR2 P2P windows.
   */
  uint64_t direct_p2p_bytes;
  /** @brief Count of H2D transfers that fell back cleanly to
   * `HugepageStagingPool`. */
  uint64_t hugepage_fallback_transfers;
} LibTpuVfioBar2PinningStats;

/**
 * @brief Copies a 48-byte `LibTpuVfioBar2PinningStats` snapshot into
 * `out_stats` (`libtpu_rs_get_vfio_bar2_stats`).
 * @param out_stats Writable pointer to `LibTpuVfioBar2PinningStats`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_get_vfio_bar2_stats(LibTpuVfioBar2PinningStats *out_stats);

/**
 * @brief Fixed-layout 64-byte C11/C++20 argument structure for
 * `libtpu_rs_load_safetensors_sharded_p2p` (`LibTpuSafetensorsP2pLoadArgs`).
 */
typedef struct LibTpuSafetensorsP2pLoadArgs {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Target `PJRT_Client*` handle. */
  PJRT_Client *client;
  /** @brief Null-terminated UTF-8 filesystem path to the `.safetensors` shard.
   */
  const char *file_path;
  /** @brief Null-terminated UTF-8 tensor identifier inside the JSON header. */
  const char *tensor_name;
  /** @brief Pointer to `num_devices` logical TPU device ordinals (`uint32_t`).
   */
  const uint32_t *device_ids;
  /** @brief Number of target TPU devices (`>= 1`). */
  size_t num_devices;
  /** @brief Placement policy (`0` = Replicated, `1` = RowAxis0, `2` =
   * ColAxis1). */
  uint8_t placement;
  /** @brief Reject non-P2P topologies when `true`. */
  bool strict_p2p;
  /** @brief Explicit 6-byte alignment padding (`0`). */
  uint8_t reserved_pad[6];
  /** @brief Caller-allocated output array of `num_devices` `PJRT_Buffer*`
   * handles. */
  PJRT_Buffer **buffers_out;
} LibTpuSafetensorsP2pLoadArgs;

/**
 * @brief Streams a named tensor from a `.safetensors` checkpoint shard directly
 * into single-device or sharded multi-chip `PJRT_Buffer*` handles via BAR2 P2P
 * (`libtpu_rs_load_safetensors_sharded_p2p`).
 * @param args Mutable pointer to a 64-byte `LibTpuSafetensorsP2pLoadArgs`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_load_safetensors_sharded_p2p(LibTpuSafetensorsP2pLoadArgs *args);

/**
 * @brief Fixed-layout 64-byte C11/C++20 argument structure for
 * `libtpu_rs_load_orbax_ocdbt_sharded_p2p` (`LibTpuOrbaxP2pLoadArgs`).
 */
typedef struct LibTpuOrbaxP2pLoadArgs {
  /** @brief Size of this struct (`64`). */
  size_t struct_size;
  /** @brief Target `PJRT_Client*` handle. */
  PJRT_Client *client;
  /** @brief Null-terminated UTF-8 filesystem path to the `Orbax` OCDBT file. */
  const char *manifest_path;
  /** @brief Null-terminated UTF-8 Zarr v3 array key inside the OCDBT manifest.
   */
  const char *array_key;
  /** @brief Pointer to `num_devices` logical TPU device ordinals (`uint32_t`).
   */
  const uint32_t *device_ids;
  /** @brief Number of target TPU devices (`>= 1`). */
  size_t num_devices;
  /** @brief Placement policy (`0` = Replicated, `1` = RowAxis0, `2` =
   * ColAxis1). */
  uint8_t placement;
  /** @brief Reject non-P2P topologies when `true`. */
  bool strict_p2p;
  /** @brief Explicit 6-byte alignment padding (`0`). */
  uint8_t reserved_pad[6];
  /** @brief Caller-allocated output array of `num_devices` `PJRT_Buffer*`
   * handles. */
  PJRT_Buffer **buffers_out;
} LibTpuOrbaxP2pLoadArgs;

/**
 * @brief Streams an `Orbax` (`OCDBT` B-tree + Zarr v3) tensor directly into
 * single-device or sharded multi-chip `PJRT_Buffer*` handles via BAR2 P2P
 * (`libtpu_rs_load_orbax_ocdbt_sharded_p2p`).
 * @param args Mutable pointer to a 64-byte `LibTpuOrbaxP2pLoadArgs`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_load_orbax_ocdbt_sharded_p2p(LibTpuOrbaxP2pLoadArgs *args);

/**
 * @brief Fixed-layout 80-byte C11/C++20 argument structure for
 * `libtpu_rs_merge_multihost_xspace_pb` (`LibTpuMultiHostXSpaceMergeArgs`).
 */
typedef struct LibTpuMultiHostXSpaceMergeArgs {
  /** @brief Size of this struct (`80`). */
  size_t struct_size;
  /** @brief Multi-host pod slice identifier. */
  uint32_t pod_slice_id;
  /** @brief Number of participating pod hosts (`>= 1`). */
  uint32_t num_hosts;
  /** @brief Maximum tolerated inter-host PTP/OCS clock skew in nanoseconds. */
  uint64_t skew_budget_ns;
  /** @brief Array of `num_hosts` host ordinals (`uint32_t`). */
  const uint32_t *host_ids;
  /** @brief Array of `num_hosts` signed IEEE-1588 PTP host offsets (`int64_t`
   * ns). */
  const int64_t *ptp_offsets_ns;
  /** @brief Array of `num_hosts` pointers to serialized `XSpace` protobuf
   * blobs. */
  const uint8_t *const *xspace_ptrs;
  /** @brief Array of `num_hosts` byte lengths for each `xspace_ptrs[i]` blob.
   */
  const size_t *xspace_lens;
  /** @brief Optional caller output buffer (`NULL` queries required `*out_len`).
   */
  uint8_t *out_bytes;
  /** @brief Byte capacity of `out_bytes`. */
  size_t max_out_len;
  /** @brief Output pointer receiving the merged `XSpace` byte length. */
  size_t *out_len;
} LibTpuMultiHostXSpaceMergeArgs;

/**
 * @brief Merges `num_hosts` per-host `tensorflow.profiler.XSpace` protobufs
 * onto a unified PTP/OCS-aligned pod timeline with cross-host optical ICI flow
 * events (`libtpu_rs_merge_multihost_xspace_pb`).
 * @param args Mutable pointer to an 80-byte `LibTpuMultiHostXSpaceMergeArgs`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_merge_multihost_xspace_pb(LibTpuMultiHostXSpaceMergeArgs *args);

/**
 * @brief Merges `num_hosts` (`2`-`64+` multi-rack pod hosts) per-host
 * `tensorflow.profiler.XSpace` protobufs onto a `/dev/ptp*` PHC (`CLOCK_TAI`) +
 * Optical OCS-correlated pod timeline (`<= 50 ns` skew) including
 * `/ocs:CircuitSwitch` planes (`libtpu_rs_merge_multihost_xspace`).
 * @param args Mutable pointer to an 80-byte `LibTpuMultiHostXSpaceMergeArgs`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_merge_multihost_xspace(LibTpuMultiHostXSpaceMergeArgs *args);

/** @brief Unknown / uninitialized execution backend provenance (`0`). */
#define LIBTPU_EXECUTION_BACKEND_UNKNOWN ((uint8_t)0U)
/** @brief Direct physical Google Cloud TPU silicon execution backend (`1`). */
#define LIBTPU_EXECUTION_BACKEND_PHYSICAL_TPU_SILICON ((uint8_t)1U)
/** @brief Offline virtual emulator execution backend (`2`). */
#define LIBTPU_EXECUTION_BACKEND_VIRTUAL_EMULATOR ((uint8_t)2U)

/**
 * @brief Queries whether `client` (or the active global runtime configuration
 * when `client == NULL`) is bound directly to physical Cloud TPU silicon (`1`)
 * or to the offline virtual emulator (`2`)
 * (`libtpu_rs_query_execution_backend`).
 * @param client Optional initialized `const PJRT_Client*` (`NULL` probes global
 * config).
 * @param provenance_out Non-null output pointer receiving
 * `LIBTPU_EXECUTION_BACKEND_*`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus libtpu_rs_query_execution_backend(const PJRT_Client *client,
                                                uint8_t *provenance_out);

/** @brief No physical Cloud TPU `PCIe` (`0x1ae0`) device attached (`0`). */
#define LIBTPU_PCI_ATTACHMENT_OFFLINE_UNATTACHED ((uint8_t)0U)
/** @brief Attached to Linux `vfio-pci` (`/dev/vfio/vfio` + `/dev/vfio/<grp>`)
 * (`1`). */
#define LIBTPU_PCI_ATTACHMENT_LINUX_VFIO_PCI ((uint8_t)1U)
/** @brief Attached to Linux `gasket` (`/dev/accel0..N`) (`2`). */
#define LIBTPU_PCI_ATTACHMENT_LINUX_GASKET_ACCEL ((uint8_t)2U)

/** @brief Tensor compute runs on the host CPU SIMD runtime (`0`). */
#define LIBTPU_COMPUTE_PROVENANCE_HOST_CPU_SIMD_RUNTIME ((uint8_t)0U)
/** @brief Tensor compute runs on `wgpu` / `WebGPU` (`WGSL`) compute shaders
 * (`1`). */
#define LIBTPU_COMPUTE_PROVENANCE_WGPU_COMPUTE_SHADER ((uint8_t)1U)
/** @brief Tensor compute is delegated via `PJRT_TPU_LIBRARY_PATH` (`2`). */
#define LIBTPU_COMPUTE_PROVENANCE_EXTERNAL_PJRT_PLUGIN_PROXY ((uint8_t)2U)
/** @brief Tensor compute executes directly on physical TPU `TensorCore`/`MXU`
 * silicon (`3`). */
#define LIBTPU_COMPUTE_PROVENANCE_PHYSICAL_ASIC_TENSOR_CORE ((uint8_t)3U)

/**
 * @brief Queries the physical Linux `PCIe` character-device attachment state of
 * `client` (or the active global runtime configuration when `client == NULL`),
 * orthogonal to where tensor compute runs (`libtpu_rs_query_pci_attachment`).
 * @param client Optional initialized `const PJRT_Client*` (`NULL` probes global
 * config).
 * @param attachment_out Non-null output pointer receiving
 * `LIBTPU_PCI_ATTACHMENT_*`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus libtpu_rs_query_pci_attachment(const PJRT_Client *client,
                                             uint8_t *attachment_out);

/**
 * @brief Queries where tensor operations (`dot_general`, elementwise,
 * reductions, collectives) actually execute on `device_id`
 * (`libtpu_rs_query_compute_provenance`).
 * @param client Optional initialized `const PJRT_Client*` (`NULL` probes global
 * config).
 * @param device_id Target logical TPU device ordinal (`0..63`).
 * @param provenance_out Non-null output pointer receiving
 * `LIBTPU_COMPUTE_PROVENANCE_*`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus libtpu_rs_query_compute_provenance(const PJRT_Client *client,
                                                 uint32_t device_id,
                                                 uint8_t *provenance_out);

/**
 * @brief Fixed-layout 64-byte C11/C++20 snapshot of physical BAR0/GCSR thermal,
 * power, duty-cycle, HBM utilization, and `Stepwatch` core-state registers
 * (`LibTpuHardwareSensorTelemetry`, `Phase 9` §12.1).
 */
typedef struct LibTpuHardwareSensorTelemetry {
  /** @brief Logical/physical TPU device ordinal (`0..63`). */
  uint32_t device_id;
  /** @brief Junction temperature in millicelsius
   * (`BAR0_CSR_THERMAL_MILLICELSIUS`). */
  uint32_t thermal_millicelsius;
  /** @brief Board/package power draw in milliwatts
   * (`BAR0_CSR_POWER_MILLIWATTS`). */
  uint32_t power_milliwatts;
  /** @brief Active `TensorCore` duty-cycle in basis points (`0..=10000`). */
  uint32_t duty_cycle_bps;
  /** @brief Physical HBM utilization in basis points (`0..=10000`). */
  uint32_t hbm_utilization_bps;
  /** @brief `Stepwatch` active core run-status bitmask (`TC0..1`, `SC0..3`). */
  uint32_t stepwatch_active_core_mask;
  /** @brief `Stepwatch` stalled-on-`VWAIT`/`SyncFlag` core bitmask. */
  uint32_t stepwatch_stalled_core_mask;
  /** @brief Explicit 4-byte alignment padding (`0`). */
  uint32_t reserved_pad;
  /** @brief Live `Stepwatch` `TensorCore 0` hardware `PC` GCSR byte offset. */
  uint64_t tc0_pc;
  /** @brief Live `Stepwatch` `SparseCore 0` hardware `PC` GCSR byte offset. */
  uint64_t sc0_pc;
  /** @brief Currently allocated physical HBM bytes on this chip. */
  uint64_t hbm_bytes_in_use;
  /** @brief Total physical HBM byte capacity on this chip. */
  uint64_t hbm_capacity_bytes;
} LibTpuHardwareSensorTelemetry;

/**
 * @brief Queries the 64-byte BAR0/GCSR thermal, power, duty-cycle, HBM
 * utilization, and `Stepwatch` core-state snapshot for `device_id` (`0..63`)
 * (`libtpu_rs_query_hardware_sensor_telemetry`).
 * @param device_id Target logical/physical TPU device ordinal (`0..63`).
 * @param out_telemetry Non-null writable pointer receiving the 64-byte
 * `LibTpuHardwareSensorTelemetry`.
 * @return `LibTpuCStatus` (`code == 0` on success, `code == 5` when
 * `device_id >= 64`).
 */
LibTpuCStatus libtpu_rs_query_hardware_sensor_telemetry(
    uint32_t device_id, LibTpuHardwareSensorTelemetry *out_telemetry);

/**
 * @brief 64-byte C ABI host SIMD & emulated-TPU capability snapshot
 * (`LibTpuHostSimdCapabilities`, Phase 2 §5.2).
 */
typedef struct LibTpuHostSimdCapabilities {
  /** @brief Active `SimdIsaLevel` discriminant (`0..=7`). */
  uint32_t simd_isa_level;
  /** @brief Underlying physical silicon `SimdIsaLevel` discriminant (`0..=7`).
   */
  uint32_t physical_simd_isa_level;
  /** @brief Total persistent `GemmWorkerPool` threads (workers + caller). */
  uint32_t active_gemm_workers;
  /** @brief Configured virtual TPU chip count (`>= 1`). */
  uint32_t virtual_chip_count;
  /** @brief Balanced `SubteamThreadsPerVirtualChip` budget per virtual chip. */
  uint32_t subteam_threads_per_chip;
  /** @brief Stationary `PackedPanelCache` active entry count. */
  uint32_t packed_panel_cache_entries;
  /** @brief Cumulative stationary `PackedPanelCache` hit count. */
  uint64_t packed_panel_cache_hits;
  /** @brief Cumulative stationary `PackedPanelCache` miss count. */
  uint64_t packed_panel_cache_misses;
  /** @brief Effective per-chip `EmulatedHbmQuotaBytes` limit in bytes. */
  uint64_t emulated_hbm_quota_bytes;
  /** @brief Peak allocated emulated HBM bytes observed across active devices.
   */
  uint64_t emulated_hbm_peak_bytes;
  /** @brief Active execution backend code (`1 = PhysicalTpuSilicon`,
   * `2 = VirtualEmulator`). */
  uint32_t execution_backend_code;
  /** @brief `1` when active `simd_isa_level` dispatches fused `bf16x2` /
   * `BFMMLA` / `AMX-BF16` pair panels, else `0`. */
  uint32_t uses_fused_bf16_pair_gemm;
} LibTpuHostSimdCapabilities;

/**
 * @brief Queries the 64-byte host SIMD & emulated-TPU capability snapshot
 * (`libtpu_rs_query_host_simd_capabilities`).
 * @param out_capabilities Non-null writable pointer receiving the 64-byte
 * `LibTpuHostSimdCapabilities`.
 * @return `LibTpuCStatus` (`code == 0` on success, `code == 3` if
 * `out_capabilities == NULL`).
 */
LibTpuCStatus libtpu_rs_query_host_simd_capabilities(
    LibTpuHostSimdCapabilities *out_capabilities);

/**
 * @brief Queries cumulative process-wide host-CPU GEMM worker and VLIW VM
 * bundle execution counters (`libtpu_rs_query_host_emulator_counters`).
 * @param gemm_invocations_out Non-null writable pointer receiving cumulative
 * host-CPU GEMM invocations.
 * @param vm_bundle_executions_out Non-null writable pointer receiving
 * cumulative host-CPU VLIW VM bundle evaluations.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_query_host_emulator_counters(uint64_t *gemm_invocations_out,
                                       uint64_t *vm_bundle_executions_out);

/**
 * @brief 80-byte C ABI argument envelope for
 * `libtpu_rs_lower_hlo_to_wgsl_bundle_proto` (`LibTpuLowerWgslBundleArgs`,
 * Phase 6 §9.3).
 */
typedef struct LibTpuLowerWgslBundleArgs {
  /** @brief Byte size of `LibTpuLowerWgslBundleArgs` (`80` on 64-bit targets).
   */
  size_t struct_size;
  /** @brief Optional UTF-8 program format pointer (`"mlir"`, `"hlo"`,
   * `"hlo_with_config"`; `NULL` defaults to `"mlir"`). */
  const char *format_ptr;
  /** @brief Byte length of `format_ptr` (`0` defaults to `"mlir"`). */
  size_t format_len;
  /** @brief Non-null pointer to textual or binary MLIR / `StableHLO` / `VHLO`
   * / `HLO` bytes. */
  const uint8_t *code_ptr;
  /** @brief Byte length of `code_ptr` (`> 0`). */
  size_t code_len;
  /** @brief Target `TpuGeneration` discriminant (`2`=`V2`..`9`=`V4Lite`). */
  int32_t tpu_generation;
  /** @brief Target `WgslDispatchMode` discriminant (`0`=`Auto`,
   * `1`=`FusedKernels`, `2`=`RawVliwVm`, `3`=`WasmSimd128`). */
  uint32_t wgsl_dispatch_mode;
  /** @brief Bitmask of `WgpuAdapterFeatureMask` flags (`1 = SHADER_F16`,
   * `2 = TIMESTAMP_QUERY`). */
  uint32_t adapter_feature_mask;
  /** @brief Participating virtual TPU shard count (`0` defaults to `1`). */
  uint32_t num_shards;
  /** @brief Optional destination buffer receiving serialized
   * `WgslExecutableBundleProto` wire bytes (`NULL` queries size only). */
  uint8_t *out_bytes;
  /** @brief Capacity of `out_bytes` in bytes. */
  size_t max_out_len;
  /** @brief Non-null output pointer receiving the full serialized byte length.
   */
  size_t *actual_out_len;
} LibTpuLowerWgslBundleArgs;

/**
 * @brief Lowers an MLIR / `StableHLO` / `VHLO` / `HLO` module directly into
 * serialized `libtpu.ext.WgslExecutableBundleProto` wire bytes without linking
 * `wgpu` (`libtpu_rs_lower_hlo_to_wgsl_bundle_proto`, Phase 6 §9.3).
 * @param args Non-null mutable pointer to `LibTpuLowerWgslBundleArgs`.
 * @return `LibTpuCStatus` (`code == 0` on success).
 */
LibTpuCStatus
libtpu_rs_lower_hlo_to_wgsl_bundle_proto(LibTpuLowerWgslBundleArgs *args);

/**
 * @brief Strongly-typed C11 `libtpu==0.0.55` `stepwatch.proto`
 * `attributed_cause` discriminant (`LibTpuStepwatchAttributedCause`).
 */
typedef enum LibTpuStepwatchAttributedCause {
  /** @brief Unspecified StepWatch cause (`0`). */
  LIBTPU_STEPWATCH_CAUSE_UNSPECIFIED = 0,
  /** @brief Host compute stall (`MXLA_HOST_COMPUTE`, `1`). */
  LIBTPU_STEPWATCH_CAUSE_MXLA_HOST_COMPUTE = 1,
  /** @brief Device-to-host DMA stall (`MXLA_D2H_DMA`, `2`). */
  LIBTPU_STEPWATCH_CAUSE_MXLA_D2H_DMA = 2,
  /** @brief Host-to-device DMA stall (`MXLA_H2D_DMA`, `3`). */
  LIBTPU_STEPWATCH_CAUSE_MXLA_H2D_DMA = 3,
  /** @brief DCN transmit stall (`MXLA_DCN_TX`, `4`). */
  LIBTPU_STEPWATCH_CAUSE_MXLA_DCN_TX = 4,
  /** @brief DCN receive stall (`MXLA_DCN_RX`, `5`). */
  LIBTPU_STEPWATCH_CAUSE_MXLA_DCN_RX = 5,
  /** @brief ICI collective stall (`MXLA_ICI_COLLECTIVE`, `6`). */
  LIBTPU_STEPWATCH_CAUSE_MXLA_ICI_COLLECTIVE = 6,
  /** @brief SparseCore stall (`MXLA_SPARSECORE_STALL`, `7`). */
  LIBTPU_STEPWATCH_CAUSE_MXLA_SPARSECORE_STALL = 7
} LibTpuStepwatchAttributedCause;

/**
 * @brief Strongly-typed C11 `libtpu==0.0.55` `xla.StridedGatherProto`
 * host-buffer gather plan (`LibTpuStridedGatherSpec`, `48` bytes on 64-bit).
 */
typedef struct LibTpuStridedGatherSpec {
  /** @brief Non-zero element byte width (`element_size`). */
  size_t element_size;
  /** @brief Number of logical axes (`0..=6`). */
  size_t rank;
  /** @brief Axis extent array of length `rank` (`counts`). */
  const size_t *counts;
  /** @brief Starting byte offset inside `host_src` (`src_byte_offset`). */
  ptrdiff_t src_byte_offset;
  /** @brief Accessible window byte span inside `host_src` (`src_byte_size`). */
  size_t src_byte_size;
  /** @brief Signed byte stride array of length `rank` (`src_byte_strides`). */
  const ptrdiff_t *src_byte_strides;
} LibTpuStridedGatherSpec;

/**
 * @brief Returns the canonical `0.0.55` `stepwatch.proto` `attributed_cause`
 * name string for `cause` (`libtpu_c11_stepwatch_attributed_cause_name`).
 * @param cause Numeric `LibTpuStepwatchAttributedCause` discriminant.
 * @return Non-null static C string name (`"STEPWATCH_CAUSE_UNSPECIFIED"` when
 * outside `0..=7`).
 */
const char *libtpu_c11_stepwatch_attributed_cause_name(int32_t cause);

/**
 * @brief Executes a checked `0.0.55` `StridedGatherSpec` host-buffer gather
 * (`libtpu_c11_strided_gather`), supporting arbitrary positive and negative
 * strides without panic or out-of-bounds reads.
 * @param spec Non-null pointer to `LibTpuStridedGatherSpec`.
 * @param host_src Source host allocation byte pointer.
 * @param host_src_len Total readable byte length of `host_src`.
 * @param out_dst Contiguous destination byte buffer.
 * @param out_dst_len Capacity of `out_dst` in bytes.
 * @return `0` (`OK`) on success or `3` (`INVALID_ARGUMENT`) on malformed or
 * out-of-bounds gather bounds.
 */
int32_t libtpu_c11_strided_gather(const LibTpuStridedGatherSpec *spec,
                                  const uint8_t *host_src, size_t host_src_len,
                                  uint8_t *out_dst, size_t out_dst_len);

/** @cond INTERNAL */
#if defined(__cplusplus)
static_assert(sizeof(PJRT_Extension_Base) == 24, "PJRT_Extension_Base == 24");
static_assert(sizeof(PJRT_Api_Version) == 24, "PJRT_Api_Version == 24");
static_assert(sizeof(PJRT_Api) == 1144, "PJRT_Api == 1144");
static_assert(sizeof(PJRT_Error_Destroy_Args) == 24, "Error_Destroy == 24");
static_assert(sizeof(PJRT_Error_Message_Args) == 40, "Error_Message == 40");
static_assert(sizeof(PJRT_Error_GetCode_Args) == 32, "Error_GetCode == 32");
static_assert(sizeof(PJRT_Program) == 48, "PJRT_Program == 48");
static_assert(sizeof(PJRT_Client_Create_Args) == 88, "Client_Create == 88");
static_assert(sizeof(PJRT_Client_Destroy_Args) == 24, "Client_Destroy == 24");
static_assert(sizeof(PJRT_Client_Devices_Args) == 40, "Client_Devices == 40");
static_assert(sizeof(PJRT_Client_LookupDevice_Args) == 40,
              "LookupDevice == 40");
static_assert(sizeof(PJRT_Client_Compile_Args) == 56, "Client_Compile == 56");
static_assert(sizeof(PJRT_Client_BufferFromHostBuffer_Args) == 120,
              "H2D == 120");
static_assert(sizeof(PJRT_Executable_Destroy_Args) == 24, "ExecDestroy == 24");
static_assert(sizeof(PJRT_Executable_NumOutputs_Args) == 32,
              "ExecNumOut == 32");
static_assert(sizeof(PJRT_Buffer_UnsafePointer_Args) == 32,
              "BufUnsafePtr == 32");
static_assert(sizeof(PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args) == 32,
              "BufOpaquePtr == 32");
static_assert(sizeof(PJRT_RawBuffer_Create_Args) == 32, "RawCreate == 32");
static_assert(sizeof(PJRT_RawBuffer_Destroy_Args) == 24, "RawDestroy == 24");
static_assert(sizeof(PJRT_RawBuffer_GetHostPointer_Args) == 32,
              "RawHostPtr == 32");
static_assert(sizeof(PJRT_RawBuffer_GetOnDeviceSizeInBytes_Args) == 32,
              "RawSize == 32");
static_assert(sizeof(PJRT_RawBuffer_GetMemorySpace_Args) == 32, "RawMem == 32");
static_assert(sizeof(PJRT_RawBuffer_CopyRaw_Args) == 56, "RawCopy == 56");
static_assert(sizeof(PJRT_MultiSlice_Config_NumSlices_Args) == 32,
              "MsNumSlices == 32");
static_assert(sizeof(PJRT_MultiSlice_Config_NumDevicesPerSlice_Args) == 40,
              "MsNumDevs == 40");
static_assert(sizeof(PJRT_MultiSlice_Config_SliceId_Args) == 32,
              "MsSliceId == 32");
static_assert(sizeof(PJRT_MultiSlice_Config_Serialize_Args) == 48,
              "MsSer == 48");
static_assert(sizeof(PJRT_XlaTransform_Register_Args) == 40, "XlaReg == 40");
static_assert(sizeof(PJRT_XlaTransform_Unregister_Args) == 32,
              "XlaUnreg == 32");
static_assert(sizeof(PJRT_XlaTransform_List_Args) == 40, "XlaList == 40");
static_assert(sizeof(PJRT_AbiVersion_IsCompatible_Args) == 40, "AbiCmp == 40");
static_assert(sizeof(TpuEmbeddingEngine_ConfigureMemory_Params) == 64,
              "EmbedCfgMem == 64");
static_assert(sizeof(TpuEmbeddingEngine_CollateMemory_Params) == 56,
              "EmbedCollateMem == 56");
static_assert(sizeof(PJRT_Executable_GetCostAnalysis_Args) == 40, "Cost == 40");
static_assert(sizeof(PJRT_Executable_OutputMemoryKinds_Args) == 48,
              "Mem == 48");
static_assert(sizeof(PJRT_Device_GetAttributes_Args) == 56, "DevAttrs == 56");
static_assert(sizeof(PJRT_Event_Create_Args) == 24, "Event_Create == 24");
static_assert(sizeof(PJRT_Event_Destroy_Args) == 24, "Event_Destroy == 24");
static_assert(sizeof(PJRT_Event_IsReady_Args) == 32, "Event_IsReady == 32");
static_assert(sizeof(PJRT_Event_Await_Args) == 24, "Event_Await == 24");
static_assert(sizeof(PJRT_Event_Set_Args) == 48, "Event_Set == 48");
static_assert(sizeof(PJRT_Event_OnReady_Args) == 40, "Event_OnReady == 40");
static_assert(sizeof(PJRT_Executable_OptimizedProgram_Args) == 32, "Opt == 32");
static_assert(sizeof(PJRT_Buffer_GetMemoryLayout_Args) == 104, "Layout == 104");
static_assert(sizeof(PJRT_Executable_Serialize_Args) == 56, "Serialize == 56");
static_assert(sizeof(PJRT_LoadedExecutable_Destroy_Args) == 24,
              "LDestroy == 24");
static_assert(sizeof(PJRT_LoadedExecutable_GetExecutable_Args) == 32,
              "LGet == 32");
static_assert(sizeof(PJRT_LoadedExecutable_Execute_Args) == 80, "LExec == 80");
static_assert(sizeof(PJRT_Executable_DeserializeAndLoad_Args) == 64,
              "Deser == 64");
static_assert(sizeof(PJRT_LoadedExecutable_Fingerprint_Args) == 40,
              "LFp == 40");
static_assert(sizeof(PJRT_Buffer_Destroy_Args) == 24, "BufDestroy == 24");
static_assert(sizeof(PJRT_Buffer_ElementType_Args) == 32, "BufElem == 32");
static_assert(sizeof(PJRT_Buffer_Dimensions_Args) == 40, "BufDims == 40");
static_assert(sizeof(PJRT_Buffer_CopyToDevice_Args) == 40, "BufCopy == 40");
static_assert(sizeof(PJRT_Buffer_ToHostBuffer_Args) == 56, "BufToHost == 56");
static_assert(sizeof(LibtpuSdk_Api) == 144, "LibtpuSdk_Api == 144");
static_assert(sizeof(LibtpuSdk_Error_Destroy_Args) == 8, "SdkErrDel == 8");
static_assert(sizeof(LibtpuSdk_ChipLocationToCoordinates) == 48,
              "Coords == 48");
static_assert(sizeof(TFNPD_PluginParams) == 40, "TFNPD_PluginParams == 40");
static_assert(sizeof(TFNPD_Api) == 176, "TFNPD_Api == 176");
static_assert(sizeof(TpuPartitionedCall_Params) == 24, "TpuPartCall == 24");
static_assert(sizeof(XLA_Shape) == 96, "XLA_Shape == 96");
static_assert(sizeof(TpuEmbeddingEngine_Params) == 56, "TpuEmbed == 56");
static_assert(sizeof(TpuDriverFn) == 224, "TpuDriverFn == 224");
static_assert(sizeof(PJRT_HostMemoryAllocator_Allocate_Args) == 64,
              "HostAlloc == 64");
static_assert(sizeof(PJRT_ExecutableMetadata) == 16, "ExecMeta == 16");
static_assert(sizeof(PJRT_DeviceDescription_MemoryDescriptions_Args) == 48,
              "MemDesc == 48");
static_assert(sizeof(PJRT_MemoryDescription_Kind_Args) == 48, "MemKind == 48");
static_assert(sizeof(PJRT_PhaseCompile_GetCompiler_Args) == 32,
              "PhaseGet == 32");
static_assert(sizeof(PJRT_PhaseCompile_Destroy_Args) == 24, "PhaseDel == 24");
static_assert(sizeof(PJRT_PhaseCompile_GetPhaseNames_Args) == 48,
              "PhaseNames == 48");
static_assert(sizeof(PJRT_PhaseCompile_RunPhase_Args) == 56, "PhaseRun == 56");
static_assert(sizeof(PJRT_Megascale_Handle_Args) == 24, "MegaHandle == 24");
static_assert(sizeof(PJRT_Megascale_Query_Args) == 32, "MegaQuery == 32");
static_assert(sizeof(PJRT_Collectives_CreateCommunicator_Args) == 48,
              "CommCreate == 48");
static_assert(sizeof(PJRT_Communicator_Destroy_Args) == 24, "CommDel == 24");
static_assert(sizeof(PJRT_Communicator_AllReduce_Args) == 64,
              "CommAllReduce == 64");
static_assert(sizeof(PJRT_TpuTopology_SliceConfig) == 56, "SliceConfig == 56");
static_assert(sizeof(PJRT_TpuTopology_MappingQuery_Args) == 48,
              "TopoMapping == 48");
static_assert(sizeof(PJRT_TpuTopology_ComputeSubsliceForDevices_Args) == 64,
              "ComputeSubslice == 64");
static_assert(sizeof(XLA_FFI_Api_Version) == 24, "XLA_FFI_Api_Version == 24");
static_assert(sizeof(XLA_FFI_Buffer) == 40, "XLA_FFI_Buffer == 40");
static_assert(sizeof(XLA_FFI_CallFrame) == 64, "XLA_FFI_CallFrame == 64");
static_assert(sizeof(XLA_FFI_Api) == 56, "XLA_FFI_Api == 56");
static_assert(sizeof(LibTpuPhase5Telemetry) == 88,
              "LibTpuPhase5Telemetry == 88");
static_assert(sizeof(PJRT_Client_Load_Args) == 56,
              "PJRT_Client_Load_Args == 56");
static_assert(sizeof(PJRT_Client_CreateViewOfDeviceBuffer_Args) == 120,
              "PJRT_Client_CreateViewOfDeviceBuffer_Args == 120");
static_assert(sizeof(LibTpuMegascaleErrorDigestSummary) == 256,
              "LibTpuMegascaleErrorDigestSummary == 256");
static_assert(sizeof(LibTpuGraduationTelemetry) == 64,
              "LibTpuGraduationTelemetry == 64");
static_assert(sizeof(LibTpuSiliconFrontierTelemetry) == 64,
              "LibTpuSiliconFrontierTelemetry == 64");
static_assert(sizeof(LibTpuPmuTelemetrySnapshot) == 184,
              "LibTpuPmuTelemetrySnapshot == 184");
static_assert(sizeof(LibTpuVfioBar2PinningStats) == 48,
              "LibTpuVfioBar2PinningStats == 48");
static_assert(sizeof(LibTpuSafetensorsP2pLoadArgs) == 64,
              "LibTpuSafetensorsP2pLoadArgs == 64");
static_assert(sizeof(LibTpuOrbaxP2pLoadArgs) == 64,
              "LibTpuOrbaxP2pLoadArgs == 64");
static_assert(sizeof(LibTpuMultiHostXSpaceMergeArgs) == 80,
              "LibTpuMultiHostXSpaceMergeArgs == 80");
static_assert(sizeof(LibTpuHardwareSensorTelemetry) == 64,
              "LibTpuHardwareSensorTelemetry == 64");
static_assert(sizeof(LibTpuHostSimdCapabilities) == 64,
              "LibTpuHostSimdCapabilities == 64");
static_assert(sizeof(LibTpuLowerWgslBundleArgs) == 80,
              "LibTpuLowerWgslBundleArgs == 80");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(PJRT_Extension_Base) == 24, "PJRT_Extension_Base == 24");
_Static_assert(sizeof(PJRT_Api_Version) == 24, "PJRT_Api_Version == 24");
_Static_assert(sizeof(PJRT_Api) == 1144, "PJRT_Api == 1144");
_Static_assert(sizeof(PJRT_Error_Destroy_Args) == 24, "Error_Destroy == 24");
_Static_assert(sizeof(PJRT_Error_Message_Args) == 40, "Error_Message == 40");
_Static_assert(sizeof(PJRT_Error_GetCode_Args) == 32, "Error_GetCode == 32");
_Static_assert(sizeof(PJRT_Program) == 48, "PJRT_Program == 48");
_Static_assert(sizeof(PJRT_Client_Create_Args) == 88, "Client_Create == 88");
_Static_assert(sizeof(PJRT_Client_Destroy_Args) == 24, "Client_Destroy == 24");
_Static_assert(sizeof(PJRT_Client_Devices_Args) == 40, "Client_Devices == 40");
_Static_assert(sizeof(PJRT_Client_LookupDevice_Args) == 40,
               "LookupDevice == 40");
_Static_assert(sizeof(PJRT_Client_Compile_Args) == 56, "Client_Compile == 56");
_Static_assert(sizeof(PJRT_Client_BufferFromHostBuffer_Args) == 120,
               "H2D == 120");
_Static_assert(sizeof(PJRT_LoadedExecutable_Execute_Args) == 80, "LExec == 80");
_Static_assert(sizeof(PJRT_Buffer_ToHostBuffer_Args) == 56, "BufToHost == 56");
_Static_assert(sizeof(PJRT_FFI_TypeID_Register_Args) == 40, "FFI_TypeID == 40");
_Static_assert(sizeof(PJRT_FFI_UserData_Add_Args) == 48, "FFI_UserData == 48");
_Static_assert(sizeof(PJRT_FFI_Register_Handler_Args) == 64, "FFI_Reg == 64");
_Static_assert(sizeof(PJRT_FFI_Extension) == 48, "PJRT_FFI_Extension == 48");
_Static_assert(sizeof(LibtpuSdk_Api) == 144, "LibtpuSdk_Api == 144");
_Static_assert(sizeof(LibtpuSdk_Error_Destroy_Args) == 8, "SdkErrDel == 8");
_Static_assert(sizeof(TpuDriverFn) == 224, "TpuDriverFn == 224");
_Static_assert(sizeof(LibTpuPhase5Telemetry) == 88,
               "LibTpuPhase5Telemetry == 88");
_Static_assert(sizeof(PJRT_Client_Load_Args) == 56,
               "PJRT_Client_Load_Args == 56");
_Static_assert(sizeof(PJRT_Client_CreateViewOfDeviceBuffer_Args) == 120,
               "PJRT_Client_CreateViewOfDeviceBuffer_Args == 120");
_Static_assert(sizeof(LibTpuMegascaleErrorDigestSummary) == 256,
               "LibTpuMegascaleErrorDigestSummary == 256");
_Static_assert(sizeof(LibTpuGraduationTelemetry) == 64,
               "LibTpuGraduationTelemetry == 64");
_Static_assert(sizeof(LibTpuSiliconFrontierTelemetry) == 64,
               "LibTpuSiliconFrontierTelemetry == 64");
_Static_assert(sizeof(LibTpuPmuTelemetrySnapshot) == 184,
               "LibTpuPmuTelemetrySnapshot == 184");
_Static_assert(sizeof(LibTpuVfioBar2PinningStats) == 48,
               "LibTpuVfioBar2PinningStats == 48");
_Static_assert(sizeof(LibTpuSafetensorsP2pLoadArgs) == 64,
               "LibTpuSafetensorsP2pLoadArgs == 64");
_Static_assert(sizeof(LibTpuOrbaxP2pLoadArgs) == 64,
               "LibTpuOrbaxP2pLoadArgs == 64");
_Static_assert(sizeof(LibTpuMultiHostXSpaceMergeArgs) == 80,
               "LibTpuMultiHostXSpaceMergeArgs == 80");
_Static_assert(sizeof(LibTpuHardwareSensorTelemetry) == 64,
               "LibTpuHardwareSensorTelemetry == 64");
_Static_assert(sizeof(LibTpuHostSimdCapabilities) == 64,
               "LibTpuHostSimdCapabilities == 64");
_Static_assert(sizeof(LibTpuLowerWgslBundleArgs) == 80,
               "LibTpuLowerWgslBundleArgs == 80");
#endif
/** @endcond */

#ifdef __cplusplus
}
#endif

#endif /* LIBTPU_H_ */
