//! `#[repr(C)]` `PhaseCompile`, `Triton`, `XLA_FFI`, and `TpuTopology` extension `*_Args`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Argument structure for `PJRT_PhaseCompile_GetPhaseNames` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_PhaseCompile_GetPhaseNames_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Phase compiler handle (`const PJRT_PhaseCompile_Compiler*`).
    pub phase_compiler: *const PJRT_PhaseCompile_Compiler,
    /// Output array of phase name pointers.
    pub phase_names: *const *const std::os::raw::c_char,
    /// Output array of phase name byte lengths.
    pub phase_names_sizes: *const usize,
    /// Output number of compilation phases.
    pub num_phase_names: usize,
}

/// Argument structure for `PJRT_Triton_Compile` (`88` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Triton_Compile_Args {
    /// Size of this struct (`88`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Triton MLIR module bytes pointer.
    pub module: *const std::os::raw::c_char,
    /// Triton MLIR module byte length.
    pub module_size: usize,
    /// Target architecture string pointer.
    pub arch_name: *const std::os::raw::c_char,
    /// Target architecture string byte length.
    pub arch_name_size: usize,
    /// Number of warps / sublanes.
    pub num_warps: i32,
    /// Number of CTAs / cores.
    pub num_ctas: i32,
    /// Number of software pipeline stages.
    pub num_stages: i32,
    /// Explicit 4-byte padding.
    pub pad: i32,
    /// Output compiled assembly/payload pointer.
    pub out_asm: *const std::os::raw::c_char,
    /// Output compiled assembly/payload byte size.
    pub out_asm_size: usize,
    /// Output shared memory / VMEM scratchpad size in bytes.
    pub out_smem_bytes: i64,
}

/// Collective reduction operation kind (`PJRT_Collectives_ReductionKind`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PJRT_Collectives_ReductionKind {
    /// Element-wise summation (`0`).
    #[default]
    Sum = 0,
    /// Element-wise product (`1`).
    Product = 1,
    /// Element-wise minimum (`2`).
    Min = 2,
    /// Element-wise maximum (`3`).
    Max = 3,
}

/// Collective operation group mode (`PJRT_Collectives_CollectiveOpKind`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PJRT_Collectives_CollectiveOpKind {
    /// Cross-module (SPMD partition) collective (`0`).
    #[default]
    CrossModule = 0,
    /// Cross-replica (data-parallel) collective (`1`).
    CrossReplica = 1,
}

/// Runtime callback category (`PJRT_Callback_Type`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PJRT_Callback_Type {
    /// Unknown callback type (`0`).
    #[default]
    Unknown = 0,
    /// TPU slice builder failure callback (`1`).
    TpuSliceBuilder = 1,
    /// Pre-fatal error notification callback (`2`).
    Prefatal = 2,
}

/// TPU slice builder failure classification (`PJRT_Callback_Tpu_SliceFailureType`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PJRT_Callback_Tpu_SliceFailureType {
    /// Unknown slice failure (`0`).
    #[default]
    SliceFailureUnknown = 0,
    /// Initialization error (`1`).
    InitError = 1,
    /// Worker disconnected (`2`).
    WorkerDisconnected = 2,
    /// Heartbeat check failure (`3`).
    HeartbeatCheckFailure = 3,
    /// Fast-reroute ICI failure (`4`).
    FastRerouteFailure = 4,
    /// Chip driver error (`5`).
    ChipDriverError = 5,
}

/// Payload passed to `PJRT_Callback_Type::TpuSliceBuilder` callbacks (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Callback_Tpu_SliceBuilderArgs {
    /// Size of this struct (`16`).
    pub struct_size: usize,
    /// Failure type (`PJRT_Callback_Tpu_SliceFailureType`).
    pub failure_type: i32,
    /// Explicit 4-byte alignment padding.
    pub pad: i32,
}

/// Payload passed to `PJRT_Callback_Type::Prefatal` callbacks (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Callback_PrefatalArgs {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Error code (`PJRT_Error_Code`).
    pub error_code: i32,
    /// Explicit 4-byte alignment padding.
    pub pad: i32,
    /// Pointer to error message text.
    pub error_message: *const std::os::raw::c_char,
    /// Byte length of `error_message`.
    pub error_message_size: usize,
}

/// Argument structure for `PJRT_HostMemoryAllocator_Allocate` (`64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_HostMemoryAllocator_Allocate_Args {
    /// Size of this struct (`64`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client handle (`PJRT_Client*`).
    pub client: *mut PJRT_Client,
    /// Requested allocation size in bytes.
    pub size: usize,
    /// Preferred NUMA node index.
    pub numa_node: i32,
    /// Explicit 4-byte alignment padding.
    pub pad: i32,
    /// Output allocated host memory pointer.
    pub ptr: *mut std::ffi::c_void,
    /// Output deleter callback function pointer.
    pub deleter: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    /// Output deleter user argument.
    pub deleter_arg: *mut std::ffi::c_void,
}

/// Serialized executable metadata structure (`PJRT_ExecutableMetadata`, `16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_ExecutableMetadata {
    /// Pointer to serialized `xla.PjRtExecutableMetadata` protobuf bytes.
    pub serialized_metadata: *const std::os::raw::c_char,
    /// Byte length of `serialized_metadata`.
    pub serialized_metadata_size: usize,
}

/// Argument structure for `PJRT_DeviceDescription_MemoryDescriptions` (`48` bytes, `min_struct_size = 32`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_DeviceDescription_MemoryDescriptions_Args {
    /// Size of this struct (`48`, or legacy `32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Device description handle (`const PJRT_DeviceDescription*`).
    pub device_description: *const PJRT_DeviceDescription,
    /// Output array of `const PJRT_MemoryDescription*` handles.
    pub memory_descriptions: *const *const PJRT_MemoryDescription,
    /// Output number of memory descriptions (written when `struct_size >= 40`).
    pub num_memory_descriptions: usize,
    /// Output index of default memory space (`0` = HBM, written when `struct_size >= 48`).
    pub default_memory_index: isize,
}

impl ExtensionArgsStruct for PJRT_DeviceDescription_MemoryDescriptions_Args {
    const MIN_STRUCT_SIZE: usize = 32;
}

/// Argument structure for `PJRT_MemoryDescription_Kind` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_MemoryDescription_Kind_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Memory description handle (`const PJRT_MemoryDescription*`).
    pub memory_description: *const PJRT_MemoryDescription,
    /// Output memory space kind string pointer.
    pub kind: *const std::os::raw::c_char,
    /// Output memory space kind string byte length.
    pub kind_size: usize,
    /// Output numeric kind ID (`0` = device/HBM, `1` = vmem, `2` = smem, `3` = `pinned_host`).
    pub kind_id: i32,
    /// Explicit 4-byte alignment padding.
    pub pad: i32,
}

/// Optional C transform hook signature for `PJRT_XlaTransform_Register`.
pub type PjrtXlaTransformCallbackFn =
    unsafe extern "C" fn(*const std::os::raw::c_char, usize, *mut std::ffi::c_void) -> i32;

/// Argument structure for `PJRT_XlaTransform_Register` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_XlaTransform_Register_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Transform pass name pointer.
    pub name: *const std::os::raw::c_char,
    /// Transform pass name byte length.
    pub name_size: usize,
    /// Optional C transform callback or output registration ID.
    pub transform_fn: usize,
}

/// Argument structure for `PJRT_XlaTransform_WaitForAll` (`24` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_XlaTransform_WaitForAll_Args {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client handle (`PJRT_Client*`).
    pub client: *mut PJRT_Client,
}

/// Argument structure for `PJRT_XlaTransform_Unregister` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_XlaTransform_Unregister_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Transform pass name pointer.
    pub name: *const std::os::raw::c_char,
    /// Transform pass name byte length.
    pub name_size: usize,
}

/// Argument structure for `PJRT_XlaTransform_List` (`40` bytes, `min_struct_size = 32`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_XlaTransform_List_Args {
    /// Size of this struct (`32` or `40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Output array of owned null-terminated transform pass name pointers.
    pub names_out: *const *const std::os::raw::c_char,
    /// Output number of registered transform passes.
    pub num_names_out: usize,
    /// Output array of transform pass byte lengths (written when `struct_size >= 40`).
    pub name_sizes_out: *const usize,
}

impl ExtensionArgsStruct for PJRT_XlaTransform_List_Args {
    const MIN_STRUCT_SIZE: usize = 32;
}

/// Argument structure for `PJRT_HostMemoryAllocator_Get` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_HostMemoryAllocator_Get_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client handle (`PJRT_Client*`).
    pub client: *mut PJRT_Client,
    /// Output host memory allocator capacity / descriptor.
    pub allocator_out: usize,
}

/// Argument structure for `PJRT_MultiSlice_Config_Serialize` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_MultiSlice_Config_Serialize_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Multi-slice config handle (`const PJRT_MultiSlice_Config*`).
    pub config: *const PJRT_MultiSlice_Config,
    /// Output serialized proto byte pointer.
    pub serialized_bytes: *const std::os::raw::c_char,
    /// Output serialized proto byte length.
    pub serialized_bytes_size: usize,
    /// Output opaque serialized proto holder.
    pub serialized_config: *mut std::ffi::c_void,
}

/// Argument structure for `PJRT_Communicator_AllReduce` and `ReduceScatter` (`64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Communicator_AllReduce_Args {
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
    /// Reduction operation code (`PJRT_Collectives_ReductionKind`).
    pub reduction_op: i32,
    /// Alignment padding.
    pub pad: i32,
    /// Element count.
    pub count: usize,
    /// Output completion event (`PJRT_Event*`).
    pub event: *mut PJRT_Event,
}

/// Argument structure for `PJRT_AbiVersion_RuntimeToProto` and `ExecutableToProto` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_AbiVersion_ToProto_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// ABI version handle (`const PJRT_AbiVersion_Holder*`).
    pub abi_version: *const PJRT_AbiVersion_Holder,
    /// Output serialized proto pointer.
    pub serialized_proto: *const std::os::raw::c_char,
    /// Output serialized proto byte length.
    pub serialized_proto_size: usize,
    /// Output serialized proto holder.
    pub serialized_proto_holder: *mut std::ffi::c_void,
}

/// Argument structure for `PJRT_TpuExecutable_GetCompiledMemoryStats` (`64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuExecutable_GetCompiledMemoryStats_Args {
    /// Size of this struct (`64`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Executable handle (`PJRT_Executable*`).
    pub executable: *mut PJRT_Executable,
    /// Generated code size in bytes.
    pub generated_code_size_in_bytes: i64,
    /// Argument size in bytes.
    pub argument_size_in_bytes: i64,
    /// Output size in bytes.
    pub output_size_in_bytes: i64,
    /// Alias size in bytes.
    pub alias_size_in_bytes: i64,
    /// Temporary buffer size in bytes.
    pub temp_size_in_bytes: i64,
}

/// C callback function pointer type for `PJRT_Callback_Extension`.
pub type PjrtRuntimeCallbackFn = unsafe extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void);

/// Argument structure for `PJRT_Callback_RegisterCallback` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_Callback_Register_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Client handle (`PJRT_Client*`).
    pub client: *mut PJRT_Client,
    /// Callback type identifier.
    pub callback_type: i64,
    /// Callback function pointer.
    pub callback_fn: Option<PjrtRuntimeCallbackFn>,
    /// User context pointer.
    pub user_arg: *mut std::ffi::c_void,
}

/// Argument structure for `PJRT_PhaseCompile_RunPhase` (`56` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_PhaseCompile_RunPhase_Args {
    /// Size of this struct (`56`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Phase compiler handle (`PJRT_PhaseCompile_Compiler*`).
    pub phase_compiler: *mut PJRT_PhaseCompile_Compiler,
    /// Input program bytes pointer.
    pub input_bytes: *const std::os::raw::c_char,
    /// Input program byte length.
    pub input_size: usize,
    /// Phase name pointer.
    pub phase_name: *const std::os::raw::c_char,
    /// Output artifact byte count.
    pub output_status: usize,
}

/// Argument structure for `PJRT_RawBuffer_CopyRawHostToDevice` and `CopyRawDeviceToHost` (`56` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_RawBuffer_CopyRaw_Args {
    /// Size of this struct (`56`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Raw buffer handle (`PJRT_RawBuffer*`).
    pub buffer: *mut PJRT_RawBuffer,
    /// Host source or destination pointer.
    pub host_ptr: *mut std::ffi::c_void,
    /// Byte offset within the raw device buffer.
    pub offset: i64,
    /// Number of bytes to transfer.
    pub transfer_size: i64,
    /// Output completion event (`PJRT_Event*`).
    pub event: *mut PJRT_Event,
}

/// `OpenXLA` Typed FFI API version structure (`XLA_FFI_Api_Version`, `24` bytes, v0.2).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XLA_FFI_Api_Version {
    /// Size of this struct (`24`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Major version (`0`).
    pub major_version: i32,
    /// Minor version (`2`).
    pub minor_version: i32,
}

/// `OpenXLA` Typed FFI buffer descriptor passed inside [`XLA_FFI_CallFrame`] (`XLA_FFI_Buffer`, `40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XLA_FFI_Buffer {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Element data type (`PJRT_Buffer_Type`).
    pub dtype: i32,
    /// Rank of the buffer (`dims` length).
    pub rank: i32,
    /// Mutable device/host data pointer.
    pub data: *mut std::ffi::c_void,
    /// Pointer to `rank` dimension extents (`const int64_t*`).
    pub dims: *const i64,
}

/// `OpenXLA` Typed FFI call frame passed to `XLA_FFI_Handler` callbacks (`XLA_FFI_CallFrame`, `64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XLA_FFI_CallFrame {
    /// Size of this struct (`64`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Pointer to the host `XLA_FFI_Api` vtable.
    pub api: *const XLA_FFI_Api,
    /// Opaque execution context pointer.
    pub ctx: *mut std::ffi::c_void,
    /// Execution stage (`0 = Instantiate`, `1 = Prepare`, `2 = Initialize`, `3 = Execute`).
    pub stage: i32,
    /// Number of input [`XLA_FFI_Buffer`] arguments.
    pub num_args: u32,
    /// Array of `num_args` input [`XLA_FFI_Buffer`] pointers.
    pub args: *const *const XLA_FFI_Buffer,
    /// Number of output [`XLA_FFI_Buffer`] return slots.
    pub num_rets: usize,
    /// Array of `num_rets` output [`XLA_FFI_Buffer`] pointers.
    pub rets: *const *mut XLA_FFI_Buffer,
}

/// `OpenXLA` Typed FFI handler callback signature (`XLA_FFI_Error* (*)(XLA_FFI_CallFrame*)`).
pub type XLA_FFI_Handler = unsafe extern "C" fn(*mut XLA_FFI_CallFrame) -> *mut PJRT_Error;

/// `OpenXLA` Typed FFI vtable (`XLA_FFI_Api`, `56` bytes, v0.2).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XLA_FFI_Api {
    /// Size of this struct (`56`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Embedded `XLA_FFI_Api_Version` (`0.2`).
    pub api_version: XLA_FFI_Api_Version,
    /// Handler registration entrypoint (`PJRT_FFI_Register_Handler`).
    pub register_handler: unsafe extern "C" fn(*mut std::ffi::c_void) -> *mut PJRT_Error,
    /// Type ID registration entrypoint (`PJRT_FFI_TypeID_Register`).
    pub register_type_id: unsafe extern "C" fn(*mut std::ffi::c_void) -> *mut PJRT_Error,
}

// SAFETY: Contains only immutable function pointers and version integers.
unsafe impl Sync for XLA_FFI_Api {}

/// Custom type lifecycle callbacks for `PJRT_FFI_Type_Register` (`PJRT_FFI_Type_Info`, `32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_FFI_Type_Info {
    /// Optional C deleter (`void (*)(void*)`).
    pub deleter: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    /// Reserved serialization callback.
    pub serialize: *const std::ffi::c_void,
    /// Reserved deserialization callback.
    pub deserialize: *const std::ffi::c_void,
}

/// `#[repr(C)]` argument structure for `PJRT_FFI_TypeID_Register` (`48` bytes, `min_struct_size = 40`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_FFI_TypeID_Register_Args {
    /// Size of this struct (`40` or `48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Pointer to custom type name UTF-8 bytes.
    pub type_name: *const std::os::raw::c_char,
    /// Byte length of `type_name`.
    pub type_name_size: usize,
    /// Output inline `int64_t` registered type ID (`>= 1`).
    pub type_id: i64,
    /// Optional pointer to [`PJRT_FFI_Type_Info`] (`0.0.54`).
    pub type_info: *const PJRT_FFI_Type_Info,
}

impl ExtensionArgsStruct for PJRT_FFI_TypeID_Register_Args {
    const MIN_STRUCT_SIZE: usize = 40;
}

/// `#[repr(C)]` argument structure for `PJRT_FFI_UserData_Add` (`48` bytes, `min_struct_size = 40`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_FFI_UserData_Add_Args {
    /// Size of this struct (`40` or `48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Target `PJRT_ExecuteContext*` handle.
    pub context: *mut PJRT_ExecuteContext,
    /// Registered type ID (`int64_t`).
    pub type_id: i64,
    /// User data opaque pointer.
    pub data: *mut std::ffi::c_void,
    /// Optional C deleter invoked when context finishes (`void (*)(void*)`).
    pub deleter: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
}

impl ExtensionArgsStruct for PJRT_FFI_UserData_Add_Args {
    const MIN_STRUCT_SIZE: usize = 40;
}

/// `#[repr(C)]` argument structure for `PJRT_FFI_Register_Handler` (`64` bytes, `min_struct_size = 52`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_FFI_Register_Handler_Args {
    /// Size of this struct (`52`, `56`, or `64`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// Custom-call target name UTF-8 pointer.
    pub target_name: *const std::os::raw::c_char,
    /// Byte length of `target_name`.
    pub target_name_size: usize,
    /// Typed `XLA_FFI_Handler` function pointer.
    pub handler: Option<XLA_FFI_Handler>,
    /// Platform name UTF-8 pointer (`"TPU"`).
    pub platform_name: *const std::os::raw::c_char,
    /// Byte length of `platform_name`.
    pub platform_name_size: usize,
    /// Bitmask of `XLA_FFI_Handler_TraitsBits` (`0` = default).
    pub traits: u32,
    /// Reserved alignment padding.
    pub pad: u32,
}

impl ExtensionArgsStruct for PJRT_FFI_Register_Handler_Args {
    const MIN_STRUCT_SIZE: usize = 52;
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ProcessCount` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ProcessCount_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output process count.
    pub process_count: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ChipsPerProcess` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ChipsPerProcess_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output chips per process count.
    pub chips_per_process: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_CoreCountPerChip` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_CoreCountPerChip_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output cores per chip count.
    pub core_count_per_chip: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ChipCount` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ChipCount_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output total chip count.
    pub chip_count: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_CoreCount` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_CoreCount_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output total core count.
    pub core_count: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_LogiDeviceCountPerProcess` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_LogiDeviceCountPerProcess_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output logical devices per process count.
    pub logi_device_count_per_process: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_LogiDeviceCount` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_LogiDeviceCount_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output total logical device count.
    pub logi_device_count: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_LogiDeviceCountPerChip` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_LogiDeviceCountPerChip_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output logical devices per chip count.
    pub logi_device_count_per_chip: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_CoreCountPerProcess` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_CoreCountPerProcess_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output cores per process count.
    pub core_count_per_process: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_HasLimitedIciConnectivity` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_HasLimitedIciConnectivity_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output boolean flag (`0` or `1`).
    pub has_limited_ici: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_IsSubsliceTopology` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_IsSubsliceTopology_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output boolean flag (`0` or `1`).
    pub is_subslice: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_IsValidSubslice` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_IsValidSubslice_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output boolean flag (`0` or `1`).
    pub is_valid_subslice: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ProcessBounds` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ProcessBounds_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Optional output pointer to `int32_t[3]` coordinate bounds array.
    pub coords_out: *mut i32,
    /// Output dimension count (`3`).
    pub num_coords: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ChipsPerProcessBounds` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ChipsPerProcessBounds_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Optional output pointer to `int32_t[3]` coordinate bounds array.
    pub coords_out: *mut i32,
    /// Output dimension count (`3`).
    pub num_coords: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ChipBounds` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ChipBounds_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Optional output pointer to `int32_t[3]` coordinate bounds array.
    pub coords_out: *mut i32,
    /// Output dimension count (`3`).
    pub num_coords: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ProcessCoordFromId` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ProcessCoordFromId_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Input process ID.
    pub process_id: usize,
    /// Optional output pointer to `int32_t[3]` coordinate array.
    pub coords_out: *mut i32,
    /// Output coordinate dimension count (`3`).
    pub num_coords: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ChipIdFromCoord` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ChipIdFromCoord_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Input pointer to `const int32_t[3]` coordinates (or null for `(0, 0, 0)`).
    pub coords: *const i32,
    /// Output global chip ID.
    pub chip_id_out: usize,
    /// Output chip index on owning process.
    pub idx_on_proc_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_LogiDeviceIdFromChipCoordAndIdx_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Input pointer to `const int32_t[3]` chip coordinates (or null for `(0, 0, 0)`).
    pub coords: *const i32,
    /// Input core index on chip (`out` receives logical device ID when `coords` is null).
    pub core_idx: usize,
    /// Output logical device ID.
    pub device_id_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ChipCoordAndIdxForLogiDevice` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ChipCoordAndIdxForLogiDevice_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Input logical device ID.
    pub device_id: usize,
    /// Optional output pointer to `int32_t[3]` chip coordinates.
    pub coords_out: *mut i32,
    /// Output core index on chip.
    pub core_idx_out: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ProcIdAndIdxOnProcForChip` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ProcIdAndIdxOnProcForChip_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Input global chip ID.
    pub chip_id: usize,
    /// Output process ID.
    pub out_proc_id: usize,
    /// Output chip index on process.
    pub out_idx_on_proc: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ProcIdAndIdxOnProcForLogiDevice` (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ProcIdAndIdxOnProcForLogiDevice_Args {
    /// Size of this struct (`48`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Input logical device ID.
    pub device_id: usize,
    /// Output process ID.
    pub out_proc_id: usize,
    /// Output device index on process.
    pub out_idx_on_proc: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ProcessIds` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ProcessIds_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Optional output pointer to `int32_t*` process IDs buffer.
    pub process_ids_out: *mut i32,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_ChipsOnProcess` (`40` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_ChipsOnProcess_Args {
    /// Size of this struct (`40`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Target process ID.
    pub process_id: usize,
    /// Output chip count on process.
    pub num_chips: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_LogiDeviceIdsOnProcess` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_LogiDeviceIdsOnProcess_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Optional output pointer to `int32_t*` logical device IDs buffer.
    pub device_ids_out: *mut i32,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_GetSliceConfig` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_GetSliceConfig_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Optional output `PJRT_TpuTopology_SliceConfig*` pointer.
    pub slice_config_out: *mut PJRT_TpuTopology_SliceConfig,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_GetSliceConfigs` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_GetSliceConfigs_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Optional output `PJRT_TpuTopology_SliceConfig*` array pointer.
    pub slice_configs_out: *mut PJRT_TpuTopology_SliceConfig,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_GetDefaultPlatformConfig` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_GetDefaultPlatformConfig_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output default platform generation ID.
    pub platform_config: usize,
}

/// Dedicated `#[repr(C)]` argument structure for `PJRT_TpuTopology_GetRoutingStrategy` (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PJRT_TpuTopology_GetRoutingStrategy_Args {
    /// Size of this struct (`32`).
    pub struct_size: usize,
    /// Optional chained `PJRT_Extension_Base*`.
    pub extension_start: *mut PJRT_Extension_Base,
    /// `PJRT_TopologyDescription*` handle.
    pub topology: *const PJRT_TopologyDescription,
    /// Output routing strategy code (`0 = DoradoShortestPath`).
    pub routing_strategy: usize,
}
