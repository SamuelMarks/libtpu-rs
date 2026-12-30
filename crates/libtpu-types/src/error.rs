//! Unified error types and status codes for `libtpu-rs`.
//!
//! Defines the single workspace-wide error enumeration [`LibTpuError`] powered by
//! `derive_more`, re-exporting status codes ([`codes`]) and boxed diagnostic payloads
//! ([`details`]) while keeping `size_of::<LibTpuError>() <= 96`.

use derive_more::{Display, Error, From};

/// Standard PJRT, Abseil, and `LibtpuSdk` status codes plus diagnostic [`ErrorPayload`] entries.
///
pub mod codes;
/// Outlined `#[cold]` boxed diagnostic constructors for compiler, HAL, and pod variants.
///
mod constructors_general;
/// Outlined `#[cold]` boxed diagnostic constructors for post-`v0.0.54` silicon, pod, and CPU variants.
///
mod constructors_post_v054;
/// Outlined `#[cold]` boxed diagnostic constructors for strict hardware provenance, `dot_general`, and anti-emulation gates.
///
mod constructors_provenance_audit;
/// Outlined `#[cold]` boxed diagnostic constructors for real-silicon, P2P, and Ironwood variants.
///
mod constructors_silicon;
/// Outlined `#[cold]` boxed diagnostic constructors for `libtpu==0.0.55` (`PJRT_Api` `v0.120`) variants.
///
mod constructors_v055;
/// Outlined `#[cold]` boxed diagnostic constructors for SR-IOV VF `FirmwareQueue`, `ContinuationQueue`, and BAR2 `UHI` variants.
///
mod constructors_vf_continuation;
/// Outlined `#[cold]` boxed diagnostic constructors for `WebGPU`, `WGSL`, and `WebAssembly` variants.
///
mod constructors_web_wgsl;
/// External crate error wrappers and domain-partitioned boxed `*Detail` payload structs.
///
pub mod details;
/// Structured `PJRT_Error_ForEachPayload` diagnostic key-value serialization.
///
mod payloads;
/// Status-code, category, retriability, gRPC, and strongly-typed ID projections.
///
mod projections;

pub use codes::*;
pub use details::*;

/// Single unified error enum for the entire `libtpu-rs` workspace.
///
/// Uses `derive_more` (`Display`, `Error`, `From`) without `anyhow` or `thiserror`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
pub enum LibTpuError {
    /// A null pointer was passed across an FFI boundary.
    #[display("Null pointer passed for parameter '{parameter}'")]
    #[from(ignore)]
    NullPointer {
        /// Name of the parameter that was null.
        parameter: &'static str,
    },
    /// A PJRT or SDK argument struct had a `struct_size` smaller than the minimum required size.
    #[display(
        "Invalid struct_size for {struct_name}: expected at least {expected_min}, got {actual}"
    )]
    #[from(ignore)]
    InvalidStructSize {
        /// Name of the C ABI structure.
        struct_name: &'static str,
        /// Minimum required byte size.
        expected_min: usize,
        /// Actual byte size provided by caller.
        actual: usize,
    },
    /// A C ABI struct size did not match the expected layout size (`StructSizeMismatch`).
    #[display("Struct size mismatch for {struct_name}: expected {expected}, got {actual}")]
    #[from(ignore)]
    StructSizeMismatch {
        /// Name of the C ABI structure.
        struct_name: &'static str,
        /// Expected byte size.
        expected: usize,
        /// Actual byte size provided by caller.
        actual: usize,
    },
    /// An invalid argument was supplied to a function or FFI entrypoint.
    #[display("Invalid argument '{parameter}': {reason}")]
    #[from(ignore)]
    InvalidArgument {
        /// Name of the invalid parameter.
        parameter: &'static str,
        /// Detailed explanation of why the argument is invalid.
        reason: String,
    },
    /// Element type integer does not map to a valid `PJRT_Buffer_Type` (`InvalidElementType`).
    #[display("Invalid element type code: {raw_type}")]
    #[from(ignore)]
    InvalidElementType {
        /// Raw integer element type code.
        raw_type: i32,
    },
    /// A tensor dimension extent was negative or out of bounds (`InvalidDimension`).
    #[display("Invalid dimension at axis {index}: {value}")]
    #[from(ignore)]
    InvalidDimension {
        /// Axis index.
        index: usize,
        /// Invalid dimension value.
        value: i64,
    },
    /// Memory space kind string is not recognized by the TPU runtime (`InvalidMemoryKind`).
    #[display("Invalid TPU memory kind '{kind}'")]
    #[from(ignore)]
    InvalidMemoryKind {
        /// Unrecognized memory kind string.
        kind: String,
    },
    /// Host DMA buffer address is not aligned to the required hardware page boundary (`DmaAlignmentError`).
    #[display(
        "DMA address {address:#x} is not aligned to required {required_alignment}-byte boundary"
    )]
    #[from(ignore)]
    DmaAlignmentError {
        /// Unaligned host address.
        address: u64,
        /// Required alignment in bytes.
        required_alignment: usize,
    },
    /// Requested host DMA mapping was not found in the active IOMMU table (`DmaMappingNotFound`).
    #[display("DMA mapping not found for host address {host_address:#x}")]
    #[from(ignore)]
    DmaMappingNotFound {
        /// Host virtual address that was not mapped.
        host_address: u64,
    },
    /// Attempted to fulfill a `PJRT_Buffer` alias that was already fulfilled (`AliasAlreadyFulfilled`).
    #[display("Alias buffer {buffer_id} has already been fulfilled")]
    #[from(ignore)]
    AliasAlreadyFulfilled {
        /// Identifier of the alias buffer.
        buffer_id: u64,
    },
    /// Linux VFIO IOMMU container or group operation failed (`VfioIommuError`).
    #[display("VFIO IOMMU error on group {group_id}: {reason}")]
    #[from(ignore)]
    VfioIommuError {
        /// IOMMU group number.
        group_id: u32,
        /// Detailed failure reason.
        reason: String,
    },
    /// Environment variable or `LIBTPU_INIT_ARGS` flag failed to parse (`EnvironmentParseError`).
    #[display("Failed to parse environment variable {variable}='{value}': {reason}")]
    #[from(ignore)]
    EnvironmentParseError {
        /// Environment variable or flag name.
        variable: String,
        /// Raw value string.
        value: String,
        /// Parse error explanation.
        reason: String,
    },
    /// Cross-replica or cross-slice collective operation failed (`CollectiveError`).
    #[display(
        "Collective operation '{op_name}' failed on communicator {communicator_id}: {reason}"
    )]
    #[from(ignore)]
    CollectiveError {
        /// Communicator identifier.
        communicator_id: u64,
        /// Name of the collective operation.
        op_name: &'static str,
        /// Failure explanation.
        reason: String,
    },
    /// Megascale multi-slice barrier timed out (`MegascaleBarrierTimeout`).
    #[display("Megascale barrier {barrier_id} timed out on slice {slice_id}")]
    #[from(ignore)]
    MegascaleBarrierTimeout {
        /// Slice identifier.
        slice_id: i32,
        /// Barrier identifier.
        barrier_id: u64,
    },
    /// Profiler session was in an unexpected state (`ProfilerStateError`).
    #[display("Profiler state error: expected {expected_state}, actual {actual_state}")]
    #[from(ignore)]
    ProfilerStateError {
        /// Expected state name.
        expected_state: &'static str,
        /// Actual state name.
        actual_state: &'static str,
    },
    /// Internal runtime invariant violation (`InternalError`).
    #[display("Internal TPU runtime error: {context}")]
    #[from(ignore)]
    InternalError {
        /// Internal error context description.
        context: String,
    },
    /// Integer conversion or checked arithmetic overflowed.
    #[display("Numeric overflow in {context}")]
    #[from(ignore)]
    NumericOverflow {
        /// Context where the numeric overflow occurred.
        context: &'static str,
    },
    /// The requested PJRT API version is incompatible with the runtime.
    #[display(
        "Unsupported API version {requested_major}.{requested_minor} (supported: {supported_major}.{supported_minor})"
    )]
    #[from(ignore)]
    UnsupportedApiVersion {
        /// Requested major version.
        requested_major: i32,
        /// Requested minor version.
        requested_minor: i32,
        /// Supported major version.
        supported_major: i32,
        /// Supported minor version.
        supported_minor: i32,
    },
    /// A requested TPU device ID was not found in the topology.
    #[display("TPU device {device_id} not found")]
    #[from(ignore)]
    DeviceNotFound {
        /// Identifier of the missing device.
        device_id: u32,
    },
    /// A TPU device is not addressable by the current host process.
    #[display("TPU device {device_id} is not addressable by process {process_index}")]
    #[from(ignore)]
    DeviceNotAddressable {
        /// Identifier of the non-addressable device.
        device_id: u32,
        /// Process index of the current client.
        process_index: i32,
    },
    /// Execution on a TPU device was poisoned by `PJRT_Device_PoisonExecution`.
    #[display("TPU device {device_id} execution poisoned at launch {launch_id}: {reason}")]
    #[from(ignore)]
    DevicePoisoned {
        /// Identifier of the poisoned device.
        device_id: u32,
        /// Launch ID that was poisoned.
        launch_id: i32,
        /// Poisoning reason message.
        reason: String,
    },
    /// A requested TPU chip at `(x, y, z)` was not found in the mesh topology.
    #[display("TPU chip at ({x}, {y}, {z}) not found in topology")]
    #[from(ignore)]
    ChipNotFound {
        /// X coordinate.
        x: u32,
        /// Y coordinate.
        y: u32,
        /// Z coordinate.
        z: u32,
    },
    /// A requested TPU host ID was not found in the topology.
    #[display("TPU host {host_id} not found in topology")]
    #[from(ignore)]
    HostNotFound {
        /// Identifier of the missing host.
        host_id: u32,
    },
    /// A requested memory space ID was not found.
    #[display("Memory space {memory_id} not found")]
    #[from(ignore)]
    MemorySpaceNotFound {
        /// Identifier of the missing memory space.
        memory_id: i32,
    },
    /// Device HBM or pinned host memory allocation exceeded available capacity.
    #[display(
        "Out of TPU memory: requested {requested_bytes} bytes, available {available_bytes} bytes"
    )]
    #[from(ignore)]
    OutOfMemory {
        /// Number of bytes requested.
        requested_bytes: usize,
        /// Number of bytes currently available.
        available_bytes: usize,
    },
    /// Host virtual memory DMA mapping failed.
    #[display("DMA mapping failed for host address {host_address:#x} (size={size}): {reason}")]
    #[from(ignore)]
    DmaMappingFailed {
        /// Host virtual address.
        host_address: u64,
        /// Mapping byte size.
        size: usize,
        /// Failure reason.
        reason: String,
    },
    /// Operation attempted on a buffer that has already been deleted or donated.
    #[display("Buffer {buffer_id} has been deleted")]
    #[from(ignore)]
    BufferDeleted {
        /// Identifier of the deleted buffer.
        buffer_id: u64,
    },
    /// Operation attempted on an executable that has already been deleted.
    #[display("Executable {executable_id} has been deleted")]
    #[from(ignore)]
    ExecutableDeleted {
        /// Identifier of the deleted executable.
        executable_id: u64,
    },
    /// Tensor shape or layout specification is invalid.
    #[display("Invalid tensor shape: {reason}")]
    #[from(ignore)]
    InvalidShape {
        /// Detailed reason for the shape invalidity.
        reason: String,
    },
    /// Element type integer does not map to a valid `PJRT_Buffer_Type`.
    #[display("Unsupported element type code: {raw_type}")]
    #[from(ignore)]
    UnsupportedElementType {
        /// Raw integer element type code.
        raw_type: i32,
    },
    /// Binary protobuf wire decoding failed.
    #[display("Protobuf decode error in {message_type}: {reason}")]
    #[from(ignore)]
    ProtobufDecodeError {
        /// Name of the protobuf message type.
        message_type: &'static str,
        /// Detailed wire decoding failure reason.
        reason: String,
    },
    /// Binary protobuf wire encoding failed.
    #[display("Protobuf encode error in {message_type}: {reason}")]
    #[from(ignore)]
    ProtobufEncodeError {
        /// Name of the protobuf message type.
        message_type: &'static str,
        /// Detailed wire encoding failure reason.
        reason: String,
    },
    /// Bidirectional `.proto` and Rust struct schema equivalence verification failed.
    #[display("Protobuf schema drift in {message_type} (field '{field_name}'): {reason}")]
    #[from(ignore)]
    ProtoSchemaDriftError {
        /// Fully-qualified protobuf message name (`package.MessageName`).
        message_type: &'static str,
        /// Field name or identifier where drift was detected.
        field_name: String,
        /// Detailed schema mismatch description.
        reason: String,
    },
    /// Parsing of an XLA `HloModuleProto` or textual HLO module failed.
    #[display("HLO parse error at {line}:{column}: {reason}")]
    #[from(ignore)]
    HloParseError {
        /// 1-based line number where the parse error occurred.
        line: usize,
        /// 1-based column number where the parse error occurred.
        column: usize,
        /// Detailed HLO parser diagnostic.
        reason: String,
    },
    /// Requested compilation phase name is invalid (`InvalidCompilationPhase`).
    #[display("Invalid compilation phase '{phase_name}'")]
    #[from(ignore)]
    InvalidCompilationPhase {
        /// Invalid compilation phase name.
        phase_name: String,
    },
    /// A named parameter failed UTF-8 validation with an underlying [`Utf8ErrorWrapper`] (`InvalidUtf8Argument`).
    #[display("Parameter '{parameter}' is not valid UTF-8: {source}")]
    #[from(ignore)]
    InvalidUtf8Argument {
        /// Name of the parameter containing invalid UTF-8 bytes.
        parameter: &'static str,
        /// Underlying UTF-8 validation error wrapper.
        #[error(not(source))]
        source: Utf8ErrorWrapper,
    },
    /// Operating system `eventfd` or pipe creation/signaling failed (`EventFdError`).
    #[display("EventFd error during {operation} (errno={errno}): {message}")]
    #[from(ignore)]
    EventFdError {
        /// Name of the `eventfd` syscall or operation.
        operation: &'static str,
        /// OS error number.
        errno: i32,
        /// Human-readable OS error message.
        message: String,
    },
    /// Checked integer arithmetic or conversion overflowed (`IntegerOverflow`).
    #[display("Integer overflow in {context}")]
    #[from(ignore)]
    IntegerOverflow {
        /// Context where the integer overflow occurred.
        context: &'static str,
    },
    /// Parsing of an MLIR `StableHLO` module failed.
    #[display("StableHLO parse error: {reason}")]
    #[from(ignore)]
    StableHloParseError {
        /// Detailed `StableHLO` parser diagnostic.
        reason: String,
    },
    /// HLO or `StableHLO` compilation failed.
    #[display("TPU compilation failed: {reason}")]
    #[from(ignore)]
    CompilationFailed {
        /// Compiler error message.
        reason: String,
    },
    /// A specific phased compilation step (`PJRT_PhaseCompile_Extension`) failed.
    #[display("Phase compilation failed in phase '{phase_name}': {reason}")]
    #[from(ignore)]
    PhaseCompilationFailed {
        /// Name of the compilation phase.
        phase_name: String,
        /// Failure diagnostic.
        reason: String,
    },
    /// Serialization of an executable or topology failed.
    #[display("Serialization failed: {reason}")]
    #[from(ignore)]
    SerializationFailed {
        /// Explanation of the serialization error.
        reason: String,
    },
    /// Deserialization of an executable or topology failed due to corrupt or incompatible bytes.
    #[display("Deserialization failed: {reason}")]
    #[from(ignore)]
    DeserializationFailed {
        /// Explanation of the deserialization error.
        reason: String,
    },
    /// Executable binary or VLIW instruction bundle bitstream failed format or CRC/parity verification (`InvalidExecutableFormat`).
    #[display("Invalid executable format: {reason}")]
    #[from(ignore)]
    InvalidExecutableFormat {
        /// Detailed reason why the executable or bundle bitstream is invalid.
        reason: String,
    },
    /// Program execution on a TPU core failed.
    #[display("Execution failed on device {device_id}: {reason}")]
    #[from(ignore)]
    ExecutionFailed {
        /// Device ID where execution failed.
        device_id: u32,
        /// Description of the execution fault.
        reason: String,
    },
    /// Host-to-device, device-to-host, or device-to-device DMA transfer failed.
    #[display("DMA transfer ({direction}) failed: {reason}")]
    #[from(ignore)]
    TransferFailed {
        /// Transfer direction description.
        direction: &'static str,
        /// Reason for the transfer failure.
        reason: String,
    },
    /// A `CopyToDeviceStream` chunk exceeded the total stream byte size.
    #[display(
        "CopyToDeviceStream overflow: attempted {attempted_bytes} bytes with {remaining_bytes} bytes remaining"
    )]
    #[from(ignore)]
    StreamOverflow {
        /// Number of bytes in the chunk being added.
        attempted_bytes: i64,
        /// Number of bytes remaining in the stream.
        remaining_bytes: i64,
    },
    /// An asynchronous host-to-device transfer buffer encountered an error.
    #[display("Async transfer error on buffer index {buffer_index}: {reason}")]
    #[from(ignore)]
    AsyncTransferError {
        /// Index of the transfer buffer in the manager.
        buffer_index: usize,
        /// Transfer failure description.
        reason: String,
    },
    /// Attempted to fulfill a `PJRT_Buffer` alias that was already fulfilled.
    #[display("Alias buffer {buffer_id} has already been fulfilled")]
    #[from(ignore)]
    AliasBufferAlreadyFulfilled {
        /// Identifier of the alias buffer.
        buffer_id: u64,
    },
    /// An asynchronous event completed with an error.
    #[display("Event {event_id} failed: {reason}")]
    #[from(ignore)]
    EventError {
        /// Identifier of the failed event.
        event_id: u64,
        /// Error reason attached to the event.
        reason: String,
    },
    /// A synchronization or tracking event failed without a specific numeric event ID.
    #[display("Event failed: {reason}")]
    #[from(ignore)]
    EventFailed {
        /// Error reason attached to the event.
        reason: String,
    },
    /// Low-level operating system or device file I/O failure.
    #[display("Hardware I/O error during {operation} (errno={errno}): {message}")]
    #[from(ignore)]
    HardwareIoError {
        /// Name of the syscall or hardware operation.
        operation: &'static str,
        /// OS error number.
        errno: i32,
        /// Human-readable OS error message.
        message: String,
    },
    /// Kernel driver `ioctl` call to `/dev/accel*` or `/dev/vfio/*` failed.
    #[display("Kernel ioctl {request:#x} failed (errno={errno}): {message}")]
    #[from(ignore)]
    IoctlFailed {
        /// Raw `ioctl` request command number.
        request: u64,
        /// OS error number.
        errno: i32,
        /// Human-readable error details.
        message: String,
    },
    /// `PCIe` BAR MMIO register read or write was out of bounds.
    #[display("PCIe BAR{bar_index} MMIO access out of bounds at offset {offset:#x} (size={size})")]
    #[from(ignore)]
    MmioOutOfBounds {
        /// `PCIe` BAR index (e.g., `0` or `2`).
        bar_index: u8,
        /// Byte offset into the BAR aperture.
        offset: u64,
        /// Access width in bytes.
        size: usize,
    },
    /// Attempted to stop or collect from a profiler session that is not active.
    #[display("TPU profiler session is not currently active")]
    #[from(ignore)]
    ProfilerNotActive,
    /// Attempted to start a profiler session that is already active.
    #[display("TPU profiler session is already active")]
    #[from(ignore)]
    ProfilerAlreadyActive,
    /// `TpuEmbeddingEngine` operation was called before `Finalize`.
    #[display("TPU embedding engine is not initialized")]
    #[from(ignore)]
    EmbeddingEngineNotInitialized,
    /// Requested `SparseCore` embedding table name was not found.
    #[display("TPU embedding table '{table_name}' not found")]
    #[from(ignore)]
    EmbeddingTableNotFound {
        /// Name of the missing embedding table.
        table_name: String,
    },
    /// Requested `LibtpuSdk` telemetry metric name was not found.
    #[display("TPU telemetry metric '{metric_name}' not found")]
    #[from(ignore)]
    MetricNotFound {
        /// Name of the unknown telemetry metric.
        metric_name: String,
    },
    /// Requested debug or host callback ID was not found.
    #[display("Callback ID {callback_id} not found")]
    #[from(ignore)]
    CallbackNotFound {
        /// Identifier of the missing callback.
        callback_id: u64,
    },
    /// Requested XLA transform pass name was not found in the transform registry.
    #[display("XLA transform '{transform_name}' not found")]
    #[from(ignore)]
    TransformNotFound {
        /// Name of the missing XLA transform pass.
        transform_name: String,
    },
    /// Requested PJRT extension type is not registered.
    #[display("PJRT extension type {extension_type} not found")]
    #[from(ignore)]
    ExtensionNotFound {
        /// Raw extension type identifier.
        extension_type: i32,
    },
    /// A synchronization primitive (`Mutex` or `RwLock`) was poisoned.
    #[display("Synchronization lock poisoned for {resource}")]
    #[from(ignore)]
    LockPoisoned {
        /// Name of the locked resource.
        resource: &'static str,
    },
    /// A C string or byte slice failed UTF-8 validation.
    #[display("{_0}")]
    Utf8ConversionFailed(#[error(not(source))] Utf8ErrorWrapper),
    /// A named parameter failed UTF-8 validation across an FFI boundary.
    #[display("Parameter '{parameter}' is not valid UTF-8")]
    #[from(ignore)]
    Utf8ConversionError {
        /// Name of the parameter containing invalid UTF-8 bytes.
        parameter: &'static str,
    },
    /// A `prost` protobuf wire decoding operation failed.
    #[display("{_0}")]
    ProstDecodeFailed(#[error(not(source))] ProstDecodeErrorWrapper),
    /// A `prost` protobuf wire encoding operation failed.
    #[display("{_0}")]
    ProstEncodeFailed(#[error(not(source))] ProstEncodeErrorWrapper),
    /// A `prost_reflect` dynamic descriptor pool operation failed.
    #[display("{_0}")]
    ProstReflectDescriptorFailed(#[error(not(source))] ProstReflectErrorWrapper),
    /// A hardware `SyncFlag` wait barrier timed out before reaching the expected threshold.
    #[display(
        "SyncFlag {sync_flag_id} timed out on device {device_id}: expected >= {expected_value}, actual {actual_value}"
    )]
    #[from(ignore)]
    SyncFlagTimeout {
        /// Logical device ID.
        device_id: u32,
        /// Hardware `SyncFlag` register index.
        sync_flag_id: u32,
        /// Minimum expected counter value.
        expected_value: u32,
        /// Observed counter value at timeout.
        actual_value: u32,
    },
    /// A host command continuation (`HostCommandOpcodeProto`) failed during dispatch.
    #[display("Host command (opcode={opcode}, continuation_id={continuation_id}) failed: {reason}")]
    #[from(ignore)]
    HostCommandError {
        /// Raw `HostCommandOpcodeProto` discriminant.
        opcode: i32,
        /// Host continuation identifier.
        continuation_id: u64,
        /// Failure diagnostic.
        reason: String,
    },
    /// Low-level optimizer (`LLO`) physical register allocation exceeded hardware register file capacity.
    #[display(
        "Register allocation failed for {reg_class}: requested {requested} registers, capacity {capacity}"
    )]
    #[from(ignore)]
    RegisterAllocationFailed {
        /// Hardware register file class (`SREG`, `PREG`, `VREG`, `VMASK`).
        reg_class: &'static str,
        /// Number of live registers requested.
        requested: usize,
        /// Hardware register file capacity.
        capacity: usize,
    },
    /// An unexpected panic was caught at an `extern "C"` FFI boundary.
    #[display("FFI boundary panic caught in '{symbol}': {detail}")]
    #[from(ignore)]
    FfiBoundaryPanic {
        /// Exported C symbol name where the unwind was intercepted.
        symbol: &'static str,
        /// Extracted panic payload description.
        detail: String,
    },
    /// An ELF, Mach-O, or PE binary object failed to parse via `goblin`.
    #[display("{_0}")]
    GoblinParseFailed(#[error(not(source))] GoblinErrorWrapper),
    /// A CLI flag failed to parse via `lexopt`.
    #[display("{_0}")]
    LexoptParseFailed(#[error(not(source))] LexoptErrorWrapper),
    /// An ELF, Mach-O, or PE binary failed to parse via `object`.
    #[display("{_0}")]
    ObjectParseFailed(#[error(not(source))] ObjectErrorWrapper),
    /// A DWARF `.eh_frame` unwind section failed to parse via `gimli`.
    #[display("{_0}")]
    GimliParseFailed(#[error(not(source))] GimliErrorWrapper),
    /// An Itanium C++ ABI symbol failed to demangle via `cpp_demangle`.
    #[display("{_0}")]
    CppDemangleFailed(#[error(not(source))] CppDemangleErrorWrapper),
    /// A standard library I/O operation failed.
    #[display("{_0}")]
    IoFailed(#[error(not(source))] IoErrorWrapper),
    /// An executable or shared library binary had an invalid or unsupported format.
    #[display("Binary format error: {reason}")]
    #[from(ignore)]
    BinaryFormatError {
        /// Detailed explanation of the binary format failure.
        reason: String,
    },
    /// An operation is recognized by the ABI but intentionally unimplemented.
    #[display("Operation '{operation}' is not implemented")]
    #[from(ignore)]
    UnimplementedOperation {
        /// Name of the unimplemented operation.
        operation: &'static str,
    },
    /// Unrecognized TPU hardware generation identifier (`UnsupportedGeneration`).
    #[display("Unsupported TPU generation '{raw_value}'")]
    #[from(ignore)]
    UnsupportedGeneration {
        /// Raw generation string that could not be parsed.
        raw_value: String,
    },
    /// Host-to-device or device-to-host byte length mismatch (`BufferShapeMismatch`).
    #[display("Buffer shape byte mismatch: expected {expected_bytes}, got {actual_bytes}")]
    #[from(ignore)]
    BufferShapeMismatch {
        /// Expected byte length for the tensor shape.
        expected_bytes: usize,
        /// Actual byte length provided by caller.
        actual_bytes: usize,
    },
    /// HBM or VMEM region exhaustion in `HbmRegionAllocator` (`OutOfDeviceMemory`).
    #[display(
        "Out of device memory in {memory_kind}: requested {requested}, available {available}"
    )]
    #[from(ignore)]
    OutOfDeviceMemory {
        /// Number of bytes requested.
        requested: usize,
        /// Number of bytes available.
        available: usize,
        /// Memory space kind name.
        memory_kind: &'static str,
    },
    /// Unmapped or misaligned device physical/IOVA address (`InvalidDeviceAddress`).
    #[display("Invalid device address {address:#x}")]
    #[from(ignore)]
    InvalidDeviceAddress {
        /// Raw device physical or IOVA address.
        address: u64,
    },
    /// Linux `PCIe` `/sys/bus/pci/devices` or `/sys/class/accel` enumeration error (`SysfsDiscoveryFailed`).
    #[display("Sysfs device discovery failed at '{path}': {reason}")]
    #[from(ignore)]
    SysfsDiscoveryFailed {
        /// Sysfs directory path.
        path: String,
        /// Failure diagnostic.
        reason: String,
    },
    /// `TensorCore` or `SparseCore` ECC, MXU overflow, or `SyncFlag` timeout fault (`HardwareFault`).
    #[display("Hardware fault on device {device_id} (CSR={status_csr:#x}): {fault_description}")]
    #[from(ignore)]
    HardwareFault {
        /// Logical device ID where the fault occurred.
        device_id: u32,
        /// Raw status CSR register value.
        status_csr: u64,
        /// Static description of the hardware fault bit.
        fault_description: &'static str,
    },
    /// Textual MLIR / `StableHLO` / HLO syntax or semantic error (`MlirParseError`).
    #[display("MLIR parse error at {line}:{column}: {reason}")]
    #[from(ignore)]
    MlirParseError {
        /// 1-based line number.
        line: usize,
        /// 1-based column number.
        column: usize,
        /// Diagnostic message.
        reason: String,
    },
    /// Binary `ML\xefR` container or bitstream decoding error (`MlirBytecodeDecodeError`).
    #[display("MLIR bytecode decode error at offset {offset} (section {section_id}): {reason}")]
    #[from(ignore)]
    MlirBytecodeDecodeError {
        /// Byte offset in the `ML\xefR` payload.
        offset: usize,
        /// MLIR bytecode section identifier (`0..=5`).
        section_id: u8,
        /// Static failure description.
        reason: &'static str,
    },
    /// SSA dominance, operand arity, or shape inference violation (`HloVerificationError`).
    #[display("HLO verification error in '{instruction_name}': {reason}")]
    #[from(ignore)]
    HloVerificationError {
        /// Name of the failing HLO instruction.
        instruction_name: String,
        /// Verification failure explanation.
        reason: String,
    },
    /// Invalid minor-to-major permutation or tile specification (`LayoutAssignmentError`).
    #[display("Layout assignment error for {shape_summary}: {reason}")]
    #[from(ignore)]
    LayoutAssignmentError {
        /// Summary of the tensor shape.
        shape_summary: String,
        /// Static layout assignment failure reason.
        reason: &'static str,
    },
    /// Binary ELF/Mach-O/PE header, symbol, relocation, or DWARF `.eh_frame` parse error (`ElfInspectionError`).
    #[display("ELF inspection error: {reason}")]
    #[from(ignore)]
    ElfInspectionError {
        /// Detailed inspection failure reason.
        reason: String,
    },
    /// DWARF `.eh_frame` or `.eh_frame_hdr` Call Frame Information (`CFI`) parsing failed (`DwarfCfiParseError`).
    #[display("DWARF CFI parse error at offset {offset:#x}: {reason}")]
    #[from(ignore)]
    DwarfCfiParseError {
        /// Byte offset in the `.eh_frame` or `.eh_frame_hdr` section.
        offset: u64,
        /// Static diagnostic explanation.
        reason: &'static str,
    },
    /// Embedded `filewrapper_toc` CSR decompression failure (`BrotliDecompressionError`).
    #[display("Brotli decompression error for '{resource_name}': {reason}")]
    #[from(ignore)]
    BrotliDecompressionError {
        /// Embedded TOC resource name.
        resource_name: String,
        /// Decompression failure explanation.
        reason: String,
    },
    /// Host filesystem or memory-map I/O failure (`IoError`).
    #[display("I/O error during {operation}: {reason}")]
    #[from(ignore)]
    IoError {
        /// Operation name.
        operation: &'static str,
        /// Failure reason string.
        reason: String,
    },
    /// Register slot index exceeded physical 8-bit VLIW bundle encoding capacity (`RegisterIndexOverflow`).
    #[display("Register slot index {slot_index} exceeds maximum encoding capacity {max_registers}")]
    #[from(ignore)]
    RegisterIndexOverflow {
        /// Requested logical or physical register slot index.
        slot_index: usize,
        /// Maximum representable register index.
        max_registers: usize,
    },
    /// Tensor dimension rank exceeded maximum supported hardware rank (`InvalidDimensionCount`).
    #[display("Invalid dimension count {num_dims}: maximum supported rank is {max_dims}")]
    #[from(ignore)]
    InvalidDimensionCount {
        /// Number of dimensions provided.
        num_dims: usize,
        /// Maximum supported tensor rank.
        max_dims: usize,
    },
    /// Host buffer byte size did not match the required tensor byte size (`BufferSizeMismatch`).
    #[display("Buffer size mismatch: expected {expected_bytes} bytes, got {actual_bytes} bytes")]
    #[from(ignore)]
    BufferSizeMismatch {
        /// Expected byte count.
        expected_bytes: usize,
        /// Actual byte count provided by caller.
        actual_bytes: usize,
    },
    /// Requested compilation phase name is not recognized by the phased compiler (`UnknownCompilationPhase`).
    #[display("Unknown compilation phase '{phase_name}'")]
    #[from(ignore)]
    UnknownCompilationPhase {
        /// Unrecognized compilation phase identifier.
        phase_name: String,
    },
    /// Requested Megascale transport type discriminant is invalid (`InvalidTransportType`).
    #[display("Invalid Megascale transport type discriminant: {transport_type}")]
    #[from(ignore)]
    InvalidTransportType {
        /// Raw transport type integer value.
        transport_type: usize,
    },
    /// Requested debug or telemetry callback identifier is invalid or unregistered (`InvalidCallbackId`).
    #[display("Invalid or unregistered callback ID: {callback_id}")]
    #[from(ignore)]
    InvalidCallbackId {
        /// Raw 64-bit signed callback identifier.
        callback_id: i64,
    },
    /// A `winnow` parser combinator failed while lexing or parsing HLO / `StableHLO` text.
    #[display("{_0}")]
    WinnowParseFailed(#[error(not(source))] WinnowErrorWrapper),
    /// Lexing of a textual HLO or `StableHLO` MLIR token stream failed (`HloLexerError`).
    #[display("HLO lexer error at byte offset {offset} ('{snippet}'): {reason}")]
    #[from(ignore)]
    HloLexerError {
        /// Zero-based byte offset where lexing failed.
        offset: usize,
        /// Source text snippet around the failure offset.
        snippet: String,
        /// Lexer diagnostic explanation.
        reason: String,
    },
    /// Recursive-descent MLIR or XLA HLO parser encountered an unexpected token (`UnexpectedToken`).
    #[display(
        "Unexpected token at line {line}, column {column}: expected {expected}, found '{found}'"
    )]
    #[from(ignore)]
    UnexpectedToken {
        /// Description of expected token or grammar construct.
        expected: String,
        /// Actual token text encountered.
        found: String,
        /// One-based line number of the unexpected token.
        line: usize,
        /// One-based column number of the unexpected token.
        column: usize,
    },
    /// Recursive-descent MLIR or XLA HLO parser reached unexpected end of input (`UnexpectedEof`).
    #[display("Unexpected end of input at line {line}, column {column}: expected {expected}")]
    #[from(ignore)]
    UnexpectedEof {
        /// Description of expected token or grammar construct before EOF.
        expected: String,
        /// One-based line number at EOF.
        line: usize,
        /// One-based column number at EOF.
        column: usize,
    },
    /// Referenced SSA value was not defined in the current or enclosing lexical region (`UndefinedSsaValue`).
    #[display("Undefined SSA value '{name}' referenced at line {line}, column {column}")]
    #[from(ignore)]
    UndefinedSsaValue {
        /// Unresolved SSA identifier (e.g., `%missing`).
        name: String,
        /// One-based line number of the reference.
        line: usize,
        /// One-based column number of the reference.
        column: usize,
    },
    /// Referenced MLIR `#alias` attribute or `!alias` type was not defined (`UndefinedAlias`).
    #[display("Undefined MLIR alias '{alias}' referenced at line {line}, column {column}")]
    #[from(ignore)]
    UndefinedAlias {
        /// Unresolved `#attr` or `!type` alias identifier.
        alias: String,
        /// One-based line number of the reference.
        line: usize,
        /// One-based column number of the reference.
        column: usize,
    },
    /// Dialect operation failed semantic or structural verification (`DialectVerificationError`).
    #[display(
        "Dialect verification error in '{dialect}.{op}' at line {line}, column {column}: {reason}"
    )]
    #[from(ignore)]
    DialectVerificationError {
        /// Dialect namespace (e.g., `"stablehlo"`, `"sdy"`, `"tpu"`).
        dialect: String,
        /// Operation mnemonic (e.g., `"dot_general"`, `"manual_computation"`).
        op: String,
        /// Detailed verification failure reason.
        reason: String,
        /// One-based source line number.
        line: usize,
        /// One-based source column number.
        column: usize,
    },
    /// Shape or arity verification/inference failed for an AST operation (`ShapeInferenceError`).
    #[display("Shape inference error in '{op}' at line {line}, column {column}: {reason}")]
    #[from(ignore)]
    ShapeInferenceError {
        /// Operation name where shape inference or arity checking failed.
        op: String,
        /// Detailed explanation of the shape or arity mismatch.
        reason: String,
        /// One-based source line number.
        line: usize,
        /// One-based source column number.
        column: usize,
    },
    /// Raw instruction opcode byte or integer did not match a valid `TpuOpCode` (`InvalidOpcode`).
    #[display("Invalid TPU instruction opcode: {raw_opcode:#x}")]
    #[from(ignore)]
    InvalidOpcode {
        /// Raw numeric opcode discriminant.
        raw_opcode: u16,
    },
    /// Raw collective reduction operation discriminant did not match `0..=3` (`InvalidReductionOp`).
    #[display("Invalid collective reduction operation discriminant: {raw_op}")]
    #[from(ignore)]
    InvalidReductionOp {
        /// Raw reduction operation integer code.
        raw_op: i32,
    },
    /// JSON serialization or deserialization failed for a protobuf or manifest structure (`JsonSerializationError`).
    #[display("JSON serialization failed for '{target}': {reason}")]
    #[from(ignore)]
    JsonSerializationError {
        /// Name of the target message or structure.
        target: &'static str,
        /// Serialization or deserialization failure reason.
        reason: String,
    },
    /// A `serde_json` operation failed (`JsonSerializationFailed`).
    #[display("{_0}")]
    JsonSerializationFailed(#[error(not(source))] SerdeJsonErrorWrapper),
    /// Embedded `filewrapper_toc` 16-byte RFC 1321 MD5 digest did not match the carved payload (`TocPayloadChecksumMismatch`).
    #[display(
        "FileToc payload MD5 checksum mismatch for '{entry_name}': expected {expected_md5_hex}, got {actual_md5_hex}"
    )]
    #[from(ignore)]
    TocPayloadChecksumMismatch {
        /// Embedded TOC resource name.
        entry_name: String,
        /// Expected 32-character hexadecimal MD5 digest from the 40-byte `FileToc` struct.
        expected_md5_hex: String,
        /// Computed 32-character hexadecimal MD5 digest of the carved payload.
        actual_md5_hex: String,
    },
    /// Upstream MLIR bytecode Section 1 (`kDialect`) or Section 2 (`kAttrType`) grouping header was malformed (`InvalidMlirBytecodeGrouping`).
    #[display(
        "Invalid MLIR bytecode grouping in section {section_id} at offset {offset}: {reason}"
    )]
    #[from(ignore)]
    InvalidMlirBytecodeGrouping {
        /// MLIR bytecode section identifier.
        section_id: u8,
        /// Byte offset within the section payload.
        offset: usize,
        /// Static diagnostic explanation.
        reason: &'static str,
    },
    /// 2D `AlternateMemoryBestFitHeap` spacetime VMEM allocator could not place a non-spillable buffer (`VmemHeapAllocationFailed`).
    #[display(
        "2D VMEM heap allocation failed for slot {slot_index} ({requested_bytes} bytes over PC [{first_pc}..={last_pc}]): {reason}"
    )]
    #[from(ignore)]
    VmemHeapAllocationFailed {
        /// Logical SSA slot index.
        slot_index: usize,
        /// Requested byte size aligned to 256 bytes.
        requested_bytes: u64,
        /// Inclusive start program counter of the live interval.
        first_pc: usize,
        /// Inclusive end program counter of the live interval.
        last_pc: usize,
        /// Static failure description.
        reason: &'static str,
    },
    /// Hardware BAR2 DMA command descriptor ring timed out awaiting MSI-X `eventfd` completion (`HardwareRingTimeout`).
    #[display(
        "Hardware command ring {queue_id} timed out on device {device_id} awaiting completion_seq {completion_seq}"
    )]
    #[from(ignore)]
    HardwareRingTimeout {
        /// Logical device ID.
        device_id: u32,
        /// Hardware ring queue identifier.
        queue_id: u16,
        /// Expected completion sequence number.
        completion_seq: u32,
    },
    /// Physical TPU ASIC `TensorCore` / DMA execution timed out or stalled during hardware dispatch (`HardwareTimeout`).
    #[display(
        "Physical TPU hardware dispatch timed out on device {device_id} after {timeout_ms} ms (pc=0x{pc_csr:x}, run_status=0x{run_status_csr:x}, vwait_sync=0x{vwait_sync_csr:x}): {diagnostic}"
    )]
    #[from(ignore)]
    HardwareTimeout {
        /// Logical device ID.
        device_id: u32,
        /// Configured hardware poll timeout in milliseconds.
        timeout_ms: u64,
        /// Observed `tc0_pc_csr` register value at stall.
        pc_csr: u64,
        /// Observed `tc0_run_status_csr` register value at stall.
        run_status_csr: u64,
        /// Observed `tc0_vwait_sync_flag_state_csr` register value at stall.
        vwait_sync_csr: u64,
        /// Human-readable hardware readiness / sequencer stall diagnostic.
        diagnostic: String,
    },
    /// Requested `.proto` descriptor was not found in `protodesc_cold` or the global pool (`ProtoDescriptorNotFound`).
    #[display("Protobuf descriptor not found: '{proto_name}'")]
    #[from(ignore)]
    ProtoDescriptorNotFound {
        /// Missing `.proto` path or message name.
        proto_name: String,
    },
    /// `MemorySpaceAssignment` (MSA) exceeded the target scratchpad or HBM budget (`MemorySpaceAssignmentOom`).
    #[display(
        "MemorySpaceAssignment OOM in {memory_space}: requested {requested_bytes} bytes, limit is {limit_bytes} bytes"
    )]
    #[from(ignore)]
    MemorySpaceAssignmentOom {
        /// Memory space name (`"vmem"`, `"smem"`, `"cmem"`, `"hbm"`).
        memory_space: &'static str,
        /// Peak live byte requirement.
        requested_bytes: u64,
        /// Configured hardware or flag capacity limit in bytes.
        limit_bytes: u64,
    },
    /// Low-Level Optimizer (`LLO`) modulo scheduling or hazard resolution failed (`LloSchedulingError`).
    #[display("LLO bundle scheduling failed at PC {bundle_pc} (slot {slot_name}): {reason}")]
    #[from(ignore)]
    LloSchedulingError {
        /// VLIW bundle program counter index.
        bundle_pc: u32,
        /// Conflicting VLIW functional unit slot name (`"S0"`, `"V0"`, `"MXU0"`, `"DMA"`).
        slot_name: &'static str,
        /// Detailed hazard or latency diagnostic.
        reason: String,
    },
    /// Generation-specific `TensorCore` VLIW binary codec encode/decode failure (`VliwIsaCodecError`).
    #[display(
        "VLIW ISA codec error for {generation_code} at byte offset {bundle_offset}: {reason}"
    )]
    #[from(ignore)]
    VliwIsaCodecError {
        /// Generation ISA codename (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"gfc"`, `"iwc"`).
        generation_code: &'static str,
        /// Byte offset in the instruction stream.
        bundle_offset: usize,
        /// Codec failure description.
        reason: String,
    },
    /// `SparseCore` / `BarnaCore` instruction codec failure (`SparseCoreCodecError`).
    #[display("SparseCore {core_id} codec error at PC {pc_offset}: {reason}")]
    #[from(ignore)]
    SparseCoreCodecError {
        /// `SparseCore` engine ordinal.
        core_id: u32,
        /// Instruction word or bundle offset.
        pc_offset: u32,
        /// Codec failure description.
        reason: String,
    },
    /// Uncorrectable multi-bit SRAM or HBM ECC hardware fault (`EccUncorrectableFault`).
    #[display(
        "Uncorrectable {memory_class} ECC fault on device {device_id} at {failing_address:#x} (syndrome={syndrome:#x})"
    )]
    #[from(ignore)]
    EccUncorrectableFault {
        /// Logical device ordinal.
        device_id: u32,
        /// Hardware memory class (`"HBM"`, `"VMEM"`, `"SMEM"`, `"IMEM"`, `"CMEM"`).
        memory_class: &'static str,
        /// First failing physical byte address.
        failing_address: u64,
        /// Raw hardware ECC syndrome register value.
        syndrome: u64,
    },
    /// Distributed `CoordinationService` RPC or state-machine failure (`CoordinationServiceError`).
    #[display(
        "CoordinationService {rpc_method} failed on task {task_id} (code={status_code}): {message}"
    )]
    #[from(ignore)]
    CoordinationServiceError {
        /// `CoordinationService` RPC method name.
        rpc_method: &'static str,
        /// Worker task index.
        task_id: i32,
        /// Canonical `tensorflow.error.Code` integer (`1..=16`).
        status_code: i32,
        /// Diagnostic error message.
        message: String,
    },
    /// 2D/3D torus Inter-Chip Interconnect (`ICI`) routing failure (`IciRoutingError`).
    #[display("ICI routing error from chip {src_chip} to chip {dst_chip}: {reason}")]
    #[from(ignore)]
    IciRoutingError {
        /// Source global chip ID.
        src_chip: u32,
        /// Destination global chip ID.
        dst_chip: u32,
        /// Link health or subslice clamp failure reason.
        reason: String,
    },
    /// Structured `MegaScale` DCN multi-slice runtime fault (`MegascaleRuntimeFault`).
    #[display(
        "MegaScale runtime fault on slice {slice_id} task {task_id} (type={error_type}, hang={hang_error_type}): {message}"
    )]
    #[from(ignore)]
    MegascaleRuntimeFault {
        /// Slice ordinal index.
        slice_id: i32,
        /// Worker task ordinal index.
        task_id: i32,
        /// `MegaScaleRuntimeError.error_type` (`1` = Hang, `2` = Unrecoverable, `3` = Cancelled).
        error_type: i32,
        /// `MegaScaleRuntimeError.hang_error_type` (`0` = Unspecified, `1` = Timeout, `2` = `NoProgress`).
        hang_error_type: i32,
        /// Human-readable fault message.
        message: String,
    },
    /// Bare-metal Host Interface Block (`HIB`) / PLL clock-island sequencer handshake failure (`HibSequencerHandshakeFailed`).
    #[display(
        "HIB/PLL sequencer handshake failed on device {device_id} ({generation}, hib_status={hib_status_csr:#x}, pll_lock={pll_lock_csr:#x}): {reason}"
    )]
    #[from(ignore)]
    HibSequencerHandshakeFailed {
        /// Logical or physical device ordinal.
        device_id: u32,
        /// Static TPU generation short name (e.g., `"v4"`, `"v5p"`, `"v6e"`, `"v7x"`).
        generation: &'static str,
        /// Observed BAR0/BAR2 HIB initialization status CSR value.
        hib_status_csr: u64,
        /// Observed BAR0/BAR2 PLL lock status CSR value.
        pll_lock_csr: u64,
        /// Detailed bring-up failure reason.
        reason: String,
    },
    /// Bare-metal `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` power or clock domain stabilization timeout (`ClockIslandUngateTimeout`).
    #[display(
        "Clock island ungate timed out on device {device_id} after {timeout_ms} ms (expected={island_mask:#x}, observed={observed_mask:#x})"
    )]
    #[from(ignore)]
    ClockIslandUngateTimeout {
        /// Logical or physical device ordinal.
        device_id: u32,
        /// Bitmask of clock/power islands requested to ungate.
        island_mask: u64,
        /// Bitmask of clock/power islands observed ready at deadline.
        observed_mask: u64,
        /// Poll deadline in milliseconds.
        timeout_ms: u64,
    },
    /// Physical BAR2/HBM DMA descriptor-ring overflow or poisoned completion fault (`DmaRingSubmissionError`).
    #[display(
        "DMA ring submission error on device {device_id} queue {queue_index} (head={head}, tail={tail}): {reason}"
    )]
    #[from(ignore)]
    DmaRingSubmissionError {
        /// Logical device ordinal.
        device_id: u32,
        /// Hardware DMA queue index.
        queue_index: u32,
        /// Observed ring consumer `HEAD` index.
        head: u64,
        /// Observed ring producer `TAIL` index.
        tail: u64,
        /// Submission failure diagnostic.
        reason: String,
    },
    /// Compiler pattern-matching or DAG fusion legality/verification failure (`PatternFusionError`).
    #[display("Pattern fusion pass '{pass_name}' failed in '{computation_name}': {reason}")]
    #[from(ignore)]
    PatternFusionError {
        /// Static compiler pass name (e.g., `"PrngBitwiseFusionPass"`).
        pass_name: &'static str,
        /// Enclosing HLO or `StableHLO` computation name.
        computation_name: String,
        /// Fusion legality or structural verification diagnostic.
        reason: String,
    },
    /// Host SIMD micro-kernel byte slice length mismatch (`SimdKernelShapeMismatch`).
    #[display(
        "SIMD kernel '{kernel_name}' shape mismatch: expected {expected_bytes} bytes, got {actual_bytes} bytes"
    )]
    #[from(ignore)]
    SimdKernelShapeMismatch {
        /// Static SIMD micro-kernel identifier.
        kernel_name: &'static str,
        /// Required byte length for the tensor slice.
        expected_bytes: usize,
        /// Actual byte length provided to the micro-kernel.
        actual_bytes: usize,
    },
    /// Physical optical Inter-Chip Interconnect (`ICI`) link training, credit starvation, or RDMA fault (`IciOpticalLinkError`).
    #[display(
        "Optical ICI link error on chip {chip_id} port {port_index} (status={link_status_csr:#x}): {reason}"
    )]
    #[from(ignore)]
    IciOpticalLinkError {
        /// Global or local TPU chip ordinal.
        chip_id: u32,
        /// Physical optical ICI port index (`0..5`).
        port_index: u32,
        /// Observed ICI router link status CSR value.
        link_status_csr: u64,
        /// Link training or RDMA failure diagnostic.
        reason: String,
    },
    /// Physical `SparseCore` V2/V3 doorbell, `SPMEM` bounds, or `SyncFlag` dispatch failure (`SparseCoreDispatchFailed`).
    #[display(
        "SparseCore subcore {subcore_id} dispatch failed on device {device_id} (status={status_csr:#x}): {reason}"
    )]
    #[from(ignore)]
    SparseCoreDispatchFailed {
        /// Logical device ordinal.
        device_id: u32,
        /// Physical `SparseCore` subcore index (`0..3`).
        subcore_id: u8,
        /// Observed `SparseCore` status CSR value.
        status_csr: u64,
        /// Dispatch failure diagnostic.
        reason: String,
    },
    /// Hardware performance-counter or analytical schedule autotuner failure (`AutotuneFailure`).
    #[display(
        "Schedule autotuning failed for '{program_name}' ({candidate_count} candidates): {reason}"
    )]
    #[from(ignore)]
    AutotuneFailure {
        /// Compiled HLO / `StableHLO` module name.
        program_name: String,
        /// Number of schedule candidates evaluated before failure.
        candidate_count: usize,
        /// Autotuner failure diagnostic.
        reason: String,
    },
    /// `PJRT_TPU_LIBRARY_PATH` external PJRT plugin `dlopen` / `dlsym` or self-recursion failure (`ExternalPjrtProxyLoadFailed`).
    #[display("{_0}")]
    #[from(ignore)]
    ExternalPjrtProxyLoadFailed(#[error(not(source))] Box<ExternalPjrtProxyLoadDetail>),
    /// `PJRT_Api` (`v0.120` / `v0.119`) or `0.0.55` `TpuRuntimeAbiVersion` (`v168`) / `TpuExecutableAbiVersion` compatibility failure (`AbiVersionMismatch`).
    #[display("{_0}")]
    #[from(ignore)]
    AbiVersionMismatch(#[error(not(source))] Box<AbiVersionMismatchDetail>),
    /// Malformed `MegascaleErrorDigestEvent` protobuf payload during `0.0.55` `libtpu.sdk.debug` callback dispatch (`MegascaleDigestDecodeError`).
    #[display("MegaScale error digest decode failed for callback {callback_id}: {reason}")]
    #[from(ignore)]
    MegascaleDigestDecodeError {
        /// Registered `LibtpuSdk` debug callback identifier.
        callback_id: i64,
        /// Protobuf wire or field validation failure reason.
        reason: String,
    },
    /// `0.0.55` `stepwatch.proto` (`attributed_cause`) / `stepwatch_config.textproto` configuration or threshold validation failure (`StepwatchConfigError`).
    #[display("Stepwatch configuration error on field '{field}': {reason}")]
    #[from(ignore)]
    StepwatchConfigError {
        /// Name of the invalid `Stepwatch` configuration field.
        field: &'static str,
        /// Configuration parse or range failure diagnostic.
        reason: String,
    },
    /// Cross-framework FFI or lowering boundary failure for `JAX`, `TensorFlow`, or `PyTorch` (`TorchTPU`) (`FrameworkInteropError`).
    #[display("Framework interop error in {framework} during {operation}: {reason}")]
    #[from(ignore)]
    FrameworkInteropError {
        /// Target ML framework identifier (`"jax"`, `"tensorflow"`, `"torchtpu"`).
        framework: &'static str,
        /// Framework bridge operation name (e.g., `"TFNPD_InitPlugin"`, `"torch.compile"`, `"dlpack"`).
        operation: &'static str,
        /// Detailed interoperability diagnostic.
        reason: String,
    },
    /// Bare-metal BAR0/HIB firmware trace replay readiness verification mismatch (`FirmwareTraceReplayMismatch`).
    #[display("{_0}")]
    #[from(ignore)]
    FirmwareTraceReplayMismatch(#[error(not(source))] Box<FirmwareTraceReplayMismatchDetail>),
    /// Physical optical ICI `SerDes` PCS/PMA link-training timeout (`OpticalSerdesTrainingTimeout`).
    #[display("{_0}")]
    #[from(ignore)]
    OpticalSerdesTrainingTimeout(#[error(not(source))] Box<OpticalSerdesTrainingDetail>),
    /// `PJRT_LoadedExecutable_Execute` `input_output_alias` buffer donation conflict (`BufferDonationAliasConflict`).
    #[display("{_0}")]
    #[from(ignore)]
    BufferDonationAliasConflict(#[error(not(source))] Box<BufferDonationConflictDetail>),
    /// Grouped-query or Pallas Mosaic `FlashAttention` tiling / VMEM budget error (`FlashAttentionTilingError`).
    #[display("{_0}")]
    #[from(ignore)]
    FlashAttentionTilingError(#[error(not(source))] Box<FlashAttentionTilingDetail>),
    /// Host NUMA CPU affinity / `GemmWorkerPool` topology configuration error (`NumaWorkerTopologyError`).
    #[display("{_0}")]
    #[from(ignore)]
    NumaWorkerTopologyError(#[error(not(source))] Box<NumaWorkerTopologyDetail>),
    /// Fused `SparseCore` embedding lookup / scatter-update index bounds error (`EmbeddingScatterBoundsError`).
    #[display("{_0}")]
    #[from(ignore)]
    EmbeddingScatterBoundsError(#[error(not(source))] Box<EmbeddingScatterBoundsDetail>),
    /// Post-FLR BAR0/HIB management-controller microcode upload or clock-island ungate handshake failure (`PostFlrMicrocodeHandshakeFailed`).
    #[display("{_0}")]
    PostFlrMicrocodeHandshakeFailed(#[error(not(source))] Box<PostFlrMicrocodeHandshakeDetail>),
    /// Multi-channel `2 MiB` hugepage pinning or IOMMU/BAR2 H2D staging failure (`HugepageH2dStagingError`).
    #[display("{_0}")]
    HugepageH2dStagingError(#[error(not(source))] Box<HugepageH2dStagingDetail>),
    /// Bare-metal HBM-to-HBM `AsyncDmaSlot` Inter-Chip Interconnect (`ICI`) ring collective failure (`IciHardwareRingCollectiveError`).
    #[display("{_0}")]
    IciHardwareRingCollectiveError(#[error(not(source))] Box<IciHardwareRingCollectiveDetail>),
    /// Physical `SparseCore` (`SC0..SC3`) COO/CSR sort-and-dedup DMA queue or `SPMEM` budget failure (`SparseCoreCooDmaQueueError`).
    #[display("{_0}")]
    SparseCoreCooDmaQueueError(#[error(not(source))] Box<SparseCoreCooDmaQueueDetail>),
    /// Sharded Megatron-LM tensor-parallel Transformer block fusion validation failure (`MegatronTpFusionError`).
    #[display("{_0}")]
    MegatronTpFusionError(#[error(not(source))] Box<MegatronTpFusionDetail>),
    /// Dynamic shared-library linker export-script or `.dynsym` visibility manifest failure (`SymbolExportManifestError`).
    #[display("{_0}")]
    SymbolExportManifestError(#[error(not(source))] Box<SymbolExportManifestDetail>),
    /// Direct `VFIO_IOMMU_MAP_DMA` or `GASKET_IOCTL_MAP_BUFFER` hugepage BAR2 aperture pinning failure (`VfioBar2P2pPinningError`).
    #[display("{_0}")]
    VfioBar2P2pPinningError(#[error(not(source))] Box<VfioBar2P2pPinningDetail>),
    /// Post-FLR BAR0/HIB firmware microcode blob discovery or authentication failure (`MicrocodeFirmwareDiscoveryError`).
    #[display("{_0}")]
    MicrocodeFirmwareDiscoveryError(#[error(not(source))] Box<MicrocodeFirmwareDiscoveryDetail>),
    /// Autodiff backward (`FlashAttentionGrad`, `MegatronTpBackward`) or fused optimizer pass validation failure (`AutodiffBackwardFusionError`).
    #[display("{_0}")]
    AutodiffBackwardFusionError(#[error(not(source))] Box<AutodiffBackwardFusionDetail>),
    /// Bare-metal `SparseCore` (`SC0..SC3`) COO/CSR sort-and-dedup silicon queue timeout (`SparseCoreSiliconQueueTimeout`).
    #[display("{_0}")]
    SparseCoreSiliconQueueTimeout(#[error(not(source))] Box<SparseCoreSiliconQueueDetail>),
    /// Multi-host optical ICI `SerDes` RDMA pod collective ring or DCN failover error (`OpticalRdmaPodCollectiveError`).
    #[display("{_0}")]
    OpticalRdmaPodCollectiveError(#[error(not(source))] Box<OpticalRdmaPodCollectiveDetail>),
    /// BAR0 hardware performance-monitoring unit (`PMU`) sampling or `XSpace` counter streaming failure (`HardwarePmuTelemetryError`).
    #[display("{_0}")]
    HardwarePmuTelemetryError(#[error(not(source))] Box<HardwarePmuTelemetryDetail>),
    /// Signed bare-metal BAR0/HIB management-controller microcode authentication or `PXC_CSRS` clock-ungating failure (`AuthenticatedHibFirmwareError`).
    #[display("{_0}")]
    AuthenticatedHibFirmwareError(#[error(not(source))] Box<AuthenticatedHibFirmwareDetail>),
    /// Linux `XFEATURE_XTILEDATA` permission or `LDTILECFG` Intel `AMX` matrix tile configuration failure (`AmxTileConfigurationError`).
    #[display("{_0}")]
    AmxTileConfigurationError(#[error(not(source))] Box<AmxTileConfigurationDetail>),
    /// Zero-copy `VFIO_DEVICE_FEATURE_DMA_BUF` / `GASKET_IOCTL_MAP_DMABUF` / `io_uring` NVMe-or-NIC-to-BAR2 peer-to-peer DMA failure (`P2pDmaBufTransferError`).
    #[display("{_0}")]
    P2pDmaBufTransferError(#[error(not(source))] Box<P2pDmaBufTransferDetail>),
    /// Malformed or truncated MLIR bytecode `dense_resource<...>` / zero-copy constant slab borrow (`MlirDenseResourceBorrowError`).
    #[display("{_0}")]
    MlirDenseResourceBorrowError(#[error(not(source))] Box<MlirDenseResourceBorrowDetail>),
    /// Asynchronous `TC0`/`TC1` <-> `SC0..SC3` `SPMEM` scratchpad DMA overlap bounds or `SyncFlag` violation (`SparseCoreSpmemOverlapError`).
    #[display("{_0}")]
    SparseCoreSpmemOverlapError(#[error(not(source))] Box<SparseCoreSpmemOverlapDetail>),
    /// Multi-host Optical Circuit Switch (`OCS`) 3D twisted-torus topology reconfiguration or `SerDes` RDMA pod error (`OpticalOcsTopologyReconfigError`).
    #[display("{_0}")]
    OpticalOcsTopologyReconfigError(#[error(not(source))] Box<OpticalOcsTopologyReconfigDetail>),
    /// Custom Pallas Mosaic VPU subnormal / denormal-flush (`FTZ`/`DAZ`) ULP characterization mismatch (`VpuSubnormalCharacterizationError`).
    #[display("{_0}")]
    VpuSubnormalCharacterizationError(
        #[error(not(source))] Box<VpuSubnormalCharacterizationDetail>,
    ),
    /// Bare-metal BAR0 `PMU` ring watermark overflow or PLL clock-ratio calibration error (`PmuSiliconRingCalibrationError`).
    #[display("{_0}")]
    PmuSiliconRingCalibrationError(#[error(not(source))] Box<PmuSiliconRingCalibrationDetail>),
    /// Bare-metal BAR0 HIB command-queue MSI-X completion interrupt or `MXU0..3` doorbell fault (`HibCommandRingInterruptError`).
    #[display("{_0}")]
    HibCommandRingInterruptError(#[error(not(source))] Box<HibCommandRingInterruptDetail>),
    /// Linux `>= 6.2` `PCIe` switch `ACS` capability or `NVMe` CMB peer-to-BAR2 P2PDMA topology error (`PcieAcsP2pTopologyError`).
    #[display("{_0}")]
    PcieAcsP2pTopologyError(#[error(not(source))] Box<PcieAcsP2pTopologyDetail>),
    /// Malformed, misaligned, or truncated `.safetensors` / `Orbax` zero-copy P2P checkpoint shard (`SafetensorsCheckpointFormatError`).
    #[display("{_0}")]
    SafetensorsCheckpointFormatError(#[error(not(source))] Box<SafetensorsCheckpointFormatDetail>),
    /// Parallel streaming MLIR `dense_resource` / hex parameter slab ingestion or `Blake3` subtree hash failure (`StreamingMlirParameterIngestError`).
    #[display("{_0}")]
    StreamingMlirParameterIngestError(
        #[error(not(source))] Box<StreamingMlirParameterIngestDetail>,
    ),
    /// Fused whole-step `(forward + backward + AllReduce + AdamW)` buffer-donation alias or master-weight shape conflict (`WholeStepTrainingDonationError`).
    #[display("{_0}")]
    WholeStepTrainingDonationError(#[error(not(source))] Box<WholeStepTrainingDonationDetail>),
    /// Ungated physical `SparseCore` (`SC0..SC3`) V2/V3 BAR0 hardware descriptor-ring doorbell fault (`SparseCoreHardwareDoorbellError`).
    #[display("{_0}")]
    SparseCoreHardwareDoorbellError(#[error(not(source))] Box<SparseCoreHardwareDoorbellDetail>),
    /// `TPU7x` (`Ironwood`) block-scaled `FP4` (`F4E2M1FN`) or microscaling `MXFP8` (`F8E8M0FNU`) scale alignment error (`IronwoodMxBlockScaleError`).
    #[display("{_0}")]
    IronwoodMxBlockScaleError(#[error(not(source))] Box<IronwoodMxBlockScaleDetail>),
    /// Cross-host IEEE-1588 PTP / Optical `OCS` BAR0 `PMU` `XSpace` clock-domain skew budget exceeded (`MultiSlicePtpClockSyncError`).
    #[display("{_0}")]
    MultiSlicePtpClockSyncError(#[error(not(source))] Box<MultiSlicePtpClockSyncDetail>),
    /// Pre-ungated `VFIO` container lease handoff or bare-metal `PXC_CSRS` clock-island verification failure (`PreUngatedSiliconLeaseError`).
    #[display("{_0}")]
    PreUngatedSiliconLeaseError(#[error(not(source))] Box<PreUngatedSiliconLeaseDetail>),
    /// `ibv_reg_dmabuf_mr` RDMA NIC-to-BAR2 `dma-buf` peer memory-region registration failure (`RdmaNicDmaBufRegistrationError`).
    #[display("{_0}")]
    RdmaNicDmaBufRegistrationError(#[error(not(source))] Box<RdmaNicDmaBufRegistrationDetail>),
    /// Malformed, misaligned, or truncated `Orbax` (`OCDBT` / Zarr v3) zero-copy P2P checkpoint shard (`OrbaxOcdbtCheckpointFormatError`).
    #[display("{_0}")]
    OrbaxOcdbtCheckpointFormatError(#[error(not(source))] Box<OrbaxOcdbtCheckpointFormatDetail>),
    /// Fused streaming skinny-`M` or rank-`B` outer-product-into-`AdamW` backward tile validation failure (`FusedBackwardAdamWTileError`).
    #[display("{_0}")]
    FusedBackwardAdamWTileError(#[error(not(source))] Box<FusedBackwardAdamWTileDetail>),
    /// Ungated physical `SC0..SC3 <-> TC0/TC1` `TcScOverlapSemaphorePair` asynchronous overlap sync error (`SparseCoreAsyncOverlapSyncError`).
    #[display("{_0}")]
    SparseCoreAsyncOverlapSyncError(#[error(not(source))] Box<SparseCoreAsyncOverlapSyncDetail>),
    /// Multi-host (`16`–`256+` chip) optical `OCS` / `MegaScale` DCN pod collective rendezvous error (`MultiHostPodCollectiveRendezvousError`).
    #[display("{_0}")]
    MultiHostPodCollectiveRendezvousError(
        #[error(not(source))] Box<MultiHostPodCollectiveRendezvousDetail>,
    ),
    /// Physical `TPU7x` (`Ironwood`) `FP4` (`F4E2M1FN`) / `MXFP8` (`F8E8M0FNU`) silicon differential parity failure (`IronwoodHardwareSiliconParityError`).
    #[display("{_0}")]
    IronwoodHardwareSiliconParityError(
        #[error(not(source))] Box<IronwoodHardwareSiliconParityDetail>,
    ),
    /// Distributed multi-host PTP/`OCS` BAR0 `PMU` `tensorflow.profiler.XSpace` timeline merge error (`MultiHostXSpaceMergeError`).
    #[display("{_0}")]
    MultiHostXSpaceMergeError(#[error(not(source))] Box<MultiHostXSpaceMergeDetail>),
    /// Real Linux `/dev/vfio/vfio`, `/dev/vfio/<group>`, `iommufd`, or `VFIO_GROUP_GET_DEVICE_FD` attachment failure (`VfioContainerAttachError`).
    #[display("{_0}")]
    VfioContainerAttachError(#[error(not(source))] Box<VfioContainerAttachDetail>),
    /// Real Linux `VFIO_DEVICE_GET_REGION_INFO`, `PCI_COMMAND_MASTER`, or BAR0/BAR2/BAR4 `mmap` failure (`VfioRegionMapError`).
    #[display("{_0}")]
    VfioRegionMapError(#[error(not(source))] Box<VfioRegionMapDetail>),
    /// Physical BAR0/BAR2 Host Interface Block (`HIB`), PLL lock, clock/power-island un-gating, or GCSR reset handshake error (`PhysicalHibBringUpError`).
    #[display("{_0}")]
    PhysicalHibBringUpError(#[error(not(source))] Box<PhysicalHibBringUpDetail>),
    /// Physical HIB / `TensorCore` HBM DMA descriptor ring timeout, IOVA fault, or alignment error (`PhysicalHbmDmaEngineError`).
    #[display("{_0}")]
    PhysicalHbmDmaEngineError(#[error(not(source))] Box<PhysicalHbmDmaEngineDetail>),
    /// Authentic `DeepSea` (`asic_sw.deepsea.*.isa.*`) hardware machine-word bitfield encoding or hazard error (`DeepseaHardwareIsaEncodeError`).
    #[display("{_0}")]
    DeepseaHardwareIsaEncodeError(#[error(not(source))] Box<DeepseaHardwareIsaEncodeDetail>),
    /// `TpuCoreProgramProto` `CODE`/`DATA`/`NOBITS` segment overlap, HBM relocation overflow, or runtime ABI mismatch (`ExecutableRelocationSegmentError`).
    #[display("{_0}")]
    ExecutableRelocationSegmentError(#[error(not(source))] Box<ExecutableRelocationSegmentDetail>),
    /// Runtime physical `TensorCore` / `SparseCore` program trap, `SyncFlag` overflow, HBM ECC fault, or coroner latch (`HardwareAsicTrapError`).
    #[display("{_0}")]
    HardwareAsicTrapError(#[error(not(source))] Box<HardwareAsicTrapDetail>),
    /// Physical optical Inter-Chip Interconnect (`ICI`) `SerDes` PCS/PMA unlock, CRC/FEC fault, or remote `SyncFlag` RDMA failure (`PhysicalIciFabricError`).
    #[display("{_0}")]
    PhysicalIciFabricError(#[error(not(source))] Box<PhysicalIciFabricDetail>),
    /// Emulated TPU per-device HBM capacity quota exceeded (`--xla_tpu_emulated_hbm_limit_mib`) (`EmulatedHbmQuotaExceededError`).
    #[display("{_0}")]
    EmulatedHbmQuotaExceededError(#[error(not(source))] Box<EmulatedHbmQuotaExceededDetail>),
    /// Invalid single-host virtual SPMD mesh sub-team thread budget (`--xla_tpu_virtual_chip_threads`) (`VirtualMeshThreadBudgetError`).
    #[display("{_0}")]
    VirtualMeshThreadBudgetError(#[error(not(source))] Box<VirtualMeshThreadBudgetDetail>),
    /// Out-of-range Pallas Ragged Paged KV-Cache `block_tables` physical page index (`PagedKvCacheBlockTableError`).
    #[display("{_0}")]
    PagedKvCacheBlockTableError(#[error(not(source))] Box<PagedKvCacheBlockTableDetail>),
    /// Vendor-signed bare-metal HIB microcode attach or `SCM_RIGHTS` VFIO lease graduation failure (`AuthenticatedHibMicrocodeGraduationError`).
    #[display("{_0}")]
    AuthenticatedHibMicrocodeGraduationError(
        #[error(not(source))] Box<AuthenticatedHibMicrocodeGraduationDetail>,
    ),
    /// Host OS `XCR0` / `ARCH_REQ_XCOMP_PERM` SIMD matrix tile permission activation failure (`HostSimdPermissionActivationError`).
    #[display("{_0}")]
    HostSimdPermissionActivationError(
        #[error(not(source))] Box<HostSimdPermissionActivationDetail>,
    ),
    /// Bare-metal Linux `>= 6.2` `PCIe` Gen4/Gen5 x16 switch P2PDMA / `ibv_reg_dmabuf_mr` error (`BareMetalPcieSwitchP2pError`).
    #[display("{_0}")]
    BareMetalPcieSwitchP2pError(#[error(not(source))] Box<BareMetalPcieSwitchP2pDetail>),
    /// Device-resident physical-HBM whole-step LLM training schedule capacity violation (`DeviceResidentWholeStepScheduleError`).
    #[display("{_0}")]
    DeviceResidentWholeStepScheduleError(
        #[error(not(source))] Box<DeviceResidentWholeStepScheduleDetail>,
    ),
    /// Physical-HBM indexed `SparseCore` scatter-gather DMA ring or `SC0..SC3` doorbell fault (`IndexedSparseCoreSgDmaError`).
    #[display("{_0}")]
    IndexedSparseCoreSgDmaError(#[error(not(source))] Box<IndexedSparseCoreSgDmaDetail>),
    /// Multi-rack (`64`–`8,960`-chip) 3D twisted-torus optical OCS + `MegaScale` DCN routing error (`HierarchicalMultiRackOcsRoutingError`).
    #[display("{_0}")]
    HierarchicalMultiRackOcsRoutingError(
        #[error(not(source))] Box<HierarchicalMultiRackOcsRoutingDetail>,
    ),
    /// Pipelined `256 MiB`–`1 GiB` multi-chunk optical ring collective staging error (`PipelinedLargeCollectiveChunkError`).
    #[display("{_0}")]
    PipelinedLargeCollectiveChunkError(
        #[error(not(source))] Box<PipelinedLargeCollectiveChunkDetail>,
    ),
    /// Physical `TPU7x` (`Ironwood`, `PCIe 0x1ae0:0x0076`) silicon bring-up or MX VLIW error (`IronwoodPhysicalSiliconBringUpError`).
    #[display("{_0}")]
    IronwoodPhysicalSiliconBringUpError(
        #[error(not(source))] Box<IronwoodPhysicalSiliconBringUpDetail>,
    ),
    /// Multi-rack Linux `/dev/ptp*` PHC + Optical OCS `XSpace` timeline correlation error (`MultiRackPtpXSpaceMergeError`).
    #[display("{_0}")]
    MultiRackPtpXSpaceMergeError(#[error(not(source))] Box<MultiRackPtpXSpaceMergeDetail>),
    /// Misaligned or use-after-donation zero-copy host-pointer aliasing violation (`ZeroCopyDonatedHostAliasError`).
    #[display("{_0}")]
    ZeroCopyDonatedHostAliasError(#[error(not(source))] Box<ZeroCopyDonatedHostAliasDetail>),
    /// `WebGPU` / `wgpu` adapter discovery failure (`WebGpuAdapterUnavailable`).
    #[display("{_0}")]
    WebGpuAdapterUnavailable(#[error(not(source))] Box<WebGpuAdapterUnavailableDetail>),
    /// `WebGPU` / `wgpu` device buffer, pipeline, or queue execution error (`WebGpuDeviceExecutionError`).
    #[display("{_0}")]
    WebGpuDeviceExecutionError(#[error(not(source))] Box<WebGpuDeviceExecutionDetail>),
    /// `CompiledProgram` to `WGSL` compute shader lowering error (`WgslShaderLoweringError`).
    #[display("{_0}")]
    WgslShaderLoweringError(#[error(not(source))] Box<WgslShaderLoweringDetail>),
    /// In-WGSL raw `DeepSea` VLIW / `SparseCore` bitstream VM execution trap (`WgslVliwBitstreamTrap`).
    #[display("{_0}")]
    WgslVliwBitstreamTrap(#[error(not(source))] Box<WgslVliwBitstreamTrapDetail>),
    /// Unsupported `WebAssembly` runtime or sandbox capability (`WasmRuntimeUnsupported`).
    #[display("{_0}")]
    WasmRuntimeUnsupported(#[error(not(source))] Box<WasmRuntimeUnsupportedDetail>),
    /// Physical Cloud TPU `TensorCore`/`MXU` compute unavailable under strict hardware mode (`RealHardwareComputeUnavailable`).
    #[display("{_0}")]
    #[from(ignore)]
    RealHardwareComputeUnavailable(#[error(not(source))] Box<RealHardwareComputeUnavailableDetail>),
    /// Malformed or mismatched `dot_general` batching/contracting dimension contract (`DotGeneralDimensionContractMismatch`).
    #[display("{_0}")]
    #[from(ignore)]
    DotGeneralDimensionContractMismatch(
        #[error(not(source))] Box<DotGeneralDimensionContractDetail>,
    ),
    /// Live Cloud TPU 6-proof anti-emulation verification gate failure (`SiliconAntiEmulationGateFailed`).
    #[display("{_0}")]
    #[from(ignore)]
    SiliconAntiEmulationGateFailed(#[error(not(source))] Box<SiliconAntiEmulationGateDetail>),
    /// Invalid or out-of-bounds `0.0.55` `xla.StridedGatherProto` host-buffer gather plan (`StridedGatherPlanInvalid`).
    #[display("{_0}")]
    #[from(ignore)]
    StridedGatherPlanInvalid(#[error(not(source))] Box<StridedGatherErrorDetail>),
    /// Unsupported Pallas Mosaic `tpu` dialect container serialization version (`MosaicDialectVersionUnsupported`).
    #[display("{_0}")]
    #[from(ignore)]
    MosaicDialectVersionUnsupported(#[error(not(source))] Box<MosaicDialectVersionDetail>),
    /// `0.0.55` `LinkerFixupOptions` relocatable HLO metadata rewrite failure (`RelocatableLinkerFixupFailed`).
    #[display("{_0}")]
    #[from(ignore)]
    RelocatableLinkerFixupFailed(#[error(not(source))] Box<RelocatableLinkerFixupDetail>),
    /// SR-IOV VF `FirmwareQueue::Open` / `ChangeQueueStatusWithTimeout` state transition failure (`VfFirmwareQueueOpenError`).
    #[display("{_0}")]
    #[from(ignore)]
    VfFirmwareQueueOpenError(#[error(not(source))] Box<VfFirmwareQueueOpenDetail>),
    /// Non-OK completion status or timeout on an `asic_fw::deepsea::queue` command (`VfFirmwareCommandFailed`).
    #[display("{_0}")]
    #[from(ignore)]
    VfFirmwareCommandFailed(#[error(not(source))] Box<VfFirmwareCommandDetail>),
    /// Failure staging `ReservedSmem`, loading `continuation_bootloader`, or starting a sequencer core (`ContinuationBootloaderLaunchError`).
    #[display("{_0}")]
    #[from(ignore)]
    ContinuationBootloaderLaunchError(#[error(not(source))] Box<ContinuationBootloaderDetail>),
    /// Failure enqueuing or completing a `ContinuationDescriptor` on `ContinuationQueue` (`ContinuationQueueDispatchError`).
    #[display("{_0}")]
    #[from(ignore)]
    ContinuationQueueDispatchError(#[error(not(source))] Box<ContinuationQueueDispatchDetail>),
    /// `v4` (`Pufferfish`) BAR2 `UHI` `HostQueue` / `UhiSyncFlag` / `RunProgramFromHaltedState` fault (`UhiSynchronousDriverError`).
    #[display("{_0}")]
    #[from(ignore)]
    UhiSynchronousDriverError(#[error(not(source))] Box<UhiSynchronousDriverDetail>),
}
/// Compile-time size guard ensuring `LibTpuError` remains compact (`<= 96` bytes) under
/// `variant_size_differences = "deny"` for zero-allocation `Ok` paths.
const _: () = assert!(size_of::<LibTpuError>() <= 96);

/// Alias for `Result<T, LibTpuError>` used throughout `libtpu-rs`.
pub type LibTpuResult<T> = Result<T, LibTpuError>;

/// Unit test suite for [`LibTpuError`], status codes, and protobuf wire round-trips.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
