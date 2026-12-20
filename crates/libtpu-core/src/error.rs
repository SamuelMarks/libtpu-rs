//! Unified error types and status codes for `libtpu-rs`.
//!
//! This module defines the single workspace-wide error enumeration [`LibTpuError`]
//! powered by `derive_more`, along with strongly-typed PJRT, Abseil, and `LibtpuSdk`
//! status codes ([`PjrtErrorCode`], [`AbseilStatusCode`], and [`LibtpuSdkErrorCode`]).

use derive_more::{Display, Error, From};
use num_enum::{FromPrimitive, IntoPrimitive};

/// Standard PJRT and Abseil status error codes matching `PJRT_Error_Code` and `TpuStatus`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, FromPrimitive, IntoPrimitive)]
pub enum PjrtErrorCode {
    /// Operation completed successfully (`0`).
    #[display("OK")]
    Ok = 0,
    /// The operation was cancelled (`1`).
    #[display("CANCELLED")]
    Cancelled = 1,
    /// Unknown error (`2`).
    #[display("UNKNOWN")]
    #[num_enum(default)]
    Unknown = 2,
    /// Client specified an invalid argument (`3`).
    #[display("INVALID_ARGUMENT")]
    InvalidArgument = 3,
    /// Deadline expired before operation could complete (`4`).
    #[display("DEADLINE_EXCEEDED")]
    DeadlineExceeded = 4,
    /// Some requested entity (e.g., device or memory space) was not found (`5`).
    #[display("NOT_FOUND")]
    NotFound = 5,
    /// Some entity that we attempted to create already exists (`6`).
    #[display("ALREADY_EXISTS")]
    AlreadyExists = 6,
    /// The caller does not have permission to execute the specified operation (`7`).
    #[display("PERMISSION_DENIED")]
    PermissionDenied = 7,
    /// Some resource has been exhausted, such as HBM device memory (`8`).
    #[display("RESOURCE_EXHAUSTED")]
    ResourceExhausted = 8,
    /// Operation was rejected because the system is not in a required state (`9`).
    #[display("FAILED_PRECONDITION")]
    FailedPrecondition = 9,
    /// The operation was aborted (`10`).
    #[display("ABORTED")]
    Aborted = 10,
    /// Operation was attempted past the valid range (`11`).
    #[display("OUT_OF_RANGE")]
    OutOfRange = 11,
    /// Operation is not implemented or not supported (`12`).
    #[display("UNIMPLEMENTED")]
    Unimplemented = 12,
    /// Internal invariant violation (`13`).
    #[display("INTERNAL")]
    Internal = 13,
    /// The service or hardware device is currently unavailable (`14`).
    #[display("UNAVAILABLE")]
    Unavailable = 14,
    /// Unrecoverable data loss or corruption (`15`).
    #[display("DATA_LOSS")]
    DataLoss = 15,
    /// The request does not have valid authentication credentials (`16`).
    #[display("UNAUTHENTICATED")]
    Unauthenticated = 16,
}

impl PjrtErrorCode {
    /// Converts a raw integer code into a strongly-typed [`PjrtErrorCode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - The raw 32-bit signed integer status code from C FFI.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Ok,
            1 => Self::Cancelled,
            3 => Self::InvalidArgument,
            4 => Self::DeadlineExceeded,
            5 => Self::NotFound,
            6 => Self::AlreadyExists,
            7 => Self::PermissionDenied,
            8 => Self::ResourceExhausted,
            9 => Self::FailedPrecondition,
            10 => Self::Aborted,
            11 => Self::OutOfRange,
            12 => Self::Unimplemented,
            13 => Self::Internal,
            14 => Self::Unavailable,
            15 => Self::DataLoss,
            16 => Self::Unauthenticated,
            _ => Self::Unknown,
        }
    }

    /// Returns the raw 32-bit signed integer representation of this [`PjrtErrorCode`].
    #[must_use]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }
}

/// Abseil status code type alias (`absl::StatusCode`), matching `PjrtErrorCode` integer discriminants.
pub type AbseilStatusCode = PjrtErrorCode;

/// Strongly-typed `LibtpuSdk` status code returned by `LibtpuSdk_Error_GetCode`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display, FromPrimitive, IntoPrimitive)]
pub enum LibtpuSdkErrorCode {
    /// Operation succeeded (`0`).
    #[display("SDK_OK")]
    Ok = 0,
    /// Invalid argument passed to SDK function (`3`).
    #[display("SDK_INVALID_ARGUMENT")]
    InvalidArgument = 3,
    /// Requested telemetry metric or callback ID was not found (`5`).
    #[display("SDK_NOT_FOUND")]
    NotFound = 5,
    /// SDK operation failed precondition (`9`).
    #[display("SDK_FAILED_PRECONDITION")]
    FailedPrecondition = 9,
    /// Internal SDK or telemetry error (`13`).
    #[display("SDK_INTERNAL")]
    #[num_enum(default)]
    Internal = 13,
    /// Hardware telemetry service is unavailable (`14`).
    #[display("SDK_UNAVAILABLE")]
    Unavailable = 14,
}

impl LibtpuSdkErrorCode {
    /// Converts a [`PjrtErrorCode`] into the corresponding [`LibtpuSdkErrorCode`].
    ///
    /// # Arguments
    ///
    /// * `code` - The [`PjrtErrorCode`] to convert.
    #[must_use]
    pub const fn from_pjrt_code(code: PjrtErrorCode) -> Self {
        match code {
            PjrtErrorCode::Ok => Self::Ok,
            PjrtErrorCode::InvalidArgument | PjrtErrorCode::OutOfRange => Self::InvalidArgument,
            PjrtErrorCode::NotFound => Self::NotFound,
            PjrtErrorCode::FailedPrecondition | PjrtErrorCode::AlreadyExists => {
                Self::FailedPrecondition
            }
            PjrtErrorCode::Unavailable => Self::Unavailable,
            _ => Self::Internal,
        }
    }

    /// Returns the raw 32-bit integer discriminant for `LibtpuSdk_Error_GetCode`.
    #[must_use]
    pub const fn as_raw(self) -> i32 {
        self as i32
    }
}

/// Type alias for [`LibtpuSdkErrorCode`] (`SdkStatusCode`).
pub type SdkStatusCode = LibtpuSdkErrorCode;

/// Type alias for [`LibtpuSdkErrorCode`] (`SdkErrorCode`).
pub type SdkErrorCode = LibtpuSdkErrorCode;

/// Wrapper struct for UTF-8 conversion errors to enable automatic `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("UTF-8 conversion failed: {_0}")]
pub struct Utf8ErrorWrapper(#[error(not(source))] pub std::str::Utf8Error);

/// Wrapper struct for `prost` protobuf wire decode errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("Prost decode error: {_0}")]
pub struct ProstDecodeErrorWrapper(#[error(not(source))] pub prost::DecodeError);

/// Wrapper struct for `prost` protobuf wire encode errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("Prost encode error: {_0}")]
pub struct ProstEncodeErrorWrapper(#[error(not(source))] pub prost::EncodeError);

/// Wrapper struct for `prost_reflect::DescriptorError` reflection errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("Prost reflect descriptor error: {_0}")]
pub struct ProstReflectErrorWrapper(#[error(not(source))] pub String);

impl From<prost_reflect::DescriptorError> for ProstReflectErrorWrapper {
    fn from(err: prost_reflect::DescriptorError) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `goblin` binary object parsing errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("Goblin binary parse error: {_0}")]
pub struct GoblinErrorWrapper(#[error(not(source))] pub String);

impl From<goblin::error::Error> for GoblinErrorWrapper {
    fn from(err: goblin::error::Error) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `lexopt` CLI flag parsing errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("CLI flag parse error: {_0}")]
pub struct LexoptErrorWrapper(#[error(not(source))] pub String);

impl From<lexopt::Error> for LexoptErrorWrapper {
    fn from(err: lexopt::Error) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `object::read::Error` binary parsing errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("Object binary parse error: {_0}")]
pub struct ObjectErrorWrapper(#[error(not(source))] pub String);

impl From<object::read::Error> for ObjectErrorWrapper {
    fn from(err: object::read::Error) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `gimli::Error` DWARF `.eh_frame` parsing errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("Gimli DWARF parse error: {_0}")]
pub struct GimliErrorWrapper(#[error(not(source))] pub gimli::Error);

/// Wrapper struct for `cpp_demangle::error::Error` C++ symbol demangling errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error, From)]
#[display("C++ symbol demangle error: {_0}")]
pub struct CppDemangleErrorWrapper(#[error(not(source))] pub cpp_demangle::error::Error);

/// Wrapper struct for `std::io::Error` I/O errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("I/O error (errno={errno:?}): {message}")]
pub struct IoErrorWrapper {
    /// Optional OS error code (`errno`).
    pub errno: Option<i32>,
    /// Human-readable I/O error message.
    pub message: String,
}

impl From<std::io::Error> for IoErrorWrapper {
    fn from(err: std::io::Error) -> Self {
        Self {
            errno: err.raw_os_error(),
            message: err.to_string(),
        }
    }
}

/// Wrapper struct for `winnow::error::ContextError` combinator parse errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("Winnow parser error: {_0}")]
pub struct WinnowErrorWrapper(#[error(not(source))] pub String);

impl From<winnow::error::ContextError> for WinnowErrorWrapper {
    fn from(err: winnow::error::ContextError) -> Self {
        Self(err.to_string())
    }
}

/// Wrapper struct for `serde_json::Error` JSON serialization/deserialization errors to enable `From` conversion into [`LibTpuError`].
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("JSON serialization error: {_0}")]
pub struct SerdeJsonErrorWrapper(#[error(not(source))] pub String);

impl From<serde_json::Error> for SerdeJsonErrorWrapper {
    fn from(err: serde_json::Error) -> Self {
        Self(err.to_string())
    }
}

/// Boxed diagnostic payload for [`LibTpuError::ExternalPjrtProxyLoadFailed`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "External PJRT proxy load failed for '{library_path}' (symbol '{symbol_name}'): {reason}"
)]
pub struct ExternalPjrtProxyLoadDetail {
    /// Filesystem path taken from `PJRT_TPU_LIBRARY_PATH`.
    pub library_path: String,
    /// Dynamic symbol queried during `dlopen` / `dlsym` resolution (e.g., `"GetPjrtApi"`).
    pub symbol_name: &'static str,
    /// Failure diagnostic (missing library, missing symbol, null return, or self-loop guard).
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::AbiVersionMismatch`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "ABI version mismatch in {component}: expected {expected_version}, observed {observed_version} ({reason})"
)]
pub struct AbiVersionMismatchDetail {
    /// ABI subsystem name (e.g., `"PJRT_Api"`, `"TpuRuntimeAbiVersion"`, `"TpuExecutableAbiVersion"`).
    pub component: &'static str,
    /// Expected version identifier (e.g., `"0.119"`, `"0.0.54"`).
    pub expected_version: String,
    /// Observed version identifier supplied by caller or serialized artifact.
    pub observed_version: String,
    /// Detailed compatibility failure explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::FirmwareTraceReplayMismatch`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Firmware trace replay mismatch on device {device_id} ({generation}) at step {step_index} (MMIO {mmio_offset:#010x}): expected mask {expected_mask:#018x}, observed {observed_value:#018x} ({reason})"
)]
pub struct FirmwareTraceReplayMismatchDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Zero-based bring-up trace step index where verification diverged.
    pub step_index: u32,
    /// BAR0/BAR2 MMIO byte offset accessed at `step_index`.
    pub mmio_offset: u64,
    /// Expected status bitmask for the readiness predicate.
    pub expected_mask: u64,
    /// Actual 64-bit register value read from MMIO.
    pub observed_value: u64,
    /// Human-readable bring-up divergence explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::OpticalSerdesTrainingTimeout`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Optical ICI SerDes link training timed out after {timeout_ms} ms on chip {chip_id} port {port_id} (PCS CSR {pcs_status_csr:#018x}, uncorrectable FEC={fec_uncorrectable_count})"
)]
pub struct OpticalSerdesTrainingDetail {
    /// Physical global chip identifier.
    pub chip_id: u32,
    /// Physical ICI torus port index (`0..6`).
    pub port_id: u8,
    /// Last polled BAR0 PCS/PMA status CSR word.
    pub pcs_status_csr: u64,
    /// Observed uncorrectable FEC symbol error counter during link training.
    pub fec_uncorrectable_count: u32,
    /// Training deadline in milliseconds.
    pub timeout_ms: u64,
}

/// Boxed diagnostic payload for [`LibTpuError::BufferDonationAliasConflict`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Buffer donation alias conflict in '{executable_name}' (param {input_parameter_index} -> output {output_index}): {reason}"
)]
pub struct BufferDonationConflictDetail {
    /// Name of the compiled PJRT executable requesting buffer donation.
    pub executable_name: String,
    /// Zero-based input parameter slot index marked for donation.
    pub input_parameter_index: usize,
    /// Zero-based output buffer slot index aliased to `input_parameter_index`.
    pub output_index: usize,
    /// Explanation of why zero-copy in-place donation could not proceed.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::FlashAttentionTilingError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "FlashAttention tiling failed in '{computation_name}' (q_heads={num_q_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}): {reason}"
)]
pub struct FlashAttentionTilingDetail {
    /// Name of the MLIR / HLO function or Pallas Mosaic kernel.
    pub computation_name: String,
    /// Number of query attention heads (`H_q`).
    pub num_q_heads: usize,
    /// Number of key/value attention heads (`H_kv`).
    pub num_kv_heads: usize,
    /// Per-head embedding feature width (`D`).
    pub head_dim: usize,
    /// Detailed tiling or VMEM scratchpad budget failure message.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::NumaWorkerTopologyError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "NUMA worker topology error on node {numa_node} (requested_workers={requested_workers}, cpulist='{cpulist_raw}'): {reason}"
)]
pub struct NumaWorkerTopologyDetail {
    /// Target Linux `sysfs` NUMA node identifier (`-1` when unspecified).
    pub numa_node: i32,
    /// Requested host worker thread count.
    pub requested_workers: usize,
    /// Raw `local_cpulist` / `cpulist` string inspected.
    pub cpulist_raw: String,
    /// Detailed topology parse or range diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::EmbeddingScatterBoundsError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Embedding scatter index {offending_index} out of bounds for table [{table_rows}, {feature_width}]: {reason}"
)]
pub struct EmbeddingScatterBoundsDetail {
    /// Total vocabulary row count of the target embedding table.
    pub table_rows: usize,
    /// Embedding vector dimension per row.
    pub feature_width: usize,
    /// Out-of-bounds or invalid row index encountered.
    pub offending_index: i64,
    /// Detailed scatter validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Post-FLR microcode handshake failed on device {device_id} ({generation}, flr={flr_state}, hib_fw={hib_fw_status_csr:#018x}, pxc_gate={pxc_clock_gate_csr:#018x}, digest={expected_digest_hex}): {reason}"
)]
pub struct PostFlrMicrocodeHandshakeDetail {
    /// Logical or physical TPU device ordinal.
    pub device_id: u32,
    /// Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Observed post-open / VFIO FLR reset classification string.
    pub flr_state: &'static str,
    /// Observed BAR0 HIB management-controller firmware status CSR word.
    pub hib_fw_status_csr: u64,
    /// Observed BAR0/BAR2 `PXC_CSRS` clock-island gate status CSR word.
    pub pxc_clock_gate_csr: u64,
    /// Expected lowercase hexadecimal `Blake3` microcode digest.
    pub expected_digest_hex: String,
    /// Human-readable post-FLR microcode handshake failure explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::HugepageH2dStagingError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hugepage H2D staging failed on device {device_id} ({requested_bytes} B across {channel_count} channels, align={alignment_bytes}, errno={os_errno:?}): {reason}"
)]
pub struct HugepageH2dStagingDetail {
    /// Target logical TPU device ordinal.
    pub device_id: u32,
    /// Total H2D transfer byte size requested.
    pub requested_bytes: usize,
    /// Number of parallel H2D worker channels configured.
    pub channel_count: u16,
    /// Required hugepage / DMA byte alignment.
    pub alignment_bytes: usize,
    /// Optional underlying OS `errno` value from `mmap` / `madvise` / `ioctl`.
    pub os_errno: Option<i32>,
    /// Detailed staging or IOMMU pinning failure explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::IciHardwareRingCollectiveError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hardware ICI ring collective '{collective_kind}' failed at epoch {ring_epoch} (chip {local_chip_id} -> peer {peer_chip_id}, sflag={sync_flag_index}, dma_csr={dma_status_csr:#018x}): {reason}"
)]
pub struct IciHardwareRingCollectiveDetail {
    /// Hardware ICI collective kind (`"AllReduce"`, `"ReduceScatter"`, `"AllGather"`, `"AllToAll"`).
    pub collective_kind: &'static str,
    /// Monotonic ICI ring execution epoch identifier.
    pub ring_epoch: u64,
    /// Local participating TPU chip identifier.
    pub local_chip_id: u32,
    /// Target peer TPU chip identifier on the ICI ring.
    pub peer_chip_id: u32,
    /// Hardware `SyncFlag` register index used for remote ring completion.
    pub sync_flag_index: u32,
    /// Observed BAR0/BAR2 `AsyncDmaSlot` ring status CSR value.
    pub dma_status_csr: u64,
    /// Detailed hardware collective ring failure diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::SparseCoreCooDmaQueueError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "SparseCore COO/CSR DMA queue error on device {device_id} subcore SC{subcore_id} (rows={table_rows}, nnz={batch_nnz}, spmem={spmem_required_bytes}/{spmem_capacity_bytes} B): {reason}"
)]
pub struct SparseCoreCooDmaQueueDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Physical `SparseCore` subcore index (`0..4`).
    pub subcore_id: u8,
    /// Vocabulary row count of the target embedding table.
    pub table_rows: usize,
    /// Active non-zero lookup/update IDs in the current batch tile.
    pub batch_nnz: usize,
    /// Scratchpad `SPMEM` bytes required by the unsplit tile.
    pub spmem_required_bytes: usize,
    /// Available `SPMEM` byte capacity on the subcore.
    pub spmem_capacity_bytes: usize,
    /// Detailed COO/CSR sort-and-dedup DMA failure explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::MegatronTpFusionError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Megatron TP fusion failed in '{computation_name}' (tp_degree={shard_degree}, hidden={hidden_size}, ffn={intermediate_size}): {reason}"
)]
pub struct MegatronTpFusionDetail {
    /// Enclosing MLIR / HLO computation name.
    pub computation_name: String,
    /// Tensor-parallel mesh shard degree (`1..=256`).
    pub shard_degree: u16,
    /// Model hidden dimension (`D`).
    pub hidden_size: usize,
    /// `SwiGLU` / FFN intermediate projection dimension (`D_ff`).
    pub intermediate_size: usize,
    /// Detailed Megatron block fusion validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::SymbolExportManifestError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Dynamic symbol export manifest error in '{artifact_path}' (unexpected={unexpected_symbol_count}, missing={missing_required_symbol:?}): {reason}"
)]
pub struct SymbolExportManifestDetail {
    /// Filesystem path or identifier of the inspected shared library artifact.
    pub artifact_path: String,
    /// Count of unsanctioned leaked global symbols detected in `.dynsym` / export table.
    pub unexpected_symbol_count: usize,
    /// First missing required ABI-gated Google or C11 SDK symbol, if any.
    pub missing_required_symbol: Option<String>,
    /// Detailed dynamic linker export audit diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::VfioBar2P2pPinningError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "VFIO/Gasket BAR2 P2P pinning failed on device {device_id} (iommu_group={iommu_group}, numa={numa_node}, iova={bar2_iova:#018x}, bytes={length_bytes}, errno={os_errno:?}): {reason}"
)]
pub struct VfioBar2P2pPinningDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Linux IOMMU group identifier (`0` on `Gasket` `/dev/accel*` devices).
    pub iommu_group: u32,
    /// Target host NUMA socket node (`-1` when uniform).
    pub numa_node: i32,
    /// Target BAR2 / IOVA base address requested for DMA mapping.
    pub bar2_iova: u64,
    /// Byte length of the hugepage BAR2 aperture window.
    pub length_bytes: usize,
    /// Optional OS error code (`errno`) returned by `VFIO_IOMMU_MAP_DMA` or `GASKET_IOCTL_MAP_BUFFER`.
    pub os_errno: Option<i32>,
    /// Detailed BAR2 hugepage pinning failure diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::MicrocodeFirmwareDiscoveryError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Post-FLR microcode firmware discovery failed on device {device_id} ({generation}, hib_csr={hib_status_csr:#018x}, paths={searched_paths:?}): {reason}"
)]
pub struct MicrocodeFirmwareDiscoveryDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Host firmware search paths or mailbox slots inspected.
    pub searched_paths: Vec<String>,
    /// Observed BAR0 HIB firmware status CSR value.
    pub hib_status_csr: u64,
    /// Detailed firmware discovery or authentication diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::AutodiffBackwardFusionError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Autodiff backward fusion failed in pass '{pass_name}' on '{computation_name}' (hidden={hidden_dim}, seq={sequence_len}): {reason}"
)]
pub struct AutodiffBackwardFusionDetail {
    /// Compiler backward/optimizer pass name (e.g., `"FlashAttentionBackwardFusionPass"`).
    pub pass_name: &'static str,
    /// Enclosing MLIR / HLO computation name.
    pub computation_name: String,
    /// Model hidden or head dimension (`D`).
    pub hidden_dim: usize,
    /// Attention or sequence token length (`S`).
    pub sequence_len: usize,
    /// Detailed backward graph validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::SparseCoreSiliconQueueTimeout`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "SparseCore silicon queue {queue_id} timed out on device {device_id} (subcores={subcore_mask:#04x}, run_ctrl={run_control_csr:#018x}, sync={sync_handshake_csr:#018x}, timeout={timeout_us}us): {reason}"
)]
pub struct SparseCoreSiliconQueueDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Active `SC0..SC3` subcore bitmask.
    pub subcore_mask: u8,
    /// Hardware `SparseCore` COO/CSR DMA queue index (`0..8`).
    pub queue_id: u8,
    /// Observed `BAR0_CSR_SPARSECORE_RUN_CONTROL` register word.
    pub run_control_csr: u64,
    /// Observed `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` register word.
    pub sync_handshake_csr: u64,
    /// Queue completion deadline in microseconds.
    pub timeout_us: u64,
    /// Detailed `SparseCore` silicon queue timeout diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::OpticalRdmaPodCollectiveError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Optical RDMA pod collective error on slice {slice_id} host {host_id} port {port_index} (pcs={pcs_lock_flags:#06x}, vc=VC{vc_channel}, fallback={fallback_engaged}): {reason}"
)]
pub struct OpticalRdmaPodCollectiveDetail {
    /// Multi-host pod slice identifier.
    pub slice_id: u32,
    /// Participating worker host ordinal.
    pub host_id: u32,
    /// Physical optical ICI torus port index (`0..6`).
    pub port_index: u8,
    /// Observed BAR0 `OpticalPcsLockFlags` bitmask.
    pub pcs_lock_flags: u32,
    /// Active torus virtual channel (`0` or `1`).
    pub vc_channel: u8,
    /// Whether automatic multi-rail DCN fallback was engaged.
    pub fallback_engaged: bool,
    /// Detailed optical RDMA pod collective diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::HardwarePmuTelemetryError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hardware PMU telemetry error on device {device_id} domain '{pmu_domain}' (CSR {csr_offset:#010x}): {reason}"
)]
pub struct HardwarePmuTelemetryDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Hardware `PMU` counter domain name (`"mxu"`, `"hbm"`, `"vmem"`, `"sparsecore"`, `"ici"`).
    pub pmu_domain: &'static str,
    /// BAR0 CSR byte offset queried during `PMU` sampling.
    pub csr_offset: u64,
    /// Detailed `PMU` sampling or `XSpace` serialization diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::AuthenticatedHibFirmwareError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Authenticated HIB firmware attach failed on device {device_id} ({generation}, slot={firmware_slot}, auth_csr={hib_auth_status_csr:#018x}, pxc={pxc_clock_mask:#018x}): {reason}"
)]
pub struct AuthenticatedHibFirmwareDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// BAR0 HIB management-controller firmware slot ordinal (`0..8`).
    pub firmware_slot: u8,
    /// Expected or observed 32-byte `Blake3` digest of the signed HIB certificate header.
    pub certificate_blake3: [u8; 32],
    /// Observed BAR0 `HIB_AUTH_STATUS` CSR word.
    pub hib_auth_status_csr: u64,
    /// Observed BAR0 `PXC_CSRS` systolic clock-island mask.
    pub pxc_clock_mask: u64,
    /// Detailed signed HIB authentication or clock-ungating diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::AmxTileConfigurationError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Intel AMX tile configuration error (xfeature={xfeature_mask:#010x}, palette={palette_id}, tmm{tile_reg}={rows}x{bytes_per_row}B, errno={os_errno:?}): {reason}"
)]
pub struct AmxTileConfigurationDetail {
    /// Requested `XFEATURE` bitmask (`XTILECFG | XTILEDATA`).
    pub xfeature_mask: u64,
    /// `LDTILECFG` palette identifier (`1` for standard AMX palette).
    pub palette_id: u8,
    /// Offending `tmm0..tmm7` tile register index.
    pub tile_reg: u8,
    /// Configured tile row count (`1..=16`).
    pub rows: u8,
    /// Configured byte stride per tile row (`1..=64`).
    pub bytes_per_row: u16,
    /// Optional OS `errno` returned by `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`.
    pub os_errno: Option<i32>,
    /// Detailed AMX permission or palette validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::P2pDmaBufTransferError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "P2P dma-buf transfer error on device {device_id} (fd={dmabuf_fd}, bar2_off={bar2_offset:#018x}, bytes={transfer_bytes}, p2p={p2p_distance_class}, errno={os_errno:?}): {reason}"
)]
pub struct P2pDmaBufTransferDetail {
    /// Target logical TPU device ordinal.
    pub device_id: u32,
    /// Exported or imported Linux `dma-buf` file descriptor (`-1` when unallocated).
    pub dmabuf_fd: i32,
    /// Target pinned BAR2 byte offset within the HBM aperture.
    pub bar2_offset: u64,
    /// Requested peer-to-peer transfer size in bytes.
    pub transfer_bytes: usize,
    /// Classified `PCIe` root-port / ACS peer-to-peer topology distance class.
    pub p2p_distance_class: &'static str,
    /// Optional OS `errno` from `VFIO_DEVICE_FEATURE_DMA_BUF`, `GASKET_IOCTL_MAP_DMABUF`, or `io_uring`.
    pub os_errno: Option<i32>,
    /// Detailed peer-to-peer DMA failure diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::MlirDenseResourceBorrowError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "MLIR dense resource borrow error for '{resource_key}' (expected={expected_bytes}B, actual={actual_bytes}B, align={alignment_bytes}B): {reason}"
)]
pub struct MlirDenseResourceBorrowDetail {
    /// MLIR `asm_resource_blob` or `DenseElementsAttr` identifier key.
    pub resource_key: String,
    /// Expected tensor payload byte length derived from the static tensor shape.
    pub expected_bytes: usize,
    /// Actual byte slice length present in the MLIR bytecode resource section.
    pub actual_bytes: usize,
    /// Requested slab alignment in bytes.
    pub alignment_bytes: usize,
    /// Detailed zero-copy MLIR constant borrowing diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::SparseCoreSpmemOverlapError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "SparseCore SPMEM overlap error on device {device_id} (subcores={subcore_mask:#04x}, spmem={spmem_offset:#010x}, tc_sflag={tc_sync_flag}, sc_sflag={sc_sync_flag}, rows={table_rows}): {reason}"
)]
pub struct SparseCoreSpmemOverlapDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Active `SC0..SC3` subcore bitmask.
    pub subcore_mask: u8,
    /// Target `SPMEM` scratchpad byte offset.
    pub spmem_offset: u64,
    /// Producer `TensorCore` hardware `SyncFlag` index.
    pub tc_sync_flag: u32,
    /// Consumer `SparseCore` completion `SyncFlag` index.
    pub sc_sync_flag: u32,
    /// Total vocabulary row count of the target embedding table.
    pub table_rows: usize,
    /// Detailed `TC <-> SC` `SPMEM` overlap diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::OpticalOcsTopologyReconfigError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Optical OCS topology reconfiguration error on slice {slice_id} ({num_hosts} hosts, ocs={ocs_switch_id}, link={broken_link_coords:?}, pcs={serdes_pcs_flags:#06x}): {reason}"
)]
pub struct OpticalOcsTopologyReconfigDetail {
    /// Multi-host pod slice identifier.
    pub slice_id: u32,
    /// Number of participating hosts in the pod slice.
    pub num_hosts: u32,
    /// Optical Circuit Switch (`OCS`) unit identifier.
    pub ocs_switch_id: u16,
    /// 3D torus `(x, y, z)` coordinates of the degraded wrap link.
    pub broken_link_coords: [u16; 3],
    /// Observed BAR0 `SerDes` PCS lock status flags.
    pub serdes_pcs_flags: u32,
    /// Detailed OCS wrap-link rerouting or pod collective diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::VpuSubnormalCharacterizationError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "VPU subnormal characterization drift on {generation} op '{opcode_name}' (bits={input_bits:#010x}, observed={observed_ulp_delta} ULP > max={max_allowed_ulp} ULP): {reason}"
)]
pub struct VpuSubnormalCharacterizationDetail {
    /// Target TPU generation short name (`"v2"`..`"v7x"`).
    pub generation: &'static str,
    /// Custom Pallas / VPU intrinsic mnemonic.
    pub opcode_name: &'static str,
    /// Raw IEEE-754 32-bit input pattern triggering subnormal/denormal drift.
    pub input_bits: u32,
    /// Observed ULP error relative to hardware silicon characterization.
    pub observed_ulp_delta: u32,
    /// Maximum permitted ULP error bound (`0` or `1`).
    pub max_allowed_ulp: u32,
    /// Detailed FTZ/DAZ or ROM segment boundary diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::PmuSiliconRingCalibrationError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "PMU silicon ring calibration error on device {device_id} domain '{pmu_domain}' (CSR {ring_csr_offset:#010x}, pll={pll_frequency_khz}kHz, watermark={watermark_slots}): {reason}"
)]
pub struct PmuSiliconRingCalibrationDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Hardware `PMU` counter domain name.
    pub pmu_domain: &'static str,
    /// BAR0 PMU ring CSR byte offset.
    pub ring_csr_offset: u64,
    /// Sampled PLL frequency in kilohertz (`0` when invalid/unlocked).
    pub pll_frequency_khz: u32,
    /// Observed PMU ring watermark slot occupancy.
    pub watermark_slots: u32,
    /// Detailed PLL divider or ring watermark calibration diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::HibCommandRingInterruptError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "HIB command ring interrupt error on device {device_id} core {core_id} (head={ring_head}, tail={ring_tail}, eventfd={eventfd_raw}, devsta={pcie_devsta_bits:#06x}): {reason}"
)]
pub struct HibCommandRingInterruptDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Physical `TensorCore` ordinal (`0` or `1`).
    pub core_id: u8,
    /// Observed BAR0 HIB command-ring head pointer.
    pub ring_head: u32,
    /// Observed BAR0 HIB command-ring tail pointer.
    pub ring_tail: u32,
    /// Raw Linux `eventfd` completion descriptor (`-1` when unbound).
    pub eventfd_raw: i32,
    /// Sampled `PCIe` Device Status (`DEVSTA`) register bits.
    pub pcie_devsta_bits: u16,
    /// Detailed MSI-X / BAR0 command-ring completion diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::PcieAcsP2pTopologyError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "PCIe ACS P2P topology error between '{source_bdf}' and TPU '{target_tpu_bdf}' (switch={switch_bdf:?}, acs_ctrl={acs_ctrl_reg:#06x}, iommu_group={iommu_group}): {reason}"
)]
pub struct PcieAcsP2pTopologyDetail {
    /// Source `NVMe` or RDMA NIC `PCIe` BDF address.
    pub source_bdf: String,
    /// Target Cloud TPU `PCIe` BDF address.
    pub target_tpu_bdf: String,
    /// Common upstream `PCIe` switch BDF address, if any.
    pub switch_bdf: Option<String>,
    /// Sampled `PCI_EXT_CAP_ID_ACS` (`0x000D`) control register bits.
    pub acs_ctrl_reg: u16,
    /// Target `VFIO` IOMMU group identifier.
    pub iommu_group: u32,
    /// Detailed ACS capability or `NVMe` CMB P2PDMA diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::SafetensorsCheckpointFormatError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Safetensors checkpoint format error in '{file_path}' (header={header_len_bytes}B, tensor='{tensor_name}', expected={expected_bytes}B, actual={actual_bytes}B): {reason}"
)]
pub struct SafetensorsCheckpointFormatDetail {
    /// Path or identifier of the `.safetensors` / `Orbax` checkpoint file.
    pub file_path: String,
    /// Parsed 8-byte little-endian header length in bytes.
    pub header_len_bytes: u64,
    /// Target tensor key (`"<header>"` when failing before tensor selection).
    pub tensor_name: String,
    /// Expected tensor byte span length from shape and dtype.
    pub expected_bytes: u64,
    /// Actual byte span or remaining file payload length.
    pub actual_bytes: u64,
    /// Detailed Safetensors/Orbax header or shard alignment diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::StreamingMlirParameterIngestError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Streaming MLIR parameter ingest error for '{resource_name}' at chunk {chunk_index} (offset={byte_offset}/{total_bytes}B): {reason}"
)]
pub struct StreamingMlirParameterIngestDetail {
    /// MLIR `dense_resource` symbol or SSA constant identifier.
    pub resource_name: String,
    /// Parallel ingestion or `Blake3` subtree chunk index.
    pub chunk_index: u32,
    /// Byte offset within the MLIR module or resource section where ingestion failed.
    pub byte_offset: usize,
    /// Total declared byte size of the MLIR resource or hex literal.
    pub total_bytes: usize,
    /// Detailed parallel MLIR parameter ingestion diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::WholeStepTrainingDonationError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Whole-step training donation error in {framework} (hidden_dim={hidden_dim}, param_slot={param_slot}, opt_slot={optimizer_state_slot}): {reason}"
)]
pub struct WholeStepTrainingDonationDetail {
    /// Target ML framework identifier (`"jax"`, `"torchtpu"`, `"tensorflow"`).
    pub framework: &'static str,
    /// Model hidden dimension (`d_model`).
    pub hidden_dim: u32,
    /// Parameter input argument slot index.
    pub param_slot: u32,
    /// Optimizer momentum/variance input slot index.
    pub optimizer_state_slot: u32,
    /// Detailed whole-step `(fwd + bwd + AllReduce + AdamW)` donation alias diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::SparseCoreHardwareDoorbellError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "SparseCore hardware doorbell error on device {device_id} SC{subcore_id} (desc_v{descriptor_version}, depth={queue_depth}, spmem_banks={spmem_bank_mask:#04x}): {reason}"
)]
pub struct SparseCoreHardwareDoorbellDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Physical `SparseCore` subcore index (`0..=3`).
    pub subcore_id: u8,
    /// Hardware descriptor ring format version (`2` for 16B `v4`/`v5p`, `3` for 24B `v6e`/`v7x`).
    pub descriptor_version: u8,
    /// Active hardware descriptor queue depth at submission.
    pub queue_depth: u32,
    /// Active 8-bank `SPMEM` ping-pong bank bitmask.
    pub spmem_bank_mask: u8,
    /// Detailed BAR0 `SC0..SC3` descriptor doorbell diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::IronwoodMxBlockScaleError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Ironwood MX block-scale error ({element_dtype} scaled by {scale_dtype}, block={block_size}, K={contraction_k}, scale_shape={scale_shape:?}): {reason}"
)]
pub struct IronwoodMxBlockScaleDetail {
    /// Low-precision payload element dtype (`"f4e2m1fn"`, `"f8e4m3fn"`, `"f8e5m2"`).
    pub element_dtype: &'static str,
    /// Shared block-exponent scale dtype (`"f8e8m0fnu"`).
    pub scale_dtype: &'static str,
    /// Microscaling block granularity (`32` or `64`).
    pub block_size: u16,
    /// Contraction dimension `K` being partitioned into scale blocks.
    pub contraction_k: usize,
    /// Observed scale tensor dimensions.
    pub scale_shape: Vec<usize>,
    /// Detailed `TPU7x` (`Ironwood`) `FP4`/`MXFP8` block-scale validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::MultiSlicePtpClockSyncError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Multi-slice PTP/OCS clock sync error on slice {slice_id} host {host_id} (offset={ptp_offset_ns}ns, budget={max_allowed_skew_ns}ns, ocs_epoch={ocs_epoch}): {reason}"
)]
pub struct MultiSlicePtpClockSyncDetail {
    /// Multi-host pod slice identifier.
    pub slice_id: u32,
    /// Worker host ordinal within the pod slice.
    pub host_id: u32,
    /// Measured IEEE-1588 PTP host-to-OCS clock offset in nanoseconds.
    pub ptp_offset_ns: i64,
    /// Maximum tolerated cross-host `XSpace` skew budget in nanoseconds.
    pub max_allowed_skew_ns: u64,
    /// Optical Circuit Switch (`OCS`) global sync beacon epoch.
    pub ocs_epoch: u64,
    /// Detailed cross-host PTP/OCS BAR0 `PMU` clock correlation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::PreUngatedSiliconLeaseError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Pre-ungated silicon lease error on device {device_id} (vfio_fd={vfio_container_fd}, socket='{lease_socket_path}', hib_state={observed_hib_state}): {reason}"
)]
pub struct PreUngatedSiliconLeaseDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Inherited `VFIO` container or `/dev/accel*` lease file descriptor (`-1` if missing).
    pub vfio_container_fd: i32,
    /// Unix-domain `SCM_RIGHTS` lease socket path.
    pub lease_socket_path: String,
    /// Observed BAR0 HIB silicon security posture mnemonic.
    pub observed_hib_state: &'static str,
    /// Detailed pre-ungated silicon lease handoff or `PXC_CSRS` clock-island diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::RdmaNicDmaBufRegistrationError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "RDMA NIC dma-buf registration error on NIC '{nic_device_name}' -> TPU {tpu_bdf} (fd={dmabuf_fd}, bar2={bar2_offset:#x}, len={length_bytes}): {reason}"
)]
pub struct RdmaNicDmaBufRegistrationDetail {
    /// `libibverbs` RDMA NIC device name (e.g. `"mlx5_0"` or `"gvnic_0"`).
    pub nic_device_name: String,
    /// Target TPU `PCIe` `domain:bus:device.function` address.
    pub tpu_bdf: String,
    /// Exported BAR2 `dma-buf` file descriptor.
    pub dmabuf_fd: i32,
    /// Byte offset inside the pinned BAR2 HBM aperture.
    pub bar2_offset: u64,
    /// Requested memory-region registration byte length.
    pub length_bytes: u64,
    /// Detailed `ibv_reg_dmabuf_mr` peer memory-region registration diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Orbax OCDBT checkpoint format error in '{manifest_path}' array '{array_key}' chunk #{chunk_index} (expected={expected_bytes}B, actual={actual_bytes}B): {reason}"
)]
pub struct OrbaxOcdbtCheckpointFormatDetail {
    /// Path to the `Orbax` `manifest.ocdbt` or Zarr v3 directory.
    pub manifest_path: String,
    /// Logical Zarr v3 / `Orbax` parameter array key.
    pub array_key: String,
    /// Zero-based chunk ordinal within the sharded array grid.
    pub chunk_index: u32,
    /// Expected uncompressed byte span of the tensor chunk.
    pub expected_bytes: u64,
    /// Actual available byte span in the backing OCDBT data file.
    pub actual_bytes: u64,
    /// Detailed `Orbax` OCDBT / Zarr v3 zero-copy P2P validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::FusedBackwardAdamWTileError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Fused backward+AdamW tile error in schedule '{schedule_kind}' (M={batch_m}, K={hidden_k}, N={hidden_n}, master={master_dtype}): {reason}"
)]
pub struct FusedBackwardAdamWTileDetail {
    /// Active fused backward+optimizer schedule mnemonic.
    pub schedule_kind: &'static str,
    /// Token/batch contraction dimension `M`.
    pub batch_m: usize,
    /// Input hidden contraction dimension `K`.
    pub hidden_k: usize,
    /// Output projection dimension `N`.
    pub hidden_n: usize,
    /// Master weight element precision (`"f32"` or `"bf16"`).
    pub master_dtype: &'static str,
    /// Detailed streaming skinny-`M` or outer-product-into-`AdamW` fusion diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::SparseCoreAsyncOverlapSyncError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "SparseCore async overlap sync error on device {device_id} (subcores={subcore_mask:#04x}, tc_ready={tc_ready_flag}, sc_done={sc_done_flag}, rows={table_rows}): {reason}"
)]
pub struct SparseCoreAsyncOverlapSyncDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Participating `SC0..SC3` subcore bitmask.
    pub subcore_mask: u8,
    /// Hardware `SyncFlag` signaled by `TC0`/`TC1` when gradients enter `SPMEM`.
    pub tc_ready_flag: u16,
    /// Hardware `SyncFlag` signaled by `SC0..SC3` upon scatter completion.
    pub sc_done_flag: u16,
    /// Total vocabulary row count of the donated HBM embedding table.
    pub table_rows: u64,
    /// Detailed `SC0..SC3 <-> TC0/TC1` asynchronous semaphore overlap diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::MultiHostPodCollectiveRendezvousError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Multi-host pod collective rendezvous error on '{slice_sku}' host {host_id}/{host_count} ({chip_count} chips, op={collective_op}): {reason}"
)]
pub struct MultiHostPodCollectiveRendezvousDetail {
    /// Pod slice accelerator SKU (e.g. `"v4-16"`, `"v5p-64"`, `"v6e-256"`).
    pub slice_sku: String,
    /// Zero-based worker host rank within the pod slice.
    pub host_id: u32,
    /// Total participating hosts in the pod slice.
    pub host_count: u32,
    /// Total participating TPU chips across all hosts.
    pub chip_count: u32,
    /// Collective operation mnemonic (`"all_reduce"`, `"reduce_scatter"`, `"all_gather"`, `"all_to_all"`).
    pub collective_op: &'static str,
    /// Detailed optical OCS / `MegaScale` DCN multi-host rendezvous diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::IronwoodHardwareSiliconParityError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Ironwood TPU7x silicon parity error on '{workload_name}' ({mx_format}, block={block_size}, max_diff={observed_max_diff_repr} > {allowed_max_diff_repr}): {reason}"
)]
pub struct IronwoodHardwareSiliconParityDetail {
    /// Differential benchmark workload identifier.
    pub workload_name: String,
    /// OCP Microscaling format mnemonic (`"mxfp4_e2m1_e8m0"` or `"mxfp8_e4m3_e8m0"`).
    pub mx_format: &'static str,
    /// Shared `E8M0` exponent block width (`32` or `64`).
    pub block_size: u16,
    /// Formatted observed maximum absolute numerical difference (`"{:.3e}"`).
    pub observed_max_diff_repr: String,
    /// Formatted maximum permitted numerical tolerance ceiling (`"{:.3e}"`).
    pub allowed_max_diff_repr: String,
    /// Detailed physical `TPU7x` (`Ironwood`) VLIW / VPU parity diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::MultiHostXSpaceMergeError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Multi-host XSpace merge error on slice {pod_slice_id} ({participating_hosts} hosts, worst_skew={worst_skew_ns}ns > budget={budget_skew_ns}ns): {reason}"
)]
pub struct MultiHostXSpaceMergeDetail {
    /// Multi-host pod slice identifier.
    pub pod_slice_id: u32,
    /// Number of host `XSpace` protobuf traces being merged.
    pub participating_hosts: u32,
    /// Worst observed inter-host PTP/OCS clock skew in nanoseconds.
    pub worst_skew_ns: u64,
    /// Configured maximum allowed `XSpace` alignment skew budget in nanoseconds.
    pub budget_skew_ns: u64,
    /// Detailed distributed `tensorflow.profiler.XSpace` timeline merge diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::VfioContainerAttachError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "VFIO container/group attach failed on device {device_id} (group={iommu_group}, bdf='{pci_bdf}', step='{handshake_step}', errno={os_errno:?}): {reason}"
)]
pub struct VfioContainerAttachDetail {
    /// Logical or physical TPU chip ordinal.
    pub device_id: u32,
    /// Linux `/dev/vfio/<group>` IOMMU group identifier (`-1` when container open failed).
    pub iommu_group: i32,
    /// `PCIe` Domain:Bus:Device.Function address string (e.g. `"0000:00:04.0"`).
    pub pci_bdf: String,
    /// Failing VFIO step (`"open_container"`, `"VFIO_SET_IOMMU"`, `"iommufd"`, `"VFIO_GROUP_GET_DEVICE_FD"`).
    pub handshake_step: String,
    /// Optional Linux `errno` reported by `open` or `ioctl`.
    pub os_errno: Option<i32>,
    /// Detailed VFIO container/group attachment failure diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::VfioRegionMapError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "VFIO region map error on device {device_id} region {region_index} (offset={region_offset:#x}, size={region_size:#x}, errno={os_errno:?}): {reason}"
)]
pub struct VfioRegionMapDetail {
    /// Logical or physical TPU chip ordinal.
    pub device_id: u32,
    /// `VFIO_PCI_*_REGION_INDEX` (`0` = BAR0, `2` = BAR2, `4` = BAR4, `7` = PCI config).
    pub region_index: u32,
    /// Physical region byte offset cookie returned by `VFIO_DEVICE_GET_REGION_INFO`.
    pub region_offset: u64,
    /// Region byte length requested for `mmap` or config write.
    pub region_size: u64,
    /// Optional Linux `errno` reported by `ioctl` or `mmap`.
    pub os_errno: Option<i32>,
    /// Detailed `VFIO_DEVICE_GET_REGION_INFO`, `PCI_COMMAND_MASTER`, or BAR `mmap` diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::PhysicalHibBringUpError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Physical HIB/PLL/GCSR bring-up error on device {device_id} ({generation}, stage='{bringup_stage}', csr={csr_offset:#x}, expected={expected_mask:#x}, observed={observed_csr:#x}): {reason}"
)]
pub struct PhysicalHibBringUpDetail {
    /// Physical TPU chip ordinal.
    pub device_id: u32,
    /// Cloud TPU generation mnemonic (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: String,
    /// Failing bring-up stage (`"hib_mailbox"`, `"pll_lock"`, `"clock_island_ungate"`, `"gcsr_reset"`).
    pub bringup_stage: String,
    /// Physical BAR0/BAR2/GCSR byte offset polled or programmed.
    pub csr_offset: u64,
    /// Expected ready/lock bitmask.
    pub expected_mask: u64,
    /// Observed hardware CSR value at failure or timeout.
    pub observed_csr: u64,
    /// Detailed HIB/PLL/clock-island/GCSR bring-up diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::PhysicalHbmDmaEngineError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Physical HBM DMA engine error on device {device_id} queue {queue_index} ({direction}, iova={host_iova:#x}, hbm={physical_hbm_addr:#x}, status={dma_status_csr:#x}): {reason}"
)]
pub struct PhysicalHbmDmaEngineDetail {
    /// Physical TPU chip ordinal.
    pub device_id: u32,
    /// Hardware HIB / `TensorCore` DMA queue index.
    pub queue_index: u32,
    /// Transfer direction mnemonic (`"H2D"`, `"D2H"`, `"D2D"`).
    pub direction: String,
    /// Pinned host IOMMU IOVA address.
    pub host_iova: u64,
    /// Target physical on-package HBM byte address.
    pub physical_hbm_addr: u64,
    /// Observed hardware DMA status or fault CSR value.
    pub dma_status_csr: u64,
    /// Detailed DMA ring timeout, IOVA page-fault, or descriptor alignment diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::DeepseaHardwareIsaEncodeError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "DeepSea hardware ISA encode error for '{isa_family}' at bundle PC {bundle_pc} (slot='{slot_name}', field='{field_name}'): {reason}"
)]
pub struct DeepseaHardwareIsaEncodeDetail {
    /// `DeepSea` hardware ISA family (`"jfc"`, `"dfc"`, `"pfc"`, `"vlc"`, `"vfc"`, `"glc"`, `"gfc"`).
    pub isa_family: String,
    /// Zero-based VLIW or `SparseCore` bundle program counter.
    pub bundle_pc: u64,
    /// Hardware functional unit slot name (e.g. `"scalar_alu_0"`, `"vector_alu_2"`, `"dma"`, `"tec"`).
    pub slot_name: String,
    /// Offending protobuf/bitfield name.
    pub field_name: String,
    /// Out-of-range numeric field value or bank index.
    pub offending_value: u64,
    /// Detailed bitfield width, slot combination, or register bank hazard diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::ExecutableRelocationSegmentError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Executable relocation segment error in '{segment_kind}' (base_abi={observed_base_abi}, hbm_offset={hbm_offset:#x}, size={segment_bytes:#x}): {reason}"
)]
pub struct ExecutableRelocationSegmentDetail {
    /// `TpuMemorySegmentProto` segment classification (`"CODE"`, `"DATA"`, `"NOBITS"`, `"ABI"`).
    pub segment_kind: String,
    /// Observed `TpuCoreProgramAbiProto.base_abi_version` (`167` expected in `0.0.54`).
    pub observed_base_abi: u32,
    /// Target physical HBM or `IMEM`/`CMEM`/`SPMEM` relocation base offset.
    pub hbm_offset: u64,
    /// Segment byte length.
    pub segment_bytes: u64,
    /// Detailed segment overlap, parameter/stack overflow, or ABI mismatch diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::HardwareAsicTrapError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hardware ASIC trap on device {device_id} core '{core_label}' at PC {faulting_pc:#x} (op='{hlo_op_name}', error_csr={error_data_csr:#x}): {reason}"
)]
pub struct HardwareAsicTrapDetail {
    /// Physical TPU chip ordinal.
    pub device_id: u32,
    /// Faulting sequencer core label (`"TC0"`, `"TC1"`, `"SC0"`, `"HBM_ECC"`).
    pub core_label: String,
    /// Faulting hardware `PC` GCSR value.
    pub faulting_pc: u64,
    /// Raw `SCALAR_PROGRAM_ERROR_DATA`, `VECTOR_PROGRAM_ERROR_DATA`, `SYNC_FLAG_OVERFLOW`, or ECC CSR word.
    pub error_data_csr: u64,
    /// Originating HLO/`StableHLO` instruction name resolved via `CompilerMetadata` source map.
    pub hlo_op_name: String,
    /// Detailed runtime silicon trap or coroner core-dump latch diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`LibTpuError::PhysicalIciFabricError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Physical ICI optical fabric error on chip {chip_id} port {port_id} (peer_chip={peer_chip_id}, pcs_csr={pcs_status_csr:#x}, fec_errors={uncorrectable_fec_errors}): {reason}"
)]
pub struct PhysicalIciFabricDetail {
    /// Local physical global chip ID (`GLOBAL_CHIP_ID`).
    pub chip_id: u32,
    /// Physical ICI torus port index (`0..6` for `+X, -X, +Y, -Y, +Z, -Z`).
    pub port_id: u32,
    /// Target remote physical chip ID.
    pub peer_chip_id: u32,
    /// Observed BAR0/GCSR optical `SerDes` PCS/PMA status register value.
    pub pcs_status_csr: u64,
    /// Observed uncorrectable CRC/FEC error counter.
    pub uncorrectable_fec_errors: u64,
    /// Detailed `SerDes` unlock, FEC/CRC fault, or remote `SyncFlag` RDMA timeout diagnostic.
    pub reason: String,
}

/// Structured diagnostic payload attached to a [`LibTpuError`] for `PJRT_Error_ForEachPayload`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorPayload {
    /// Diagnostic payload key (typically a type URL such as `"type.googleapis.com/xla.TpuErrorPayload"`).
    pub key: String,
    /// Raw serialized diagnostic payload bytes.
    pub value: Vec<u8>,
}

impl ErrorPayload {
    /// Creates a new [`ErrorPayload`] key-value entry.
    ///
    /// # Arguments
    ///
    /// * `key` - Diagnostic payload key string.
    /// * `value` - Serialized payload byte vector.
    #[must_use]
    pub const fn new(key: String, value: Vec<u8>) -> Self {
        Self { key, value }
    }
}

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

    /// `PJRT_Api` (`v0.119`) or `0.0.54` `TpuRuntimeAbiVersion` / `TpuExecutableAbiVersion` compatibility failure (`AbiVersionMismatch`).
    #[display("{_0}")]
    #[from(ignore)]
    AbiVersionMismatch(#[error(not(source))] Box<AbiVersionMismatchDetail>),

    /// Malformed `MegascaleErrorDigestEvent` protobuf payload during `0.0.54` `libtpu.sdk.debug` callback dispatch (`MegascaleDigestDecodeError`).
    #[display("MegaScale error digest decode failed for callback {callback_id}: {reason}")]
    #[from(ignore)]
    MegascaleDigestDecodeError {
        /// Registered `LibtpuSdk` debug callback identifier.
        callback_id: i64,
        /// Protobuf wire or field validation failure reason.
        reason: String,
    },

    /// `0.0.54` `stepwatch.proto` / `stepwatch_config.textproto` configuration or threshold validation failure (`StepwatchConfigError`).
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
}

/// Compile-time size guard ensuring `LibTpuError` remains compact (`<= 96` bytes) under
/// `variant_size_differences = "deny"` for zero-allocation `Ok` paths.
const _: () = assert!(size_of::<LibTpuError>() <= 96);

impl From<serde_json::Error> for LibTpuError {
    fn from(err: serde_json::Error) -> Self {
        Self::JsonSerializationFailed(SerdeJsonErrorWrapper::from(err))
    }
}

impl From<winnow::error::ContextError> for LibTpuError {
    fn from(err: winnow::error::ContextError) -> Self {
        Self::WinnowParseFailed(WinnowErrorWrapper::from(err))
    }
}

impl From<prost::DecodeError> for LibTpuError {
    fn from(err: prost::DecodeError) -> Self {
        Self::ProstDecodeFailed(ProstDecodeErrorWrapper::from(err))
    }
}

impl From<prost::EncodeError> for LibTpuError {
    fn from(err: prost::EncodeError) -> Self {
        Self::ProstEncodeFailed(ProstEncodeErrorWrapper::from(err))
    }
}

impl From<prost_reflect::DescriptorError> for LibTpuError {
    fn from(err: prost_reflect::DescriptorError) -> Self {
        Self::ProstReflectDescriptorFailed(ProstReflectErrorWrapper::from(err))
    }
}

impl From<goblin::error::Error> for LibTpuError {
    fn from(err: goblin::error::Error) -> Self {
        Self::GoblinParseFailed(GoblinErrorWrapper::from(err))
    }
}

impl From<lexopt::Error> for LibTpuError {
    fn from(err: lexopt::Error) -> Self {
        Self::LexoptParseFailed(LexoptErrorWrapper::from(err))
    }
}

impl From<object::read::Error> for LibTpuError {
    fn from(err: object::read::Error) -> Self {
        Self::ObjectParseFailed(ObjectErrorWrapper::from(err))
    }
}

impl From<gimli::Error> for LibTpuError {
    fn from(err: gimli::Error) -> Self {
        Self::GimliParseFailed(GimliErrorWrapper::from(err))
    }
}

impl From<cpp_demangle::error::Error> for LibTpuError {
    fn from(err: cpp_demangle::error::Error) -> Self {
        Self::CppDemangleFailed(CppDemangleErrorWrapper::from(err))
    }
}

impl From<std::io::Error> for LibTpuError {
    fn from(err: std::io::Error) -> Self {
        Self::IoFailed(IoErrorWrapper::from(err))
    }
}

impl LibTpuError {
    /// Maps this [`LibTpuError`] to its corresponding [`PjrtErrorCode`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub const fn error_code(&self) -> PjrtErrorCode {
        match self {
            Self::NullPointer { .. }
            | Self::InvalidStructSize { .. }
            | Self::StructSizeMismatch { .. }
            | Self::InvalidArgument { .. }
            | Self::InvalidElementType { .. }
            | Self::InvalidDimension { .. }
            | Self::InvalidMemoryKind { .. }
            | Self::DmaAlignmentError { .. }
            | Self::EnvironmentParseError { .. }
            | Self::InvalidShape { .. }
            | Self::UnsupportedElementType { .. }
            | Self::ProtobufDecodeError { .. }
            | Self::ProstDecodeFailed(_)
            | Self::ProstReflectDescriptorFailed(_)
            | Self::GoblinParseFailed(_)
            | Self::LexoptParseFailed(_)
            | Self::ObjectParseFailed(_)
            | Self::GimliParseFailed(_)
            | Self::CppDemangleFailed(_)
            | Self::BinaryFormatError { .. }
            | Self::HloParseError { .. }
            | Self::InvalidCompilationPhase { .. }
            | Self::InvalidUtf8Argument { .. }
            | Self::StableHloParseError { .. }
            | Self::UnsupportedGeneration { .. }
            | Self::BufferShapeMismatch { .. }
            | Self::InvalidDeviceAddress { .. }
            | Self::MlirParseError { .. }
            | Self::MlirBytecodeDecodeError { .. }
            | Self::HloVerificationError { .. }
            | Self::LayoutAssignmentError { .. }
            | Self::ElfInspectionError { .. }
            | Self::DwarfCfiParseError { .. }
            | Self::BrotliDecompressionError { .. }
            | Self::Utf8ConversionFailed(_)
            | Self::Utf8ConversionError { .. }
            | Self::InvalidDimensionCount { .. }
            | Self::BufferSizeMismatch { .. }
            | Self::UnknownCompilationPhase { .. }
            | Self::InvalidTransportType { .. }
            | Self::WinnowParseFailed(_)
            | Self::HloLexerError { .. }
            | Self::UnexpectedToken { .. }
            | Self::UnexpectedEof { .. }
            | Self::UndefinedSsaValue { .. }
            | Self::UndefinedAlias { .. }
            | Self::DialectVerificationError { .. }
            | Self::ShapeInferenceError { .. }
            | Self::InvalidOpcode { .. }
            | Self::InvalidReductionOp { .. }
            | Self::InvalidExecutableFormat { .. }
            | Self::JsonSerializationError { .. }
            | Self::JsonSerializationFailed(_)
            | Self::TocPayloadChecksumMismatch { .. }
            | Self::InvalidMlirBytecodeGrouping { .. }
            | Self::VliwIsaCodecError { .. }
            | Self::SparseCoreCodecError { .. }
            | Self::SimdKernelShapeMismatch { .. }
            | Self::MegascaleDigestDecodeError { .. }
            | Self::StepwatchConfigError { .. }
            | Self::FrameworkInteropError { .. }
            | Self::FlashAttentionTilingError(_)
            | Self::NumaWorkerTopologyError(_)
            | Self::MegatronTpFusionError(_)
            | Self::AutodiffBackwardFusionError(_)
            | Self::AmxTileConfigurationError(_)
            | Self::MlirDenseResourceBorrowError(_)
            | Self::SafetensorsCheckpointFormatError(_)
            | Self::OrbaxOcdbtCheckpointFormatError(_)
            | Self::FusedBackwardAdamWTileError(_)
            | Self::StreamingMlirParameterIngestError(_)
            | Self::IronwoodMxBlockScaleError(_)
            | Self::DeepseaHardwareIsaEncodeError(_)
            | Self::ExecutableRelocationSegmentError(_) => PjrtErrorCode::InvalidArgument,
            Self::UnsupportedApiVersion { .. }
            | Self::UnimplementedOperation { .. }
            | Self::AbiVersionMismatch(_) => PjrtErrorCode::Unimplemented,
            Self::DeviceNotFound { .. }
            | Self::ChipNotFound { .. }
            | Self::HostNotFound { .. }
            | Self::MemorySpaceNotFound { .. }
            | Self::DmaMappingNotFound { .. }
            | Self::EmbeddingTableNotFound { .. }
            | Self::MetricNotFound { .. }
            | Self::CallbackNotFound { .. }
            | Self::InvalidCallbackId { .. }
            | Self::TransformNotFound { .. }
            | Self::ExtensionNotFound { .. }
            | Self::ProtoDescriptorNotFound { .. } => PjrtErrorCode::NotFound,
            Self::DeviceNotAddressable { .. }
            | Self::BufferDeleted { .. }
            | Self::ExecutableDeleted { .. }
            | Self::AliasAlreadyFulfilled { .. }
            | Self::AliasBufferAlreadyFulfilled { .. }
            | Self::ProfilerStateError { .. }
            | Self::ProfilerNotActive
            | Self::EmbeddingEngineNotInitialized
            | Self::BufferDonationAliasConflict(_)
            | Self::PcieAcsP2pTopologyError(_)
            | Self::PreUngatedSiliconLeaseError(_)
            | Self::WholeStepTrainingDonationError(_) => PjrtErrorCode::FailedPrecondition,
            Self::ProfilerAlreadyActive => PjrtErrorCode::AlreadyExists,
            Self::OutOfMemory { .. }
            | Self::OutOfDeviceMemory { .. }
            | Self::RegisterAllocationFailed { .. }
            | Self::RegisterIndexOverflow { .. }
            | Self::VmemHeapAllocationFailed { .. }
            | Self::MemorySpaceAssignmentOom { .. }
            | Self::DmaMappingFailed { .. }
            | Self::HugepageH2dStagingError(_)
            | Self::SparseCoreCooDmaQueueError(_)
            | Self::VfioBar2P2pPinningError(_)
            | Self::SparseCoreSpmemOverlapError(_) => PjrtErrorCode::ResourceExhausted,
            Self::NumericOverflow { .. }
            | Self::IntegerOverflow { .. }
            | Self::StreamOverflow { .. }
            | Self::MmioOutOfBounds { .. }
            | Self::EmbeddingScatterBoundsError(_)
            | Self::VpuSubnormalCharacterizationError(_)
            | Self::IronwoodHardwareSiliconParityError(_)
            | Self::MultiSlicePtpClockSyncError(_)
            | Self::MultiHostXSpaceMergeError(_) => PjrtErrorCode::OutOfRange,
            Self::MegascaleBarrierTimeout { .. }
            | Self::SyncFlagTimeout { .. }
            | Self::HardwareRingTimeout { .. }
            | Self::HardwareTimeout { .. }
            | Self::ClockIslandUngateTimeout { .. }
            | Self::OpticalSerdesTrainingTimeout(_)
            | Self::SparseCoreSiliconQueueTimeout(_)
            | Self::SparseCoreAsyncOverlapSyncError(_)
            | Self::MultiHostPodCollectiveRendezvousError(_) => PjrtErrorCode::DeadlineExceeded,
            Self::EccUncorrectableFault { .. } => PjrtErrorCode::DataLoss,
            Self::CoordinationServiceError { status_code, .. } => {
                PjrtErrorCode::from_raw(*status_code)
            }
            Self::MegascaleRuntimeFault { error_type, .. } => match *error_type {
                1 => PjrtErrorCode::DeadlineExceeded,
                3 => PjrtErrorCode::Cancelled,
                _ => PjrtErrorCode::Internal,
            },
            Self::DevicePoisoned { .. }
            | Self::HardwareFault { .. }
            | Self::ProtobufEncodeError { .. }
            | Self::ProtoSchemaDriftError { .. }
            | Self::ProstEncodeFailed(_)
            | Self::CompilationFailed { .. }
            | Self::PhaseCompilationFailed { .. }
            | Self::SerializationFailed { .. }
            | Self::DeserializationFailed { .. }
            | Self::ExecutionFailed { .. }
            | Self::TransferFailed { .. }
            | Self::AsyncTransferError { .. }
            | Self::CollectiveError { .. }
            | Self::HostCommandError { .. }
            | Self::FfiBoundaryPanic { .. }
            | Self::InternalError { .. }
            | Self::EventError { .. }
            | Self::EventFailed { .. }
            | Self::LloSchedulingError { .. }
            | Self::LockPoisoned { .. }
            | Self::DmaRingSubmissionError { .. }
            | Self::PatternFusionError { .. }
            | Self::SparseCoreDispatchFailed { .. }
            | Self::AutotuneFailure { .. }
            | Self::SymbolExportManifestError(_)
            | Self::HardwareAsicTrapError(_) => PjrtErrorCode::Internal,
            Self::HardwareIoError { .. }
            | Self::EventFdError { .. }
            | Self::SysfsDiscoveryFailed { .. }
            | Self::IoctlFailed { .. }
            | Self::VfioIommuError { .. }
            | Self::IciRoutingError { .. }
            | Self::HibSequencerHandshakeFailed { .. }
            | Self::FirmwareTraceReplayMismatch(_)
            | Self::PostFlrMicrocodeHandshakeFailed(_)
            | Self::MicrocodeFirmwareDiscoveryError(_)
            | Self::IciOpticalLinkError { .. }
            | Self::IciHardwareRingCollectiveError(_)
            | Self::OpticalRdmaPodCollectiveError(_)
            | Self::OpticalOcsTopologyReconfigError(_)
            | Self::HardwarePmuTelemetryError(_)
            | Self::PmuSiliconRingCalibrationError(_)
            | Self::AuthenticatedHibFirmwareError(_)
            | Self::HibCommandRingInterruptError(_)
            | Self::SparseCoreHardwareDoorbellError(_)
            | Self::P2pDmaBufTransferError(_)
            | Self::RdmaNicDmaBufRegistrationError(_)
            | Self::ExternalPjrtProxyLoadFailed(_)
            | Self::VfioContainerAttachError(_)
            | Self::VfioRegionMapError(_)
            | Self::PhysicalHibBringUpError(_)
            | Self::PhysicalHbmDmaEngineError(_)
            | Self::PhysicalIciFabricError(_)
            | Self::IoError { .. }
            | Self::IoFailed(_) => PjrtErrorCode::Unavailable,
        }
    }

    /// Maps this [`LibTpuError`] to its corresponding [`PjrtErrorCode`].
    #[must_use]
    pub const fn pjrt_code(&self) -> PjrtErrorCode {
        self.error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`PjrtErrorCode`].
    #[must_use]
    pub const fn pjrt_error_code(&self) -> PjrtErrorCode {
        self.error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`AbseilStatusCode`].
    #[must_use]
    pub const fn abseil_code(&self) -> AbseilStatusCode {
        self.error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`AbseilStatusCode`].
    #[must_use]
    pub const fn abseil_status_code(&self) -> AbseilStatusCode {
        self.error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`LibtpuSdkErrorCode`].
    #[must_use]
    pub const fn sdk_code(&self) -> LibtpuSdkErrorCode {
        self.sdk_error_code()
    }

    /// Maps this [`LibTpuError`] to its corresponding [`LibtpuSdkErrorCode`].
    #[must_use]
    pub const fn sdk_error_code(&self) -> LibtpuSdkErrorCode {
        LibtpuSdkErrorCode::from_pjrt_code(self.error_code())
    }

    /// Returns the raw 32-bit signed C status code (`PJRT_Error_Code` / `TpuStatus` discriminant).
    #[must_use]
    pub const fn to_c_status_code(&self) -> i32 {
        self.error_code().as_raw()
    }

    /// Maps this [`LibTpuError`] to its corresponding `tensorflow::error::Code` (`0..=16`).
    #[must_use]
    pub const fn tensorflow_error_code(&self) -> i32 {
        self.error_code().as_raw()
    }

    /// Maps this [`LibTpuError`] to its corresponding `xla::megascale::runtime::external::MegaScaleRuntimeError`
    /// hang/fault category (`0` = None, `1` = Timeout, `2` = `NoProgress` / Collective Fault, `3` = Hardware / Transport Fault).
    #[must_use]
    pub const fn megascale_error_type(&self) -> i32 {
        match self {
            Self::MegascaleBarrierTimeout { .. }
            | Self::SyncFlagTimeout { .. }
            | Self::HardwareRingTimeout { .. }
            | Self::HardwareTimeout { .. }
            | Self::ClockIslandUngateTimeout { .. }
            | Self::OpticalSerdesTrainingTimeout(_)
            | Self::SparseCoreSiliconQueueTimeout(_)
            | Self::SparseCoreAsyncOverlapSyncError(_)
            | Self::MultiHostPodCollectiveRendezvousError(_) => 1,
            Self::MegascaleRuntimeFault { error_type, .. } => *error_type,
            Self::CollectiveError { .. }
            | Self::DevicePoisoned { .. }
            | Self::MegascaleDigestDecodeError { .. }
            | Self::IciRoutingError { .. }
            | Self::IciHardwareRingCollectiveError(_)
            | Self::OpticalRdmaPodCollectiveError(_)
            | Self::OpticalOcsTopologyReconfigError(_)
            | Self::PhysicalIciFabricError(_) => 2,
            Self::HardwareFault { .. }
            | Self::EccUncorrectableFault { .. }
            | Self::HardwareIoError { .. }
            | Self::IoctlFailed { .. }
            | Self::VfioIommuError { .. }
            | Self::HibSequencerHandshakeFailed { .. }
            | Self::FirmwareTraceReplayMismatch(_)
            | Self::PostFlrMicrocodeHandshakeFailed(_)
            | Self::MicrocodeFirmwareDiscoveryError(_)
            | Self::AuthenticatedHibFirmwareError(_)
            | Self::PreUngatedSiliconLeaseError(_)
            | Self::HugepageH2dStagingError(_)
            | Self::VfioBar2P2pPinningError(_)
            | Self::P2pDmaBufTransferError(_)
            | Self::RdmaNicDmaBufRegistrationError(_)
            | Self::DmaRingSubmissionError { .. }
            | Self::IciOpticalLinkError { .. }
            | Self::SparseCoreDispatchFailed { .. }
            | Self::SparseCoreCooDmaQueueError(_)
            | Self::SparseCoreSpmemOverlapError(_)
            | Self::SparseCoreHardwareDoorbellError(_)
            | Self::HibCommandRingInterruptError(_)
            | Self::PcieAcsP2pTopologyError(_)
            | Self::HardwarePmuTelemetryError(_)
            | Self::PmuSiliconRingCalibrationError(_)
            | Self::MultiSlicePtpClockSyncError(_)
            | Self::MultiHostXSpaceMergeError(_)
            | Self::VfioContainerAttachError(_)
            | Self::VfioRegionMapError(_)
            | Self::PhysicalHibBringUpError(_)
            | Self::PhysicalHbmDmaEngineError(_)
            | Self::HardwareAsicTrapError(_) => 3,
            _ => 0,
        }
    }

    /// Converts this [`LibTpuError`] into a wire-compatible [`crate::proto::MegaScaleRuntimeErrorProto`].
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn to_megascale_runtime_error_proto(&self) -> crate::proto::MegaScaleRuntimeErrorProto {
        let (slice_id, task_id, error_type, hang_type, msg) = match self {
            Self::MegascaleRuntimeFault {
                slice_id,
                task_id,
                error_type,
                hang_error_type,
                message,
            } => (
                *slice_id,
                *task_id,
                *error_type,
                *hang_error_type,
                message.clone(),
            ),
            Self::MegascaleBarrierTimeout { slice_id, .. } => {
                (*slice_id, 0, 1, 1, self.to_string())
            }
            _ => {
                let et = if self.megascale_error_type() == 1 {
                    1
                } else {
                    2
                };
                (0, 0, et, i32::from(et == 1), self.to_string())
            }
        };
        crate::proto::MegaScaleRuntimeErrorProto {
            error_type,
            error_message: msg,
            estimated_start_time_ms: 0,
            runtime_state: None,
            triggering_launch_id: slice_id,
            hostname: format!("tpu-slice{slice_id}-worker{task_id}"),
            job_name: String::from("megascale_worker"),
            task_id,
            event_id: u64::try_from(task_id.max(0)).unwrap_or(0),
            unrecoverable_error_type: i32::from(error_type == 2),
            runtime_error_id: 1,
            hang_error_type: hang_type,
            ..crate::proto::MegaScaleRuntimeErrorProto::default()
        }
    }

    /// Converts a [`crate::proto::MegaScaleRuntimeErrorProto`] back into `Ok(())` (`error_type == 0`)
    /// or [`LibTpuError::MegascaleRuntimeFault`].
    ///
    /// # Arguments
    ///
    /// * `proto` - Wire-decoded `MegaScaleRuntimeErrorProto`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MegascaleRuntimeFault`] if `proto.error_type != 0`.
    pub fn from_megascale_runtime_error_proto(
        proto: &crate::proto::MegaScaleRuntimeErrorProto,
    ) -> Result<(), Self> {
        if proto.error_type == 0 {
            return Ok(());
        }
        Err(Self::MegascaleRuntimeFault {
            slice_id: proto.triggering_launch_id,
            task_id: proto.task_id,
            error_type: proto.error_type,
            hang_error_type: proto.hang_error_type,
            message: proto.error_message.clone(),
        })
    }

    /// Converts this [`LibTpuError`] into a lossless `tensorflow.StatusProto` carrying its
    /// status code, diagnostic message, and wire-encoded `PJRT_Error_ForEachPayload` dictionary.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn to_status_proto(&self) -> crate::proto::StatusProto {
        use crate::proto::ProtoSchemaMessage as _;
        let mut payload_map = std::collections::BTreeMap::new();
        for p in self.payloads() {
            payload_map.insert(p.key, p.value);
        }
        if matches!(
            self,
            Self::MegascaleRuntimeFault { .. }
                | Self::MegascaleBarrierTimeout { .. }
                | Self::CollectiveError { .. }
        ) {
            payload_map.insert(
                String::from(
                    "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
                ),
                self.to_megascale_runtime_error_proto().encode_proto(),
            );
        }
        crate::proto::StatusProto {
            code: self.tensorflow_error_code(),
            message: self.to_string(),
            payload: payload_map,
        }
    }

    /// Converts a `tensorflow.StatusProto` losslessly back into `Ok(())` (`code == 0`) or [`LibTpuError`].
    ///
    /// # Arguments
    ///
    /// * `status` - Wire-decoded `tensorflow.StatusProto`.
    ///
    /// # Errors
    ///
    /// Returns the reconstructed [`LibTpuError`] when `status.code != 0`.
    pub fn from_status_proto(status: &crate::proto::StatusProto) -> Result<(), Self> {
        use crate::proto::ProtoSchemaMessage as _;
        if status.code == 0 {
            return Ok(());
        }
        if let Some(sil_bytes) = status
            .payload
            .get("type.googleapis.com/libtpu.ext.deepsea.SiliconErrorEnvelopeProto")
            && let Ok(env_proto) = crate::proto::SiliconErrorEnvelopeProto::decode_proto(sil_bytes)
            && let Some(reconstructed) = Self::from_silicon_error_envelope_proto(&env_proto)
        {
            return Err(reconstructed);
        }
        if let Some(ms_bytes) = status
            .payload
            .get("type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError")
            && let Ok(ms_proto) = crate::proto::MegaScaleRuntimeErrorProto::decode_proto(ms_bytes)
            && ms_proto.error_type != 0
        {
            return Self::from_megascale_runtime_error_proto(&ms_proto);
        }
        Err(Self::CoordinationServiceError {
            rpc_method: "StatusProto",
            task_id: 0,
            status_code: status.code,
            message: status.message.clone(),
        })
    }

    /// Returns the high-level semantic subsystem category for this [`LibTpuError`].
    #[must_use]
    pub const fn category(&self) -> &'static str {
        match self.error_code() {
            PjrtErrorCode::InvalidArgument | PjrtErrorCode::OutOfRange => "validation",
            PjrtErrorCode::NotFound => "lookup",
            PjrtErrorCode::FailedPrecondition | PjrtErrorCode::AlreadyExists => "state",
            PjrtErrorCode::ResourceExhausted => "memory",
            PjrtErrorCode::DeadlineExceeded => "timeout",
            PjrtErrorCode::Unavailable => "io",
            PjrtErrorCode::Unimplemented => "abi",
            _ => "runtime",
        }
    }

    /// Returns `true` if the operation that produced this [`LibTpuError`] is transient and retriable.
    #[must_use]
    pub const fn is_retriable(&self) -> bool {
        matches!(
            self.error_code(),
            PjrtErrorCode::Unavailable | PjrtErrorCode::DeadlineExceeded
        )
    }

    /// Returns structured diagnostic [`ErrorPayload`] entries for `PJRT_Error_ForEachPayload`.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn payloads(&self) -> Vec<ErrorPayload> {
        let mut out = vec![
            ErrorPayload::new(
                String::from("type.googleapis.com/xla.TpuErrorPayload"),
                self.to_string().into_bytes(),
            ),
            ErrorPayload::new(
                String::from("type.googleapis.com/xla.StatusCode"),
                self.error_code().to_string().into_bytes(),
            ),
        ];
        match self {
            Self::MegascaleBarrierTimeout {
                slice_id,
                barrier_id,
            } => {
                out.push(ErrorPayload::new(
                    String::from(
                        "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
                    ),
                    format!("slice_id={slice_id},barrier_id={barrier_id}").into_bytes(),
                ));
            }
            Self::CollectiveError {
                communicator_id,
                op_name,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from(
                        "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
                    ),
                    format!("communicator_id={communicator_id},op={op_name},reason={reason}")
                        .into_bytes(),
                ));
            }
            Self::CompilationFailed { reason }
            | Self::HloParseError { reason, .. }
            | Self::StableHloParseError { reason } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    reason.as_bytes().to_vec(),
                ));
            }
            Self::PhaseCompilationFailed { phase_name, reason } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!("phase={phase_name}:{reason}").into_bytes(),
                ));
            }
            Self::HloVerificationError {
                instruction_name,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!("instruction={instruction_name}:{reason}").into_bytes(),
                ));
            }
            Self::HardwareFault {
                device_id,
                status_csr,
                fault_description,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareFaultPayload"),
                    format!("device={device_id},csr={status_csr:#x},fault={fault_description}")
                        .into_bytes(),
                ));
            }
            Self::DmaAlignmentError {
                address,
                required_alignment,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!("address={address:#x},align={required_alignment}").into_bytes(),
                ));
            }
            Self::ProtoSchemaDriftError {
                message_type,
                field_name,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.ProtoSchemaDriftPayload"),
                    format!("message={message_type},field={field_name},reason={reason}")
                        .into_bytes(),
                ));
            }
            Self::HibSequencerHandshakeFailed {
                device_id,
                generation,
                hib_status_csr,
                pll_lock_csr,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={device_id},gen={generation},hib={hib_status_csr:#x},pll={pll_lock_csr:#x},reason={reason}"
                    )
                    .into_bytes(),
                ));
            }
            Self::ClockIslandUngateTimeout {
                device_id,
                island_mask,
                observed_mask,
                timeout_ms,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={device_id},expected={island_mask:#x},observed={observed_mask:#x},timeout_ms={timeout_ms}"
                    )
                    .into_bytes(),
                ));
            }
            Self::DmaRingSubmissionError {
                device_id,
                queue_index,
                head,
                tail,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={device_id},queue={queue_index},head={head},tail={tail},reason={reason}"
                    )
                    .into_bytes(),
                ));
            }
            Self::PatternFusionError {
                pass_name,
                computation_name,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!("pass={pass_name},comp={computation_name}:{reason}").into_bytes(),
                ));
            }
            Self::SimdKernelShapeMismatch {
                kernel_name,
                expected_bytes,
                actual_bytes,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSimdKernelPayload"),
                    format!(
                        "kernel={kernel_name},expected_bytes={expected_bytes},actual_bytes={actual_bytes}"
                    )
                    .into_bytes(),
                ));
            }
            Self::IciOpticalLinkError {
                chip_id,
                port_index,
                link_status_csr,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "chip={chip_id},port={port_index},csr={link_status_csr:#x},reason={reason}"
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreDispatchFailed {
                device_id,
                subcore_id,
                status_csr,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareFaultPayload"),
                    format!(
                        "device={device_id},subcore={subcore_id},csr={status_csr:#x},reason={reason}"
                    )
                    .into_bytes(),
                ));
            }
            Self::AutotuneFailure {
                program_name,
                candidate_count,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!("autotune={program_name},candidates={candidate_count}:{reason}")
                        .into_bytes(),
                ));
            }
            Self::ExternalPjrtProxyLoadFailed(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.PjrtExternalProxyPayload"),
                    format!(
                        "library={},symbol={},reason={}",
                        detail.library_path, detail.symbol_name, detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::AbiVersionMismatch(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.PjrtAbiVersionPayload"),
                    format!(
                        "component={},expected={},observed={},reason={}",
                        detail.component,
                        detail.expected_version,
                        detail.observed_version,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MegascaleDigestDecodeError {
                callback_id,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/libtpu.sdk.debug.MegascaleErrorDigestEvent"),
                    format!("callback_id={callback_id},reason={reason}").into_bytes(),
                ));
            }
            Self::StepwatchConfigError { field, reason } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.tools.stepwatch.StepwatchConfig"),
                    format!("field={field},reason={reason}").into_bytes(),
                ));
            }
            Self::FrameworkInteropError {
                framework,
                operation,
                reason,
            } => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.FrameworkInteropPayload"),
                    format!("framework={framework},op={operation},reason={reason}").into_bytes(),
                ));
            }
            Self::FirmwareTraceReplayMismatch(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},step={},mmio={:#x},expected={:#x},observed={:#x},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.step_index,
                        detail.mmio_offset,
                        detail.expected_mask,
                        detail.observed_value,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::OpticalSerdesTrainingTimeout(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "chip={},port={},pcs_csr={:#x},fec_uncorrectable={},timeout_ms={}",
                        detail.chip_id,
                        detail.port_id,
                        detail.pcs_status_csr,
                        detail.fec_uncorrectable_count,
                        detail.timeout_ms
                    )
                    .into_bytes(),
                ));
            }
            Self::BufferDonationAliasConflict(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.PjrtBufferDonationPayload"),
                    format!(
                        "executable={},param={},output={},reason={}",
                        detail.executable_name,
                        detail.input_parameter_index,
                        detail.output_index,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::FlashAttentionTilingError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "flash_attention={},q_heads={},kv_heads={},head_dim={},reason={}",
                        detail.computation_name,
                        detail.num_q_heads,
                        detail.num_kv_heads,
                        detail.head_dim,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::NumaWorkerTopologyError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHostTopologyPayload"),
                    format!(
                        "numa_node={},requested_workers={},cpulist={},reason={}",
                        detail.numa_node,
                        detail.requested_workers,
                        detail.cpulist_raw,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::EmbeddingScatterBoundsError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCoreScatterPayload"),
                    format!(
                        "table_rows={},feature_width={},index={},reason={}",
                        detail.table_rows,
                        detail.feature_width,
                        detail.offending_index,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PostFlrMicrocodeHandshakeFailed(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},flr={},hib_fw={:#x},pxc_gate={:#x},digest={},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.flr_state,
                        detail.hib_fw_status_csr,
                        detail.pxc_clock_gate_csr,
                        detail.expected_digest_hex,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::HugepageH2dStagingError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={},bytes={},channels={},align={},errno={:?},reason={}",
                        detail.device_id,
                        detail.requested_bytes,
                        detail.channel_count,
                        detail.alignment_bytes,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::IciHardwareRingCollectiveError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "collective={},epoch={},local_chip={},peer_chip={},sflag={},dma_csr={:#x},reason={}",
                        detail.collective_kind,
                        detail.ring_epoch,
                        detail.local_chip_id,
                        detail.peer_chip_id,
                        detail.sync_flag_index,
                        detail.dma_status_csr,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreCooDmaQueueError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCoreScatterPayload"),
                    format!(
                        "device={},subcore={},rows={},nnz={},spmem_req={},spmem_cap={},reason={}",
                        detail.device_id,
                        detail.subcore_id,
                        detail.table_rows,
                        detail.batch_nnz,
                        detail.spmem_required_bytes,
                        detail.spmem_capacity_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MegatronTpFusionError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "megatron_tp={},degree={},hidden={},ffn={},reason={}",
                        detail.computation_name,
                        detail.shard_degree,
                        detail.hidden_size,
                        detail.intermediate_size,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SymbolExportManifestError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.PjrtAbiVersionPayload"),
                    format!(
                        "artifact={},unexpected={},missing={:?},reason={}",
                        detail.artifact_path,
                        detail.unexpected_symbol_count,
                        detail.missing_required_symbol,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VfioBar2P2pPinningError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={},group={},numa={},iova={:#x},bytes={},errno={:?},reason={}",
                        detail.device_id,
                        detail.iommu_group,
                        detail.numa_node,
                        detail.bar2_iova,
                        detail.length_bytes,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MicrocodeFirmwareDiscoveryError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},hib={:#x},paths={:?},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.hib_status_csr,
                        detail.searched_paths,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::AutodiffBackwardFusionError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "pass={},comp={},hidden={},seq={},reason={}",
                        detail.pass_name,
                        detail.computation_name,
                        detail.hidden_dim,
                        detail.sequence_len,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreSiliconQueueTimeout(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCoreScatterPayload"),
                    format!(
                        "device={},subcores={:#x},queue={},run_ctrl={:#x},sync={:#x},timeout_us={},reason={}",
                        detail.device_id,
                        detail.subcore_mask,
                        detail.queue_id,
                        detail.run_control_csr,
                        detail.sync_handshake_csr,
                        detail.timeout_us,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::OpticalRdmaPodCollectiveError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "slice={},host={},port={},pcs={:#x},vc={},fallback={},reason={}",
                        detail.slice_id,
                        detail.host_id,
                        detail.port_index,
                        detail.pcs_lock_flags,
                        detail.vc_channel,
                        detail.fallback_engaged,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::HardwarePmuTelemetryError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwarePmuPayload"),
                    format!(
                        "device={},domain={},csr={:#x},reason={}",
                        detail.device_id, detail.pmu_domain, detail.csr_offset, detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::AuthenticatedHibFirmwareError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},slot={},auth={:#x},pxc={:#x},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.firmware_slot,
                        detail.hib_auth_status_csr,
                        detail.pxc_clock_mask,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::AmxTileConfigurationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSimdKernelPayload"),
                    format!(
                        "xfeature={:#x},palette={},tmm{}={}x{}B,errno={:?},reason={}",
                        detail.xfeature_mask,
                        detail.palette_id,
                        detail.tile_reg,
                        detail.rows,
                        detail.bytes_per_row,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::P2pDmaBufTransferError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={},fd={},bar2={:#x},bytes={},p2p={},errno={:?},reason={}",
                        detail.device_id,
                        detail.dmabuf_fd,
                        detail.bar2_offset,
                        detail.transfer_bytes,
                        detail.p2p_distance_class,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MlirDenseResourceBorrowError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "resource={},expected={},actual={},align={},reason={}",
                        detail.resource_key,
                        detail.expected_bytes,
                        detail.actual_bytes,
                        detail.alignment_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreSpmemOverlapError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCoreScatterPayload"),
                    format!(
                        "device={},subcores={:#x},spmem={:#x},tc_sflag={},sc_sflag={},rows={},reason={}",
                        detail.device_id,
                        detail.subcore_mask,
                        detail.spmem_offset,
                        detail.tc_sync_flag,
                        detail.sc_sync_flag,
                        detail.table_rows,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::OpticalOcsTopologyReconfigError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "slice={},hosts={},ocs={},coords={:?},pcs={:#x},reason={}",
                        detail.slice_id,
                        detail.num_hosts,
                        detail.ocs_switch_id,
                        detail.broken_link_coords,
                        detail.serdes_pcs_flags,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VpuSubnormalCharacterizationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVpuPrecisionPayload"),
                    format!(
                        "gen={},op={},bits={:#x},ulp={},max_ulp={},reason={}",
                        detail.generation,
                        detail.opcode_name,
                        detail.input_bits,
                        detail.observed_ulp_delta,
                        detail.max_allowed_ulp,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PmuSiliconRingCalibrationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwarePmuPayload"),
                    format!(
                        "device={},domain={},csr={:#x},pll_khz={},watermark={},reason={}",
                        detail.device_id,
                        detail.pmu_domain,
                        detail.ring_csr_offset,
                        detail.pll_frequency_khz,
                        detail.watermark_slots,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::HibCommandRingInterruptError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareFaultPayload"),
                    format!(
                        "device={},core={},head={},tail={},efd={},devsta={:#x},reason={}",
                        detail.device_id,
                        detail.core_id,
                        detail.ring_head,
                        detail.ring_tail,
                        detail.eventfd_raw,
                        detail.pcie_devsta_bits,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PcieAcsP2pTopologyError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "src={},dst={},switch={:?},acs={:#x},iommu={},reason={}",
                        detail.source_bdf,
                        detail.target_tpu_bdf,
                        detail.switch_bdf,
                        detail.acs_ctrl_reg,
                        detail.iommu_group,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SafetensorsCheckpointFormatError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "file={},hdr={},tensor={},expected={},actual={},reason={}",
                        detail.file_path,
                        detail.header_len_bytes,
                        detail.tensor_name,
                        detail.expected_bytes,
                        detail.actual_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::StreamingMlirParameterIngestError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "resource={},chunk={},offset={},total={},reason={}",
                        detail.resource_name,
                        detail.chunk_index,
                        detail.byte_offset,
                        detail.total_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::WholeStepTrainingDonationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDonationPayload"),
                    format!(
                        "framework={},hidden_dim={},param={},opt={},reason={}",
                        detail.framework,
                        detail.hidden_dim,
                        detail.param_slot,
                        detail.optimizer_state_slot,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreHardwareDoorbellError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCorePayload"),
                    format!(
                        "device={},sc={},v={},depth={},banks={:#x},reason={}",
                        detail.device_id,
                        detail.subcore_id,
                        detail.descriptor_version,
                        detail.queue_depth,
                        detail.spmem_bank_mask,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::IronwoodMxBlockScaleError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVpuPrecisionPayload"),
                    format!(
                        "elem={},scale={},block={},k={},shape={:?},reason={}",
                        detail.element_dtype,
                        detail.scale_dtype,
                        detail.block_size,
                        detail.contraction_k,
                        detail.scale_shape,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MultiSlicePtpClockSyncError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwarePmuPayload"),
                    format!(
                        "slice={},host={},offset_ns={},budget_ns={},ocs_epoch={},reason={}",
                        detail.slice_id,
                        detail.host_id,
                        detail.ptp_offset_ns,
                        detail.max_allowed_skew_ns,
                        detail.ocs_epoch,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PreUngatedSiliconLeaseError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},vfio_fd={},socket={},hib_state={},reason={}",
                        detail.device_id,
                        detail.vfio_container_fd,
                        detail.lease_socket_path,
                        detail.observed_hib_state,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::RdmaNicDmaBufRegistrationError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "nic={},tpu_bdf={},fd={},bar2={:#x},len={},reason={}",
                        detail.nic_device_name,
                        detail.tpu_bdf,
                        detail.dmabuf_fd,
                        detail.bar2_offset,
                        detail.length_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::OrbaxOcdbtCheckpointFormatError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "manifest={},array={},chunk={},expected={},actual={},reason={}",
                        detail.manifest_path,
                        detail.array_key,
                        detail.chunk_index,
                        detail.expected_bytes,
                        detail.actual_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::FusedBackwardAdamWTileError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "schedule={},m={},k={},n={},master={},reason={}",
                        detail.schedule_kind,
                        detail.batch_m,
                        detail.hidden_k,
                        detail.hidden_n,
                        detail.master_dtype,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::SparseCoreAsyncOverlapSyncError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuSparseCorePayload"),
                    format!(
                        "device={},subcores={:#x},tc_ready={},sc_done={},rows={},reason={}",
                        detail.device_id,
                        detail.subcore_mask,
                        detail.tc_ready_flag,
                        detail.sc_done_flag,
                        detail.table_rows,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MultiHostPodCollectiveRendezvousError(detail) => {
                out.push(ErrorPayload::new(
                    String::from(
                        "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
                    ),
                    format!(
                        "sku={},host={}/{},chips={},op={},reason={}",
                        detail.slice_sku,
                        detail.host_id,
                        detail.host_count,
                        detail.chip_count,
                        detail.collective_op,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::IronwoodHardwareSiliconParityError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVpuPrecisionPayload"),
                    format!(
                        "workload={},mx={},block={},diff={},max={},reason={}",
                        detail.workload_name,
                        detail.mx_format,
                        detail.block_size,
                        detail.observed_max_diff_repr,
                        detail.allowed_max_diff_repr,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::MultiHostXSpaceMergeError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwarePmuPayload"),
                    format!(
                        "slice={},hosts={},skew_ns={},budget_ns={},reason={}",
                        detail.pod_slice_id,
                        detail.participating_hosts,
                        detail.worst_skew_ns,
                        detail.budget_skew_ns,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VfioContainerAttachError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVfioAttachPayload"),
                    format!(
                        "device={},group={},bdf={},step={},errno={:?},reason={}",
                        detail.device_id,
                        detail.iommu_group,
                        detail.pci_bdf,
                        detail.handshake_step,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::VfioRegionMapError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuVfioRegionPayload"),
                    format!(
                        "device={},region={},offset={:#x},size={:#x},errno={:?},reason={}",
                        detail.device_id,
                        detail.region_index,
                        detail.region_offset,
                        detail.region_size,
                        detail.os_errno,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PhysicalHibBringUpError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareSequencerPayload"),
                    format!(
                        "device={},gen={},stage={},csr={:#x},expected={:#x},observed={:#x},reason={}",
                        detail.device_id,
                        detail.generation,
                        detail.bringup_stage,
                        detail.csr_offset,
                        detail.expected_mask,
                        detail.observed_csr,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PhysicalHbmDmaEngineError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuDmaErrorPayload"),
                    format!(
                        "device={},queue={},dir={},iova={:#x},hbm={:#x},status={:#x},reason={}",
                        detail.device_id,
                        detail.queue_index,
                        detail.direction,
                        detail.host_iova,
                        detail.physical_hbm_addr,
                        detail.dma_status_csr,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::DeepseaHardwareIsaEncodeError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/tensorflow.tpu.CompilationResultProto"),
                    format!(
                        "isa={},pc={},slot={},field={},val={:#x},reason={}",
                        detail.isa_family,
                        detail.bundle_pc,
                        detail.slot_name,
                        detail.field_name,
                        detail.offending_value,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::ExecutableRelocationSegmentError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuExecutableRelocationPayload"),
                    format!(
                        "seg={},abi={},hbm={:#x},bytes={:#x},reason={}",
                        detail.segment_kind,
                        detail.observed_base_abi,
                        detail.hbm_offset,
                        detail.segment_bytes,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::HardwareAsicTrapError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuHardwareFaultPayload"),
                    format!(
                        "device={},core={},pc={:#x},csr={:#x},op={},reason={}",
                        detail.device_id,
                        detail.core_label,
                        detail.faulting_pc,
                        detail.error_data_csr,
                        detail.hlo_op_name,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            Self::PhysicalIciFabricError(detail) => {
                out.push(ErrorPayload::new(
                    String::from("type.googleapis.com/xla.TpuIciLinkPayload"),
                    format!(
                        "chip={},port={},peer={},pcs={:#x},fec={},reason={}",
                        detail.chip_id,
                        detail.port_id,
                        detail.peer_chip_id,
                        detail.pcs_status_csr,
                        detail.uncorrectable_fec_errors,
                        detail.reason
                    )
                    .into_bytes(),
                ));
            }
            _ => {}
        }
        if let Some(sil_env) = self.to_silicon_error_envelope_proto() {
            use crate::proto::ProtoSchemaMessage as _;
            out.push(ErrorPayload::new(
                String::from("type.googleapis.com/libtpu.ext.deepsea.SiliconErrorEnvelopeProto"),
                sil_env.encode_proto(),
            ));
        }
        out
    }

    /// Returns `true` if this error represents a predetermined device execution error
    /// (`PJRT_TpuExecutable_IsPredeterminedError`).
    #[must_use]
    pub const fn is_predetermined_error(&self) -> bool {
        matches!(
            self,
            Self::DevicePoisoned { .. }
                | Self::BufferDeleted { .. }
                | Self::ExecutableDeleted { .. }
        )
    }

    /// Returns `true` if this error represents a collective or transfer cancellation placeholder
    /// (`PJRT_TpuExecutable_IsCancellationPlaceholderError`).
    #[must_use]
    pub const fn is_cancellation_placeholder_error(&self) -> bool {
        matches!(
            self,
            Self::AsyncTransferError { .. } | Self::EventError { .. } | Self::EventFailed { .. }
        )
    }

    /// Constructs a [`LibTpuError::DeviceNotFound`] from a strongly-typed [`crate::types::DeviceId`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Strongly-typed missing device identifier.
    #[must_use]
    pub const fn device_not_found(device_id: crate::types::DeviceId) -> Self {
        Self::DeviceNotFound {
            device_id: device_id.0,
        }
    }

    /// Constructs a [`LibTpuError::MemorySpaceNotFound`] from a strongly-typed [`crate::types::MemorySpaceId`].
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Strongly-typed missing memory space identifier.
    #[must_use]
    pub const fn memory_space_not_found(memory_id: crate::types::MemorySpaceId) -> Self {
        Self::MemorySpaceNotFound {
            memory_id: memory_id.0,
        }
    }

    /// Constructs a [`LibTpuError::InvalidDeviceAddress`] from a strongly-typed [`crate::types::DeviceAddress`].
    ///
    /// # Arguments
    ///
    /// * `address` - Strongly-typed invalid HBM device address.
    #[must_use]
    pub const fn invalid_device_address(address: crate::types::DeviceAddress) -> Self {
        Self::InvalidDeviceAddress { address: address.0 }
    }

    /// Constructs a [`LibTpuError::OutOfMemory`] from strongly-typed [`crate::types::ByteSize`] quantities.
    ///
    /// # Arguments
    ///
    /// * `requested` - Requested allocation byte size.
    /// * `available` - Available device memory byte size.
    #[must_use]
    pub const fn out_of_memory(
        requested: crate::types::ByteSize,
        available: crate::types::ByteSize,
    ) -> Self {
        Self::OutOfMemory {
            requested_bytes: requested.0,
            available_bytes: available.0,
        }
    }

    /// Constructs a [`LibTpuError::BufferDeleted`] from a strongly-typed [`crate::types::BufferId`].
    ///
    /// # Arguments
    ///
    /// * `buffer_id` - Strongly-typed deleted buffer identifier.
    #[must_use]
    pub const fn buffer_deleted(buffer_id: crate::types::BufferId) -> Self {
        Self::BufferDeleted {
            buffer_id: buffer_id.0,
        }
    }

    /// Constructs a [`LibTpuError::AliasAlreadyFulfilled`] from a strongly-typed [`crate::types::BufferId`].
    ///
    /// # Arguments
    ///
    /// * `buffer_id` - Strongly-typed alias buffer identifier.
    #[must_use]
    pub const fn alias_already_fulfilled(buffer_id: crate::types::BufferId) -> Self {
        Self::AliasAlreadyFulfilled {
            buffer_id: buffer_id.0,
        }
    }

    /// Constructs a [`LibTpuError::ExecutableDeleted`] from a strongly-typed [`crate::types::ExecutableId`].
    ///
    /// # Arguments
    ///
    /// * `executable_id` - Strongly-typed deleted executable identifier.
    #[must_use]
    pub const fn executable_deleted(executable_id: crate::types::ExecutableId) -> Self {
        Self::ExecutableDeleted {
            executable_id: executable_id.0,
        }
    }

    /// Constructs a [`LibTpuError::HostNotFound`] from a strongly-typed [`crate::types::HostId`].
    ///
    /// # Arguments
    ///
    /// * `host_id` - Strongly-typed missing host identifier.
    #[must_use]
    pub const fn host_not_found(host_id: crate::types::HostId) -> Self {
        Self::HostNotFound { host_id: host_id.0 }
    }

    /// Constructs a [`LibTpuError::EventError`] from a strongly-typed [`crate::types::EventId`].
    ///
    /// # Arguments
    ///
    /// * `event_id` - Strongly-typed failed event identifier.
    /// * `reason` - Failure reason message.
    #[must_use]
    pub const fn event_error(event_id: crate::types::EventId, reason: String) -> Self {
        Self::EventError {
            event_id: event_id.0,
            reason,
        }
    }

    /// Constructs a [`LibTpuError::CallbackNotFound`] from a strongly-typed [`crate::types::CallbackId`].
    ///
    /// # Arguments
    ///
    /// * `callback_id` - Strongly-typed missing callback identifier.
    #[must_use]
    pub const fn callback_not_found(callback_id: crate::types::CallbackId) -> Self {
        Self::CallbackNotFound {
            callback_id: callback_id.0,
        }
    }

    /// Constructs a [`LibTpuError::CollectiveError`] from a strongly-typed [`crate::types::CommunicatorId`].
    ///
    /// # Arguments
    ///
    /// * `communicator_id` - Strongly-typed collective communicator identifier.
    /// * `op_name` - Collective operation name.
    /// * `reason` - Failure diagnostic string.
    #[must_use]
    pub const fn collective_error(
        communicator_id: crate::types::CommunicatorId,
        op_name: &'static str,
        reason: String,
    ) -> Self {
        Self::CollectiveError {
            communicator_id: communicator_id.0,
            op_name,
            reason,
        }
    }

    /// Constructs a [`LibTpuError::ExternalPjrtProxyLoadFailed`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `library_path` - Path configured in `PJRT_TPU_LIBRARY_PATH`.
    /// * `symbol_name` - Dynamic C symbol name being resolved.
    /// * `reason` - Human-readable `dlopen` / `dlsym` or loop-guard failure reason.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn external_pjrt_proxy_load_failed(
        library_path: String,
        symbol_name: &'static str,
        reason: String,
    ) -> Self {
        Self::ExternalPjrtProxyLoadFailed(Box::new(ExternalPjrtProxyLoadDetail {
            library_path,
            symbol_name,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::AbiVersionMismatch`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `component` - Static ABI subsystem identifier.
    /// * `expected_version` - Expected version string.
    /// * `observed_version` - Observed version string.
    /// * `reason` - Compatibility diagnostic explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn abi_version_mismatch(
        component: &'static str,
        expected_version: String,
        observed_version: String,
        reason: String,
    ) -> Self {
        Self::AbiVersionMismatch(Box::new(AbiVersionMismatchDetail {
            component,
            expected_version,
            observed_version,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::FirmwareTraceReplayMismatch`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `generation` - Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `step_index` - Zero-based firmware trace step index.
    /// * `mmio_offset` - BAR0/BAR2 MMIO byte offset probed.
    /// * `expected_mask` - Expected status bitmask.
    /// * `observed_value` - Observed 64-bit register value.
    /// * `reason` - Diagnostic divergence explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn firmware_trace_replay_mismatch(
        device_id: u32,
        generation: &'static str,
        step_index: u32,
        mmio_offset: u64,
        expected_mask: u64,
        observed_value: u64,
        reason: String,
    ) -> Self {
        Self::FirmwareTraceReplayMismatch(Box::new(FirmwareTraceReplayMismatchDetail {
            device_id,
            generation,
            step_index,
            mmio_offset,
            expected_mask,
            observed_value,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::OpticalSerdesTrainingTimeout`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `chip_id` - Physical global chip identifier.
    /// * `port_id` - Physical ICI torus port index (`0..6`).
    /// * `pcs_status_csr` - Observed BAR0 PCS/PMA status CSR word.
    /// * `fec_uncorrectable_count` - Uncorrectable FEC symbol error counter.
    /// * `timeout_ms` - Training deadline in milliseconds.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn optical_serdes_training_timeout(
        chip_id: u32,
        port_id: u8,
        pcs_status_csr: u64,
        fec_uncorrectable_count: u32,
        timeout_ms: u64,
    ) -> Self {
        Self::OpticalSerdesTrainingTimeout(Box::new(OpticalSerdesTrainingDetail {
            chip_id,
            port_id,
            pcs_status_csr,
            fec_uncorrectable_count,
            timeout_ms,
        }))
    }

    /// Constructs a [`LibTpuError::BufferDonationAliasConflict`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `executable_name` - Compiled PJRT executable name.
    /// * `input_parameter_index` - Zero-based donated input parameter index.
    /// * `output_index` - Zero-based aliased output slot index.
    /// * `reason` - Conflict diagnostic message.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn buffer_donation_alias_conflict(
        executable_name: String,
        input_parameter_index: usize,
        output_index: usize,
        reason: String,
    ) -> Self {
        Self::BufferDonationAliasConflict(Box::new(BufferDonationConflictDetail {
            executable_name,
            input_parameter_index,
            output_index,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::FlashAttentionTilingError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `computation_name` - MLIR / HLO computation name.
    /// * `num_q_heads` - Query head count.
    /// * `num_kv_heads` - Key/value head count.
    /// * `head_dim` - Per-head feature dimension.
    /// * `reason` - Tiling or VMEM scratchpad failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn flash_attention_tiling_error(
        computation_name: String,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        reason: String,
    ) -> Self {
        Self::FlashAttentionTilingError(Box::new(FlashAttentionTilingDetail {
            computation_name,
            num_q_heads,
            num_kv_heads,
            head_dim,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::NumaWorkerTopologyError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `numa_node` - Linux `sysfs` NUMA node index (`-1` when unspecified).
    /// * `requested_workers` - Requested worker thread count.
    /// * `cpulist_raw` - Raw CPU affinity list string.
    /// * `reason` - Topology diagnostic message.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn numa_worker_topology_error(
        numa_node: i32,
        requested_workers: usize,
        cpulist_raw: String,
        reason: String,
    ) -> Self {
        Self::NumaWorkerTopologyError(Box::new(NumaWorkerTopologyDetail {
            numa_node,
            requested_workers,
            cpulist_raw,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::EmbeddingScatterBoundsError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `table_rows` - Vocabulary row count of the embedding table.
    /// * `feature_width` - Embedding vector width per row.
    /// * `offending_index` - Out-of-bounds row index encountered.
    /// * `reason` - Bounds failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn embedding_scatter_bounds_error(
        table_rows: usize,
        feature_width: usize,
        offending_index: i64,
        reason: String,
    ) -> Self {
        Self::EmbeddingScatterBoundsError(Box::new(EmbeddingScatterBoundsDetail {
            table_rows,
            feature_width,
            offending_index,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical or physical TPU device ordinal.
    /// * `generation` - Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `flr_state` - Post-open / VFIO FLR reset classification string.
    /// * `hib_fw_status_csr` - Observed BAR0 HIB firmware status CSR word.
    /// * `pxc_clock_gate_csr` - Observed BAR0/BAR2 `PXC_CSRS` clock-gate CSR word.
    /// * `expected_digest_hex` - Expected lowercase hexadecimal `Blake3` microcode digest.
    /// * `reason` - Detailed post-FLR handshake failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn post_flr_microcode_handshake_failed(
        device_id: u32,
        generation: &'static str,
        flr_state: &'static str,
        hib_fw_status_csr: u64,
        pxc_clock_gate_csr: u64,
        expected_digest_hex: String,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PostFlrMicrocodeHandshakeDetail {
            device_id,
            generation,
            flr_state,
            hib_fw_status_csr,
            pxc_clock_gate_csr,
            expected_digest_hex,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::HugepageH2dStagingError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device ordinal.
    /// * `requested_bytes` - Total H2D staging byte size requested.
    /// * `channel_count` - Number of parallel H2D worker channels configured.
    /// * `alignment_bytes` - Required hugepage / DMA byte alignment.
    /// * `os_errno` - Optional OS `errno` value from `mmap` / `madvise` / `ioctl`.
    /// * `reason` - Detailed hugepage staging failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hugepage_h2d_staging_error(
        device_id: u32,
        requested_bytes: usize,
        channel_count: u16,
        alignment_bytes: usize,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(HugepageH2dStagingDetail {
            device_id,
            requested_bytes,
            channel_count,
            alignment_bytes,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::IciHardwareRingCollectiveError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `collective_kind` - Hardware ICI collective name (`"AllReduce"`, `"ReduceScatter"`, etc.).
    /// * `ring_epoch` - Monotonic ICI ring execution epoch identifier.
    /// * `local_chip_id` - Local participating TPU chip ordinal.
    /// * `peer_chip_id` - Peer TPU chip ordinal on the ICI ring.
    /// * `sync_flag_index` - Hardware `SyncFlag` register index awaited.
    /// * `dma_status_csr` - Observed BAR0/BAR2 `AsyncDmaSlot` ring status CSR value.
    /// * `reason` - Detailed hardware collective ring failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn ici_hardware_ring_collective_error(
        collective_kind: &'static str,
        ring_epoch: u64,
        local_chip_id: u32,
        peer_chip_id: u32,
        sync_flag_index: u32,
        dma_status_csr: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(IciHardwareRingCollectiveDetail {
            collective_kind,
            ring_epoch,
            local_chip_id,
            peer_chip_id,
            sync_flag_index,
            dma_status_csr,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreCooDmaQueueError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_id` - Physical `SparseCore` subcore index (`0..4`).
    /// * `table_rows` - Vocabulary row count of the target embedding table.
    /// * `batch_nnz` - Active non-zero lookup/update IDs in the current batch tile.
    /// * `spmem_required_bytes` - Scratchpad `SPMEM` bytes required by the unsplit tile.
    /// * `spmem_capacity_bytes` - Available `SPMEM` byte capacity on the subcore.
    /// * `reason` - Detailed COO/CSR sort-and-dedup DMA failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_core_coo_dma_queue_error(
        device_id: u32,
        subcore_id: u8,
        table_rows: usize,
        batch_nnz: usize,
        spmem_required_bytes: usize,
        spmem_capacity_bytes: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreCooDmaQueueDetail {
            device_id,
            subcore_id,
            table_rows,
            batch_nnz,
            spmem_required_bytes,
            spmem_capacity_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MegatronTpFusionError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `computation_name` - Enclosing MLIR / HLO computation name.
    /// * `shard_degree` - Tensor-parallel mesh shard degree (`1..=256`).
    /// * `hidden_size` - Model hidden dimension (`D`).
    /// * `intermediate_size` - `SwiGLU` / FFN intermediate projection dimension (`D_ff`).
    /// * `reason` - Detailed Megatron block fusion validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn megatron_tp_fusion_error(
        computation_name: String,
        shard_degree: u16,
        hidden_size: usize,
        intermediate_size: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MegatronTpFusionDetail {
            computation_name,
            shard_degree,
            hidden_size,
            intermediate_size,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SymbolExportManifestError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `artifact_path` - Path or identifier of the inspected shared library artifact.
    /// * `unexpected_symbol_count` - Count of unsanctioned leaked global symbols detected.
    /// * `missing_required_symbol` - First missing required ABI-gated Google or C11 SDK symbol.
    /// * `reason` - Detailed dynamic linker export audit diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn symbol_export_manifest_error(
        artifact_path: String,
        unexpected_symbol_count: usize,
        missing_required_symbol: Option<String>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SymbolExportManifestDetail {
            artifact_path,
            unexpected_symbol_count,
            missing_required_symbol,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VfioBar2P2pPinningError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `iommu_group` - Linux IOMMU group identifier (`0` on `Gasket`).
    /// * `numa_node` - Target host NUMA socket node (`-1` when uniform).
    /// * `bar2_iova` - Target BAR2 / IOVA base address requested.
    /// * `length_bytes` - Byte length of the hugepage BAR2 aperture window.
    /// * `os_errno` - Optional OS error code (`errno`).
    /// * `reason` - Detailed BAR2 hugepage pinning failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn vfio_bar2_p2p_pinning_error(
        device_id: u32,
        iommu_group: u32,
        numa_node: i32,
        bar2_iova: u64,
        length_bytes: usize,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VfioBar2P2pPinningDetail {
            device_id,
            iommu_group,
            numa_node,
            bar2_iova,
            length_bytes,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MicrocodeFirmwareDiscoveryError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `generation` - Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `searched_paths` - Host firmware search paths or mailbox slots inspected.
    /// * `hib_status_csr` - Observed BAR0 HIB firmware status CSR value.
    /// * `reason` - Detailed firmware discovery or authentication diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn microcode_firmware_discovery_error(
        device_id: u32,
        generation: &'static str,
        searched_paths: Vec<String>,
        hib_status_csr: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MicrocodeFirmwareDiscoveryDetail {
            device_id,
            generation,
            searched_paths,
            hib_status_csr,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::AutodiffBackwardFusionError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `pass_name` - Compiler backward/optimizer pass name.
    /// * `computation_name` - Enclosing MLIR / HLO computation name.
    /// * `hidden_dim` - Model hidden or head dimension (`D`).
    /// * `sequence_len` - Attention or sequence token length (`S`).
    /// * `reason` - Detailed backward graph validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn autodiff_backward_fusion_error(
        pass_name: &'static str,
        computation_name: String,
        hidden_dim: usize,
        sequence_len: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(AutodiffBackwardFusionDetail {
            pass_name,
            computation_name,
            hidden_dim,
            sequence_len,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreSiliconQueueTimeout`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_mask` - Active `SC0..SC3` subcore bitmask.
    /// * `queue_id` - Hardware `SparseCore` COO/CSR DMA queue index (`0..8`).
    /// * `run_control_csr` - Observed `BAR0_CSR_SPARSECORE_RUN_CONTROL` register word.
    /// * `sync_handshake_csr` - Observed `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` register word.
    /// * `timeout_us` - Queue completion deadline in microseconds.
    /// * `reason` - Detailed `SparseCore` silicon queue timeout diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_core_silicon_queue_timeout(
        device_id: u32,
        subcore_mask: u8,
        queue_id: u8,
        run_control_csr: u64,
        sync_handshake_csr: u64,
        timeout_us: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreSiliconQueueDetail {
            device_id,
            subcore_mask,
            queue_id,
            run_control_csr,
            sync_handshake_csr,
            timeout_us,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::OpticalRdmaPodCollectiveError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Multi-host pod slice identifier.
    /// * `host_id` - Participating worker host ordinal.
    /// * `port_index` - Physical optical ICI torus port index (`0..6`).
    /// * `pcs_lock_flags` - Observed BAR0 `OpticalPcsLockFlags` bitmask.
    /// * `vc_channel` - Active torus virtual channel (`0` or `1`).
    /// * `fallback_engaged` - Whether automatic multi-rail DCN fallback was engaged.
    /// * `reason` - Detailed optical RDMA pod collective diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn optical_rdma_pod_collective_error(
        slice_id: u32,
        host_id: u32,
        port_index: u8,
        pcs_lock_flags: u32,
        vc_channel: u8,
        fallback_engaged: bool,
        reason: String,
    ) -> Self {
        Self::from(Box::new(OpticalRdmaPodCollectiveDetail {
            slice_id,
            host_id,
            port_index,
            pcs_lock_flags,
            vc_channel,
            fallback_engaged,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::HardwarePmuTelemetryError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `pmu_domain` - Hardware `PMU` counter domain name.
    /// * `csr_offset` - BAR0 CSR byte offset queried during `PMU` sampling.
    /// * `reason` - Detailed `PMU` sampling or `XSpace` serialization diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hardware_pmu_telemetry_error(
        device_id: u32,
        pmu_domain: &'static str,
        csr_offset: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(HardwarePmuTelemetryDetail {
            device_id,
            pmu_domain,
            csr_offset,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::AuthenticatedHibFirmwareError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `generation` - Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `firmware_slot` - BAR0 HIB management-controller firmware slot ordinal (`0..8`).
    /// * `certificate_blake3` - Expected or observed 32-byte `Blake3` certificate digest.
    /// * `hib_auth_status_csr` - Observed BAR0 `HIB_AUTH_STATUS` CSR word.
    /// * `pxc_clock_mask` - Observed BAR0 `PXC_CSRS` systolic clock-island mask.
    /// * `reason` - Detailed signed HIB authentication or clock-ungating diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn authenticated_hib_firmware_error(
        device_id: u32,
        generation: &'static str,
        firmware_slot: u8,
        certificate_blake3: [u8; 32],
        hib_auth_status_csr: u64,
        pxc_clock_mask: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(AuthenticatedHibFirmwareDetail {
            device_id,
            generation,
            firmware_slot,
            certificate_blake3,
            hib_auth_status_csr,
            pxc_clock_mask,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::AmxTileConfigurationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `xfeature_mask` - Requested `XFEATURE` bitmask (`XTILECFG | XTILEDATA`).
    /// * `palette_id` - `LDTILECFG` palette identifier.
    /// * `tile_reg` - Offending `tmm0..tmm7` tile register index.
    /// * `rows` - Configured tile row count (`1..=16`).
    /// * `bytes_per_row` - Configured byte stride per tile row (`1..=64`).
    /// * `os_errno` - Optional OS `errno` from `arch_prctl`.
    /// * `reason` - Detailed AMX permission or palette validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn amx_tile_configuration_error(
        xfeature_mask: u64,
        palette_id: u8,
        tile_reg: u8,
        rows: u8,
        bytes_per_row: u16,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(AmxTileConfigurationDetail {
            xfeature_mask,
            palette_id,
            tile_reg,
            rows,
            bytes_per_row,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::P2pDmaBufTransferError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device ordinal.
    /// * `dmabuf_fd` - Exported or imported Linux `dma-buf` file descriptor.
    /// * `bar2_offset` - Target pinned BAR2 byte offset within the HBM aperture.
    /// * `transfer_bytes` - Requested peer-to-peer transfer size in bytes.
    /// * `p2p_distance_class` - Classified `PCIe` peer-to-peer topology distance class.
    /// * `os_errno` - Optional OS `errno`.
    /// * `reason` - Detailed peer-to-peer DMA failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn p2p_dmabuf_transfer_error(
        device_id: u32,
        dmabuf_fd: i32,
        bar2_offset: u64,
        transfer_bytes: usize,
        p2p_distance_class: &'static str,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(P2pDmaBufTransferDetail {
            device_id,
            dmabuf_fd,
            bar2_offset,
            transfer_bytes,
            p2p_distance_class,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MlirDenseResourceBorrowError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `resource_key` - MLIR `asm_resource_blob` or `DenseElementsAttr` identifier key.
    /// * `expected_bytes` - Expected tensor payload byte length.
    /// * `actual_bytes` - Actual byte slice length present in the MLIR resource section.
    /// * `alignment_bytes` - Requested slab alignment in bytes.
    /// * `reason` - Detailed zero-copy MLIR constant borrowing diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn mlir_dense_resource_borrow_error(
        resource_key: String,
        expected_bytes: usize,
        actual_bytes: usize,
        alignment_bytes: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MlirDenseResourceBorrowDetail {
            resource_key,
            expected_bytes,
            actual_bytes,
            alignment_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreSpmemOverlapError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_mask` - Active `SC0..SC3` subcore bitmask.
    /// * `spmem_offset` - Target `SPMEM` scratchpad byte offset.
    /// * `tc_sync_flag` - Producer `TensorCore` hardware `SyncFlag` index.
    /// * `sc_sync_flag` - Consumer `SparseCore` completion `SyncFlag` index.
    /// * `table_rows` - Total vocabulary row count of the target embedding table.
    /// * `reason` - Detailed `TC <-> SC` `SPMEM` overlap diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_core_spmem_overlap_error(
        device_id: u32,
        subcore_mask: u8,
        spmem_offset: u64,
        tc_sync_flag: u32,
        sc_sync_flag: u32,
        table_rows: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreSpmemOverlapDetail {
            device_id,
            subcore_mask,
            spmem_offset,
            tc_sync_flag,
            sc_sync_flag,
            table_rows,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::OpticalOcsTopologyReconfigError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Multi-host pod slice identifier.
    /// * `num_hosts` - Number of participating hosts in the pod slice.
    /// * `ocs_switch_id` - Optical Circuit Switch (`OCS`) unit identifier.
    /// * `broken_link_coords` - 3D torus `(x, y, z)` coordinates of the degraded wrap link.
    /// * `serdes_pcs_flags` - Observed BAR0 `SerDes` PCS lock status flags.
    /// * `reason` - Detailed OCS wrap-link rerouting or pod collective diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn optical_ocs_topology_reconfig_error(
        slice_id: u32,
        num_hosts: u32,
        ocs_switch_id: u16,
        broken_link_coords: [u16; 3],
        serdes_pcs_flags: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(OpticalOcsTopologyReconfigDetail {
            slice_id,
            num_hosts,
            ocs_switch_id,
            broken_link_coords,
            serdes_pcs_flags,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VpuSubnormalCharacterizationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target TPU generation short name (`"v2"`..`"v7x"`).
    /// * `opcode_name` - Custom Pallas / VPU intrinsic mnemonic.
    /// * `input_bits` - Raw IEEE-754 32-bit input pattern triggering drift.
    /// * `observed_ulp_delta` - Observed ULP error relative to hardware silicon characterization.
    /// * `max_allowed_ulp` - Maximum permitted ULP error bound (`0` or `1`).
    /// * `reason` - Detailed FTZ/DAZ or ROM segment boundary diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn vpu_subnormal_characterization_error(
        generation: &'static str,
        opcode_name: &'static str,
        input_bits: u32,
        observed_ulp_delta: u32,
        max_allowed_ulp: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VpuSubnormalCharacterizationDetail {
            generation,
            opcode_name,
            input_bits,
            observed_ulp_delta,
            max_allowed_ulp,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PmuSiliconRingCalibrationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `pmu_domain` - Hardware `PMU` counter domain name.
    /// * `ring_csr_offset` - BAR0 PMU ring CSR byte offset.
    /// * `pll_frequency_khz` - Sampled PLL frequency in kilohertz.
    /// * `watermark_slots` - Observed PMU ring watermark slot occupancy.
    /// * `reason` - Detailed PLL divider or ring watermark calibration diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn pmu_silicon_ring_calibration_error(
        device_id: u32,
        pmu_domain: &'static str,
        ring_csr_offset: u64,
        pll_frequency_khz: u32,
        watermark_slots: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PmuSiliconRingCalibrationDetail {
            device_id,
            pmu_domain,
            ring_csr_offset,
            pll_frequency_khz,
            watermark_slots,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::HibCommandRingInterruptError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `core_id` - Physical `TensorCore` ordinal (`0` or `1`).
    /// * `ring_head` - Observed BAR0 HIB command-ring head pointer.
    /// * `ring_tail` - Observed BAR0 HIB command-ring tail pointer.
    /// * `eventfd_raw` - Raw Linux `eventfd` completion descriptor.
    /// * `pcie_devsta_bits` - Sampled `PCIe` Device Status (`DEVSTA`) register bits.
    /// * `reason` - Detailed MSI-X / BAR0 command-ring completion diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hib_command_ring_interrupt_error(
        device_id: u32,
        core_id: u8,
        ring_head: u32,
        ring_tail: u32,
        eventfd_raw: i32,
        pcie_devsta_bits: u16,
        reason: String,
    ) -> Self {
        Self::from(Box::new(HibCommandRingInterruptDetail {
            device_id,
            core_id,
            ring_head,
            ring_tail,
            eventfd_raw,
            pcie_devsta_bits,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PcieAcsP2pTopologyError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `source_bdf` - Source `NVMe` or RDMA NIC `PCIe` BDF address.
    /// * `target_tpu_bdf` - Target Cloud TPU `PCIe` BDF address.
    /// * `switch_bdf` - Common upstream `PCIe` switch BDF address, if any.
    /// * `acs_ctrl_reg` - Sampled `PCI_EXT_CAP_ID_ACS` (`0x000D`) control register bits.
    /// * `iommu_group` - Target `VFIO` IOMMU group identifier.
    /// * `reason` - Detailed ACS capability or `NVMe` CMB P2PDMA diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn pcie_acs_p2p_topology_error(
        source_bdf: String,
        target_tpu_bdf: String,
        switch_bdf: Option<String>,
        acs_ctrl_reg: u16,
        iommu_group: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PcieAcsP2pTopologyDetail {
            source_bdf,
            target_tpu_bdf,
            switch_bdf,
            acs_ctrl_reg,
            iommu_group,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SafetensorsCheckpointFormatError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Path or identifier of the `.safetensors` / `Orbax` checkpoint file.
    /// * `header_len_bytes` - Parsed 8-byte little-endian header length in bytes.
    /// * `tensor_name` - Target tensor key.
    /// * `expected_bytes` - Expected tensor byte span length from shape and dtype.
    /// * `actual_bytes` - Actual byte span or remaining file payload length.
    /// * `reason` - Detailed Safetensors/Orbax header or shard alignment diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn safetensors_checkpoint_format_error(
        file_path: String,
        header_len_bytes: u64,
        tensor_name: String,
        expected_bytes: u64,
        actual_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SafetensorsCheckpointFormatDetail {
            file_path,
            header_len_bytes,
            tensor_name,
            expected_bytes,
            actual_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::StreamingMlirParameterIngestError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `resource_name` - MLIR `dense_resource` symbol or SSA constant identifier.
    /// * `chunk_index` - Parallel ingestion or `Blake3` subtree chunk index.
    /// * `byte_offset` - Byte offset within the MLIR module or resource section.
    /// * `total_bytes` - Total declared byte size of the MLIR resource or hex literal.
    /// * `reason` - Detailed parallel MLIR parameter ingestion diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn streaming_mlir_parameter_ingest_error(
        resource_name: String,
        chunk_index: u32,
        byte_offset: usize,
        total_bytes: usize,
        reason: String,
    ) -> Self {
        Self::from(Box::new(StreamingMlirParameterIngestDetail {
            resource_name,
            chunk_index,
            byte_offset,
            total_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::WholeStepTrainingDonationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `framework` - Target ML framework identifier (`"jax"`, `"torchtpu"`, `"tensorflow"`).
    /// * `hidden_dim` - Model hidden dimension (`d_model`).
    /// * `param_slot` - Parameter input argument slot index.
    /// * `optimizer_state_slot` - Optimizer momentum/variance input slot index.
    /// * `reason` - Detailed whole-step `(fwd + bwd + AllReduce + AdamW)` donation alias diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn whole_step_training_donation_error(
        framework: &'static str,
        hidden_dim: u32,
        param_slot: u32,
        optimizer_state_slot: u32,
        reason: String,
    ) -> Self {
        Self::from(Box::new(WholeStepTrainingDonationDetail {
            framework,
            hidden_dim,
            param_slot,
            optimizer_state_slot,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreHardwareDoorbellError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_id` - Physical `SparseCore` subcore index (`0..=3`).
    /// * `descriptor_version` - Hardware descriptor ring format version (`2` or `3`).
    /// * `queue_depth` - Active hardware descriptor queue depth at submission.
    /// * `spmem_bank_mask` - Active 8-bank `SPMEM` ping-pong bank bitmask.
    /// * `reason` - Detailed BAR0 `SC0..SC3` descriptor doorbell diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn sparse_core_hardware_doorbell_error(
        device_id: u32,
        subcore_id: u8,
        descriptor_version: u8,
        queue_depth: u32,
        spmem_bank_mask: u8,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreHardwareDoorbellDetail {
            device_id,
            subcore_id,
            descriptor_version,
            queue_depth,
            spmem_bank_mask,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::IronwoodMxBlockScaleError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `element_dtype` - Low-precision payload element dtype (`"f4e2m1fn"`, `"f8e4m3fn"`, `"f8e5m2"`).
    /// * `scale_dtype` - Shared block-exponent scale dtype (`"f8e8m0fnu"`).
    /// * `block_size` - Microscaling block granularity (`32` or `64`).
    /// * `contraction_k` - Contraction dimension `K` being partitioned into scale blocks.
    /// * `scale_shape` - Observed scale tensor dimensions.
    /// * `reason` - Detailed `TPU7x` (`Ironwood`) `FP4`/`MXFP8` block-scale validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn ironwood_mx_block_scale_error(
        element_dtype: &'static str,
        scale_dtype: &'static str,
        block_size: u16,
        contraction_k: usize,
        scale_shape: Vec<usize>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(IronwoodMxBlockScaleDetail {
            element_dtype,
            scale_dtype,
            block_size,
            contraction_k,
            scale_shape,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MultiSlicePtpClockSyncError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Multi-host pod slice identifier.
    /// * `host_id` - Worker host ordinal within the pod slice.
    /// * `ptp_offset_ns` - Measured IEEE-1588 PTP host-to-OCS clock offset in nanoseconds.
    /// * `max_allowed_skew_ns` - Maximum tolerated cross-host `XSpace` skew budget in nanoseconds.
    /// * `ocs_epoch` - Optical Circuit Switch (`OCS`) global sync beacon epoch.
    /// * `reason` - Detailed cross-host PTP/OCS BAR0 `PMU` clock correlation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn multi_slice_ptp_clock_sync_error(
        slice_id: u32,
        host_id: u32,
        ptp_offset_ns: i64,
        max_allowed_skew_ns: u64,
        ocs_epoch: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MultiSlicePtpClockSyncDetail {
            slice_id,
            host_id,
            ptp_offset_ns,
            max_allowed_skew_ns,
            ocs_epoch,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PreUngatedSiliconLeaseError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `vfio_container_fd` - Inherited `VFIO` container or `/dev/accel*` lease file descriptor.
    /// * `lease_socket_path` - Unix-domain `SCM_RIGHTS` lease socket path.
    /// * `observed_hib_state` - Observed BAR0 HIB silicon security posture mnemonic.
    /// * `reason` - Detailed pre-ungated silicon lease handoff diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn pre_ungated_silicon_lease_error(
        device_id: u32,
        vfio_container_fd: i32,
        lease_socket_path: String,
        observed_hib_state: &'static str,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PreUngatedSiliconLeaseDetail {
            device_id,
            vfio_container_fd,
            lease_socket_path,
            observed_hib_state,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::RdmaNicDmaBufRegistrationError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `nic_device_name` - `libibverbs` RDMA NIC device name.
    /// * `tpu_bdf` - Target TPU `PCIe` `domain:bus:device.function` address.
    /// * `dmabuf_fd` - Exported BAR2 `dma-buf` file descriptor.
    /// * `bar2_offset` - Byte offset inside the pinned BAR2 HBM aperture.
    /// * `length_bytes` - Requested memory-region registration byte length.
    /// * `reason` - Detailed `ibv_reg_dmabuf_mr` registration diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn rdma_nic_dmabuf_registration_error(
        nic_device_name: String,
        tpu_bdf: String,
        dmabuf_fd: i32,
        bar2_offset: u64,
        length_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(RdmaNicDmaBufRegistrationDetail {
            nic_device_name,
            tpu_bdf,
            dmabuf_fd,
            bar2_offset,
            length_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` `manifest.ocdbt` or Zarr v3 directory.
    /// * `array_key` - Logical Zarr v3 / `Orbax` parameter array key.
    /// * `chunk_index` - Zero-based chunk ordinal within the sharded array grid.
    /// * `expected_bytes` - Expected uncompressed byte span of the tensor chunk.
    /// * `actual_bytes` - Actual available byte span in the backing OCDBT data file.
    /// * `reason` - Detailed `Orbax` OCDBT / Zarr v3 zero-copy P2P validation diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn orbax_ocdbt_checkpoint_format_error(
        manifest_path: String,
        array_key: String,
        chunk_index: u32,
        expected_bytes: u64,
        actual_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(OrbaxOcdbtCheckpointFormatDetail {
            manifest_path,
            array_key,
            chunk_index,
            expected_bytes,
            actual_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::FusedBackwardAdamWTileError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `schedule_kind` - Active fused backward+optimizer schedule mnemonic.
    /// * `batch_m` - Token/batch contraction dimension `M`.
    /// * `hidden_k` - Input hidden contraction dimension `K`.
    /// * `hidden_n` - Output projection dimension `N`.
    /// * `master_dtype` - Master weight element precision (`"f32"` or `"bf16"`).
    /// * `reason` - Detailed streaming skinny-`M` or outer-product-into-`AdamW` fusion diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn fused_backward_adamw_tile_error(
        schedule_kind: &'static str,
        batch_m: usize,
        hidden_k: usize,
        hidden_n: usize,
        master_dtype: &'static str,
        reason: String,
    ) -> Self {
        Self::from(Box::new(FusedBackwardAdamWTileDetail {
            schedule_kind,
            batch_m,
            hidden_k,
            hidden_n,
            master_dtype,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SparseCoreAsyncOverlapSyncError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device ordinal.
    /// * `subcore_mask` - Participating `SC0..SC3` subcore bitmask.
    /// * `tc_ready_flag` - Hardware `SyncFlag` signaled by `TC0`/`TC1`.
    /// * `sc_done_flag` - Hardware `SyncFlag` signaled by `SC0..SC3`.
    /// * `table_rows` - Total vocabulary row count of the donated HBM embedding table.
    /// * `reason` - Detailed `SC0..SC3 <-> TC0/TC1` asynchronous semaphore overlap diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn sparse_core_async_overlap_sync_error(
        device_id: u32,
        subcore_mask: u8,
        tc_ready_flag: u16,
        sc_done_flag: u16,
        table_rows: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(SparseCoreAsyncOverlapSyncDetail {
            device_id,
            subcore_mask,
            tc_ready_flag,
            sc_done_flag,
            table_rows,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MultiHostPodCollectiveRendezvousError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `slice_sku` - Pod slice accelerator SKU (e.g. `"v4-16"`, `"v5p-64"`).
    /// * `host_id` - Zero-based worker host rank within the pod slice.
    /// * `host_count` - Total participating hosts in the pod slice.
    /// * `chip_count` - Total participating TPU chips across all hosts.
    /// * `collective_op` - Collective operation mnemonic.
    /// * `reason` - Detailed optical OCS / `MegaScale` DCN multi-host rendezvous diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn multi_host_pod_collective_rendezvous_error(
        slice_sku: String,
        host_id: u32,
        host_count: u32,
        chip_count: u32,
        collective_op: &'static str,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MultiHostPodCollectiveRendezvousDetail {
            slice_sku,
            host_id,
            host_count,
            chip_count,
            collective_op,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::IronwoodHardwareSiliconParityError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `workload_name` - Differential benchmark workload identifier.
    /// * `mx_format` - OCP Microscaling format mnemonic.
    /// * `block_size` - Shared `E8M0` exponent block width (`32` or `64`).
    /// * `observed_max_diff` - Observed maximum absolute numerical difference.
    /// * `allowed_max_diff` - Maximum permitted numerical tolerance ceiling.
    /// * `reason` - Detailed physical `TPU7x` (`Ironwood`) VLIW / VPU parity diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn ironwood_hardware_silicon_parity_error(
        workload_name: String,
        mx_format: &'static str,
        block_size: u16,
        observed_max_diff: f64,
        allowed_max_diff: f64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(IronwoodHardwareSiliconParityDetail {
            workload_name,
            mx_format,
            block_size,
            observed_max_diff_repr: format!("{observed_max_diff:.3e}"),
            allowed_max_diff_repr: format!("{allowed_max_diff:.3e}"),
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::MultiHostXSpaceMergeError`] with an outlined boxed payload.
    ///
    /// # Arguments
    ///
    /// * `pod_slice_id` - Multi-host pod slice identifier.
    /// * `participating_hosts` - Number of host `XSpace` protobuf traces being merged.
    /// * `worst_skew_ns` - Worst observed inter-host PTP/OCS clock skew in nanoseconds.
    /// * `budget_skew_ns` - Configured maximum allowed `XSpace` alignment skew budget in nanoseconds.
    /// * `reason` - Detailed distributed `tensorflow.profiler.XSpace` timeline merge diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn multi_host_xspace_merge_error(
        pod_slice_id: u32,
        participating_hosts: u32,
        worst_skew_ns: u64,
        budget_skew_ns: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(MultiHostXSpaceMergeDetail {
            pod_slice_id,
            participating_hosts,
            worst_skew_ns,
            budget_skew_ns,
            reason,
        }))
    }

    /// Extracts the canonical gRPC `(status_code, grpc_message)` pair from this [`LibTpuError`].
    #[must_use]
    pub fn grpc_status_and_message(self) -> (i32, String) {
        match self {
            Self::CoordinationServiceError {
                status_code,
                message,
                ..
            } => (status_code, message),
            other => {
                let code = other.error_code().as_raw();
                (code, other.to_string())
            }
        }
    }

    /// Constructs a [`LibTpuError::VfioContainerAttachError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `iommu_group` - Linux `/dev/vfio/<group>` IOMMU group number (`-1` if container failed).
    /// * `pci_bdf` - `PCIe` BDF address string.
    /// * `handshake_step` - Failing VFIO attachment step name.
    /// * `os_errno` - Optional OS `errno`.
    /// * `reason` - Detailed attachment diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn vfio_container_attach_error(
        device_id: u32,
        iommu_group: i32,
        pci_bdf: String,
        handshake_step: String,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VfioContainerAttachDetail {
            device_id,
            iommu_group,
            pci_bdf,
            handshake_step,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::VfioRegionMapError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `region_index` - `VFIO_PCI_*_REGION_INDEX` (`0`, `2`, `4`, `7`).
    /// * `region_offset` - Region byte offset cookie.
    /// * `region_size` - Region byte length.
    /// * `os_errno` - Optional OS `errno`.
    /// * `reason` - Detailed region mapping diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn vfio_region_map_error(
        device_id: u32,
        region_index: u32,
        region_offset: u64,
        region_size: u64,
        os_errno: Option<i32>,
        reason: String,
    ) -> Self {
        Self::from(Box::new(VfioRegionMapDetail {
            device_id,
            region_index,
            region_offset,
            region_size,
            os_errno,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PhysicalHibBringUpError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `generation` - Cloud TPU generation string.
    /// * `bringup_stage` - Failing HIB/PLL/clock-island/GCSR bring-up stage.
    /// * `csr_offset` - Physical BAR0/BAR2/GCSR byte offset.
    /// * `expected_mask` - Expected lock/ready bitmask.
    /// * `observed_csr` - Observed hardware CSR word.
    /// * `reason` - Detailed bring-up diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn physical_hib_bring_up_error(
        device_id: u32,
        generation: String,
        bringup_stage: String,
        csr_offset: u64,
        expected_mask: u64,
        observed_csr: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PhysicalHibBringUpDetail {
            device_id,
            generation,
            bringup_stage,
            csr_offset,
            expected_mask,
            observed_csr,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PhysicalHbmDmaEngineError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `queue_index` - Hardware DMA queue index.
    /// * `direction` - Transfer direction (`"H2D"`, `"D2H"`, `"D2D"`).
    /// * `host_iova` - Host IOMMU IOVA address.
    /// * `physical_hbm_addr` - Physical on-package HBM address.
    /// * `dma_status_csr` - Observed hardware DMA status CSR word.
    /// * `reason` - Detailed DMA engine fault diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn physical_hbm_dma_engine_error(
        device_id: u32,
        queue_index: u32,
        direction: String,
        host_iova: u64,
        physical_hbm_addr: u64,
        dma_status_csr: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PhysicalHbmDmaEngineDetail {
            device_id,
            queue_index,
            direction,
            host_iova,
            physical_hbm_addr,
            dma_status_csr,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::DeepseaHardwareIsaEncodeError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `isa_family` - `DeepSea` ISA family (`"jfc"`, `"pfc"`, `"vfc"`, `"glc"`, `"gfc"`).
    /// * `bundle_pc` - Zero-based bundle PC.
    /// * `slot_name` - Functional unit slot name.
    /// * `field_name` - Bitfield or proto field name.
    /// * `offending_value` - Out-of-range value or bank index.
    /// * `reason` - Detailed encoding failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn deepsea_hardware_isa_encode_error(
        isa_family: String,
        bundle_pc: u64,
        slot_name: String,
        field_name: String,
        offending_value: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(DeepseaHardwareIsaEncodeDetail {
            isa_family,
            bundle_pc,
            slot_name,
            field_name,
            offending_value,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::ExecutableRelocationSegmentError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `segment_kind` - Segment type (`"CODE"`, `"DATA"`, `"NOBITS"`, `"ABI"`).
    /// * `observed_base_abi` - Observed `base_abi_version`.
    /// * `hbm_offset` - Target HBM or memory segment offset.
    /// * `segment_bytes` - Segment byte length.
    /// * `reason` - Detailed relocation or ABI diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn executable_relocation_segment_error(
        segment_kind: String,
        observed_base_abi: u32,
        hbm_offset: u64,
        segment_bytes: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(ExecutableRelocationSegmentDetail {
            segment_kind,
            observed_base_abi,
            hbm_offset,
            segment_bytes,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::HardwareAsicTrapError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Physical TPU chip ordinal.
    /// * `core_label` - Faulting hardware core label (`"TC0"`, `"TC1"`, `"SC0"`, `"HBM_ECC"`).
    /// * `faulting_pc` - Faulting hardware `PC` CSR value.
    /// * `error_data_csr` - Raw hardware error CSR value.
    /// * `hlo_op_name` - Originating HLO/`StableHLO` op name from `CompilerMetadata`.
    /// * `reason` - Detailed hardware trap diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn hardware_asic_trap_error(
        device_id: u32,
        core_label: String,
        faulting_pc: u64,
        error_data_csr: u64,
        hlo_op_name: String,
        reason: String,
    ) -> Self {
        Self::from(Box::new(HardwareAsicTrapDetail {
            device_id,
            core_label,
            faulting_pc,
            error_data_csr,
            hlo_op_name,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::PhysicalIciFabricError`] with a boxed payload.
    ///
    /// # Arguments
    ///
    /// * `chip_id` - Local physical global chip ID.
    /// * `port_id` - Physical ICI torus port index (`0..6`).
    /// * `peer_chip_id` - Target remote physical chip ID.
    /// * `pcs_status_csr` - Observed optical `SerDes` PCS/PMA status CSR.
    /// * `uncorrectable_fec_errors` - Uncorrectable CRC/FEC error counter.
    /// * `reason` - Detailed optical ICI link or remote `SyncFlag` RDMA diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn physical_ici_fabric_error(
        chip_id: u32,
        port_id: u32,
        peer_chip_id: u32,
        pcs_status_csr: u64,
        uncorrectable_fec_errors: u64,
        reason: String,
    ) -> Self {
        Self::from(Box::new(PhysicalIciFabricDetail {
            chip_id,
            port_id,
            peer_chip_id,
            pcs_status_csr,
            uncorrectable_fec_errors,
            reason,
        }))
    }

    /// Encodes real-silicon [`LibTpuError`] variants losslessly into [`crate::proto::SiliconErrorEnvelopeProto`].
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn to_silicon_error_envelope_proto(
        &self,
    ) -> Option<crate::proto::SiliconErrorEnvelopeProto> {
        let pjrt_code = self.error_code().as_raw();
        match self {
            Self::VfioContainerAttachError(d) => Some(crate::proto::SiliconErrorEnvelopeProto {
                variant_tag: String::from("VfioContainerAttachError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                fd_or_group: d.iommu_group,
                subsystem: d.pci_bdf.clone(),
                context_label: d.handshake_step.clone(),
                reason: d.reason.clone(),
                os_errno: d.os_errno.unwrap_or(0),
                has_os_errno: d.os_errno.is_some(),
                ..crate::proto::SiliconErrorEnvelopeProto::default()
            }),
            Self::VfioRegionMapError(d) => Some(crate::proto::SiliconErrorEnvelopeProto {
                variant_tag: String::from("VfioRegionMapError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                region_or_port: d.region_index,
                primary_addr: d.region_offset,
                secondary_addr: d.region_size,
                reason: d.reason.clone(),
                os_errno: d.os_errno.unwrap_or(0),
                has_os_errno: d.os_errno.is_some(),
                ..crate::proto::SiliconErrorEnvelopeProto::default()
            }),
            Self::PhysicalHibBringUpError(d) => Some(crate::proto::SiliconErrorEnvelopeProto {
                variant_tag: String::from("PhysicalHibBringUpError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                primary_addr: d.csr_offset,
                expected_or_mask: d.expected_mask,
                observed_or_csr: d.observed_csr,
                subsystem: d.generation.clone(),
                context_label: d.bringup_stage.clone(),
                reason: d.reason.clone(),
                ..crate::proto::SiliconErrorEnvelopeProto::default()
            }),
            Self::PhysicalHbmDmaEngineError(d) => Some(crate::proto::SiliconErrorEnvelopeProto {
                variant_tag: String::from("PhysicalHbmDmaEngineError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                region_or_port: d.queue_index,
                primary_addr: d.host_iova,
                secondary_addr: d.physical_hbm_addr,
                observed_or_csr: d.dma_status_csr,
                context_label: d.direction.clone(),
                reason: d.reason.clone(),
                ..crate::proto::SiliconErrorEnvelopeProto::default()
            }),
            Self::DeepseaHardwareIsaEncodeError(d) => {
                Some(crate::proto::SiliconErrorEnvelopeProto {
                    variant_tag: String::from("DeepseaHardwareIsaEncodeError"),
                    pjrt_code,
                    primary_addr: d.bundle_pc,
                    observed_or_csr: d.offending_value,
                    subsystem: d.isa_family.clone(),
                    context_label: d.slot_name.clone(),
                    hlo_op_name: d.field_name.clone(),
                    reason: d.reason.clone(),
                    ..crate::proto::SiliconErrorEnvelopeProto::default()
                })
            }
            Self::ExecutableRelocationSegmentError(d) => {
                Some(crate::proto::SiliconErrorEnvelopeProto {
                    variant_tag: String::from("ExecutableRelocationSegmentError"),
                    pjrt_code,
                    region_or_port: d.observed_base_abi,
                    primary_addr: d.hbm_offset,
                    secondary_addr: d.segment_bytes,
                    context_label: d.segment_kind.clone(),
                    reason: d.reason.clone(),
                    ..crate::proto::SiliconErrorEnvelopeProto::default()
                })
            }
            Self::HardwareAsicTrapError(d) => Some(crate::proto::SiliconErrorEnvelopeProto {
                variant_tag: String::from("HardwareAsicTrapError"),
                pjrt_code,
                device_or_chip_id: d.device_id,
                primary_addr: d.faulting_pc,
                observed_or_csr: d.error_data_csr,
                context_label: d.core_label.clone(),
                hlo_op_name: d.hlo_op_name.clone(),
                reason: d.reason.clone(),
                ..crate::proto::SiliconErrorEnvelopeProto::default()
            }),
            Self::PhysicalIciFabricError(d) => Some(crate::proto::SiliconErrorEnvelopeProto {
                variant_tag: String::from("PhysicalIciFabricError"),
                pjrt_code,
                device_or_chip_id: d.chip_id,
                region_or_port: d.port_id,
                primary_addr: u64::from(d.peer_chip_id),
                expected_or_mask: d.uncorrectable_fec_errors,
                observed_or_csr: d.pcs_status_csr,
                reason: d.reason.clone(),
                ..crate::proto::SiliconErrorEnvelopeProto::default()
            }),
            _ => None,
        }
    }

    /// Reconstructs a real-silicon [`LibTpuError`] variant losslessly from [`crate::proto::SiliconErrorEnvelopeProto`].
    ///
    /// # Arguments
    ///
    /// * `env` - Decoded [`crate::proto::SiliconErrorEnvelopeProto`] payload.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn from_silicon_error_envelope_proto(
        env: &crate::proto::SiliconErrorEnvelopeProto,
    ) -> Option<Self> {
        let opt_errno = env.has_os_errno.then_some(env.os_errno);
        match env.variant_tag.as_str() {
            "VfioContainerAttachError" => Some(Self::vfio_container_attach_error(
                env.device_or_chip_id,
                env.fd_or_group,
                env.subsystem.clone(),
                env.context_label.clone(),
                opt_errno,
                env.reason.clone(),
            )),
            "VfioRegionMapError" => Some(Self::vfio_region_map_error(
                env.device_or_chip_id,
                env.region_or_port,
                env.primary_addr,
                env.secondary_addr,
                opt_errno,
                env.reason.clone(),
            )),
            "PhysicalHibBringUpError" => Some(Self::physical_hib_bring_up_error(
                env.device_or_chip_id,
                env.subsystem.clone(),
                env.context_label.clone(),
                env.primary_addr,
                env.expected_or_mask,
                env.observed_or_csr,
                env.reason.clone(),
            )),
            "PhysicalHbmDmaEngineError" => Some(Self::physical_hbm_dma_engine_error(
                env.device_or_chip_id,
                env.region_or_port,
                env.context_label.clone(),
                env.primary_addr,
                env.secondary_addr,
                env.observed_or_csr,
                env.reason.clone(),
            )),
            "DeepseaHardwareIsaEncodeError" => Some(Self::deepsea_hardware_isa_encode_error(
                env.subsystem.clone(),
                env.primary_addr,
                env.context_label.clone(),
                env.hlo_op_name.clone(),
                env.observed_or_csr,
                env.reason.clone(),
            )),
            "ExecutableRelocationSegmentError" => Some(Self::executable_relocation_segment_error(
                env.context_label.clone(),
                env.region_or_port,
                env.primary_addr,
                env.secondary_addr,
                env.reason.clone(),
            )),
            "HardwareAsicTrapError" => Some(Self::hardware_asic_trap_error(
                env.device_or_chip_id,
                env.context_label.clone(),
                env.primary_addr,
                env.observed_or_csr,
                env.hlo_op_name.clone(),
                env.reason.clone(),
            )),
            "PhysicalIciFabricError" => Some(Self::physical_ici_fabric_error(
                env.device_or_chip_id,
                env.region_or_port,
                u32::try_from(env.primary_addr).unwrap_or(u32::MAX),
                env.observed_or_csr,
                env.expected_or_mask,
                env.reason.clone(),
            )),
            _ => None,
        }
    }

    /// Converts this [`LibTpuError`] into a wire-compatible `0.0.54` [`crate::proto::MegascaleErrorDigestEventProto`].
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn to_megascale_error_digest_event_proto(
        &self,
    ) -> crate::proto::MegascaleErrorDigestEventProto {
        use crate::proto::ProtoSchemaMessage as _;
        let potential_cause = self.to_silicon_error_envelope_proto().map_or_else(
            || {
                format!(
                    "pjrt_code:{}:{}",
                    self.error_code().as_raw(),
                    self.category()
                )
            },
            |sil_env| {
                let encoded = sil_env.encode_proto();
                let mut hex_buf = String::with_capacity(encoded.len() * 2 + 16);
                hex_buf.push_str("silicon_env:");
                for byte in encoded {
                    use std::fmt::Write as _;
                    let _ = write!(hex_buf, "{byte:02x}");
                }
                hex_buf
            },
        );
        crate::proto::MegascaleErrorDigestEventProto {
            metadata: Some(crate::proto::MegascaleErrorDigestEventMetadataProto {
                first_error_type: self.error_code().to_string(),
            }),
            payload: Some(crate::proto::MegascaleErrorDigestEventPayloadProto {
                potential_cause,
                potential_culprit_workers: Vec::new(),
                faulty_network_links: Vec::new(),
                error_messages: Vec::new(),
                first_error_timestamp_ms: 0,
                formatted_digest: self.to_string(),
            }),
        }
    }

    /// Reconstructs a [`LibTpuError`] bijectively from a `0.0.54` [`crate::proto::MegascaleErrorDigestEventProto`].
    ///
    /// # Arguments
    ///
    /// * `event` - Decoded `MegascaleErrorDigestEventProto` record.
    ///
    /// # Errors
    ///
    /// Returns the reconstructed [`LibTpuError`] when `event.payload` describes a fault, or `Ok(())` when empty.
    #[cold]
    #[inline(never)]
    pub fn from_megascale_error_digest_event_proto(
        event: &crate::proto::MegascaleErrorDigestEventProto,
    ) -> Result<(), Self> {
        use crate::proto::ProtoSchemaMessage as _;
        let Some(payload) = &event.payload else {
            return Ok(());
        };
        if let Some(hex_str) = payload.potential_cause.strip_prefix("silicon_env:") {
            let mut raw = Vec::with_capacity(hex_str.len() / 2);
            let bytes = hex_str.as_bytes();
            let mut idx = 0;
            let mut hex_ok = bytes.len() % 2 == 0;
            while hex_ok && idx + 1 < bytes.len() {
                let hi = (bytes.get(idx).copied().unwrap_or(b'z') as char).to_digit(16);
                let lo = (bytes.get(idx + 1).copied().unwrap_or(b'z') as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    #[allow(clippy::cast_possible_truncation)]
                    raw.push(((h << 4) | l) as u8);
                } else {
                    hex_ok = false;
                }
                idx += 2;
            }
            if hex_ok
                && let Ok(env_pb) = crate::proto::SiliconErrorEnvelopeProto::decode_proto(&raw)
                && let Some(err) = Self::from_silicon_error_envelope_proto(&env_pb)
            {
                return Err(err);
            }
        }
        let summary = if payload.formatted_digest.is_empty() {
            String::from("MegascaleErrorDigestEvent fault")
        } else {
            payload.formatted_digest.clone()
        };
        let is_hang = event
            .metadata
            .as_ref()
            .is_some_and(|m| m.first_error_type == "DEADLINE_EXCEEDED");
        Err(Self::MegascaleRuntimeFault {
            slice_id: 0,
            task_id: 0,
            error_type: if is_hang { 1 } else { 2 },
            hang_error_type: i32::from(is_hang),
            message: summary,
        })
    }
}

/// Alias for `Result<T, LibTpuError>` used throughout `libtpu-rs`.
pub type LibTpuResult<T> = Result<T, LibTpuError>;

#[cfg(test)]
#[allow(clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn test_pjrt_and_sdk_error_code_roundtrip() {
        let cases = [
            (0, PjrtErrorCode::Ok, "OK", LibtpuSdkErrorCode::Ok),
            (
                1,
                PjrtErrorCode::Cancelled,
                "CANCELLED",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                2,
                PjrtErrorCode::Unknown,
                "UNKNOWN",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                3,
                PjrtErrorCode::InvalidArgument,
                "INVALID_ARGUMENT",
                LibtpuSdkErrorCode::InvalidArgument,
            ),
            (
                4,
                PjrtErrorCode::DeadlineExceeded,
                "DEADLINE_EXCEEDED",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                5,
                PjrtErrorCode::NotFound,
                "NOT_FOUND",
                LibtpuSdkErrorCode::NotFound,
            ),
            (
                6,
                PjrtErrorCode::AlreadyExists,
                "ALREADY_EXISTS",
                LibtpuSdkErrorCode::FailedPrecondition,
            ),
            (
                7,
                PjrtErrorCode::PermissionDenied,
                "PERMISSION_DENIED",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                8,
                PjrtErrorCode::ResourceExhausted,
                "RESOURCE_EXHAUSTED",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                9,
                PjrtErrorCode::FailedPrecondition,
                "FAILED_PRECONDITION",
                LibtpuSdkErrorCode::FailedPrecondition,
            ),
            (
                10,
                PjrtErrorCode::Aborted,
                "ABORTED",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                11,
                PjrtErrorCode::OutOfRange,
                "OUT_OF_RANGE",
                LibtpuSdkErrorCode::InvalidArgument,
            ),
            (
                12,
                PjrtErrorCode::Unimplemented,
                "UNIMPLEMENTED",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                13,
                PjrtErrorCode::Internal,
                "INTERNAL",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                14,
                PjrtErrorCode::Unavailable,
                "UNAVAILABLE",
                LibtpuSdkErrorCode::Unavailable,
            ),
            (
                15,
                PjrtErrorCode::DataLoss,
                "DATA_LOSS",
                LibtpuSdkErrorCode::Internal,
            ),
            (
                16,
                PjrtErrorCode::Unauthenticated,
                "UNAUTHENTICATED",
                LibtpuSdkErrorCode::Internal,
            ),
        ];
        for (raw, expected, text, expected_sdk) in cases {
            let code = PjrtErrorCode::from_raw(raw);
            assert_eq!(code, expected);
            assert_eq!(code.as_raw(), raw);
            assert_eq!(code.to_string(), text);
            assert_ne!(format!("{code:?}"), "");
            let sdk = LibtpuSdkErrorCode::from_pjrt_code(code);
            assert_eq!(sdk, expected_sdk);
            assert_eq!(sdk.as_raw(), expected_sdk as i32);
            assert_ne!(sdk.to_string(), "");
            assert_ne!(format!("{sdk:?}"), "");
        }
        assert_eq!(PjrtErrorCode::from_raw(999), PjrtErrorCode::Unknown);
    }

    #[test]
    fn test_all_libtpu_error_variants_display_and_codes() {
        let invalid_utf8 = vec![0xff_u8, 0xfe_u8];
        let utf8_res = std::str::from_utf8(invalid_utf8.as_slice());
        assert!(utf8_res.is_err());
        if let Err(utf8_err) = utf8_res {
            let wrapper = Utf8ErrorWrapper::from(utf8_err);
            assert!(wrapper.source().is_none());
            let cloned_wrapper = wrapper.clone();
            assert_ne!(format!("{cloned_wrapper:?}"), "");
            let err_from_utf8 = LibTpuError::from(wrapper.clone());
            assert_eq!(err_from_utf8.error_code(), PjrtErrorCode::InvalidArgument);
            let named_utf8 = LibTpuError::InvalidUtf8Argument {
                parameter: "program",
                source: wrapper,
            };
            assert_eq!(named_utf8.error_code(), PjrtErrorCode::InvalidArgument);
            assert_ne!(named_utf8.to_string(), "");
        }

        let prost_dec_res = <u64 as prost::Message>::decode(&[0x80_u8][..]);
        assert!(prost_dec_res.is_err());
        if let Err(prost_dec_err) = prost_dec_res {
            let err = LibTpuError::from(prost_dec_err);
            assert_eq!(err.error_code(), PjrtErrorCode::InvalidArgument);
            assert_ne!(err.to_string(), "");
        }

        let mut zero_buf = [0_u8; 0];
        let mut zero_slice: &mut [u8] = &mut zero_buf;
        let prost_enc_res = <u64 as prost::Message>::encode(&1_u64, &mut zero_slice);
        assert!(prost_enc_res.is_err());
        if let Err(prost_enc_err) = prost_enc_res {
            let err = LibTpuError::from(prost_enc_err);
            assert_eq!(err.error_code(), PjrtErrorCode::Internal);
            assert_ne!(err.to_string(), "");
        }

        assert_eq!(
            LibtpuSdkErrorCode::from_primitive(999),
            LibtpuSdkErrorCode::Internal
        );
        assert_eq!(i32::from(LibtpuSdkErrorCode::Ok), 0);
        assert_eq!(i32::from(PjrtErrorCode::Ok), 0);
        assert_eq!(
            LibTpuError::device_not_found(crate::types::DeviceId(7)),
            LibTpuError::DeviceNotFound { device_id: 7 }
        );
        assert_eq!(
            LibTpuError::memory_space_not_found(crate::types::MemorySpaceId(3)),
            LibTpuError::MemorySpaceNotFound { memory_id: 3 }
        );
        assert_eq!(
            LibTpuError::invalid_device_address(crate::types::DeviceAddress(0x1000)),
            LibTpuError::InvalidDeviceAddress { address: 0x1000 }
        );
        assert_eq!(
            LibTpuError::out_of_memory(crate::types::ByteSize(512), crate::types::ByteSize(256)),
            LibTpuError::OutOfMemory {
                requested_bytes: 512,
                available_bytes: 256
            }
        );
        assert_eq!(
            LibTpuError::buffer_deleted(crate::types::BufferId(11)),
            LibTpuError::BufferDeleted { buffer_id: 11 }
        );
        assert_eq!(
            LibTpuError::alias_already_fulfilled(crate::types::BufferId(12)),
            LibTpuError::AliasAlreadyFulfilled { buffer_id: 12 }
        );
        assert_eq!(
            LibTpuError::executable_deleted(crate::types::ExecutableId(13)),
            LibTpuError::ExecutableDeleted { executable_id: 13 }
        );
        assert_eq!(
            LibTpuError::host_not_found(crate::types::HostId(14)),
            LibTpuError::HostNotFound { host_id: 14 }
        );
        assert_eq!(
            LibTpuError::event_error(crate::types::EventId(15), String::from("ev_err")),
            LibTpuError::EventError {
                event_id: 15,
                reason: String::from("ev_err")
            }
        );
        assert_eq!(
            LibTpuError::callback_not_found(crate::types::CallbackId(16)),
            LibTpuError::CallbackNotFound { callback_id: 16 }
        );
        assert_eq!(
            LibTpuError::collective_error(
                crate::types::CommunicatorId(17),
                "AllReduce",
                String::from("comm_err")
            ),
            LibTpuError::CollectiveError {
                communicator_id: 17,
                op_name: "AllReduce",
                reason: String::from("comm_err")
            }
        );

        let variants: Vec<(LibTpuError, PjrtErrorCode)> = vec![
            (
                LibTpuError::NullPointer { parameter: "args" },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidStructSize {
                    struct_name: "PJRT_Client_Create_Args",
                    expected_min: 32,
                    actual: 8,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::StructSizeMismatch {
                    struct_name: "PJRT_Client_Create_Args",
                    expected: 72,
                    actual: 8,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidArgument {
                    parameter: "device_id",
                    reason: String::from("negative"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidElementType { raw_type: -1 },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidDimension {
                    index: 0,
                    value: -1,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidMemoryKind {
                    kind: String::from("bad_kind"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::DmaAlignmentError {
                    address: 0x1003,
                    required_alignment: 4096,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::DmaMappingNotFound {
                    host_address: 0x2000,
                },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::AliasAlreadyFulfilled { buffer_id: 99 },
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::VfioIommuError {
                    group_id: 1,
                    reason: String::from("iommu fault"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::EnvironmentParseError {
                    variable: String::from("TPU_HOST_BOUNDS"),
                    value: String::from("bad"),
                    reason: String::from("expected 3 ints"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::CollectiveError {
                    communicator_id: 1,
                    op_name: "AllReduce",
                    reason: String::from("timeout"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::MegascaleBarrierTimeout {
                    slice_id: 0,
                    barrier_id: 42,
                },
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::ProfilerStateError {
                    expected_state: "Active",
                    actual_state: "Inactive",
                },
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::InternalError {
                    context: String::from("invariant"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::NumericOverflow {
                    context: "shape_multiply",
                },
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::UnsupportedApiVersion {
                    requested_major: 1,
                    requested_minor: 0,
                    supported_major: 0,
                    supported_minor: 116,
                },
                PjrtErrorCode::Unimplemented,
            ),
            (
                LibTpuError::DeviceNotFound { device_id: 42 },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::DeviceNotAddressable {
                    device_id: 7,
                    process_index: 1,
                },
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::DevicePoisoned {
                    device_id: 0,
                    launch_id: 7,
                    reason: String::from("poisoned"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::ChipNotFound { x: 1, y: 2, z: 3 },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::HostNotFound { host_id: 2 },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::MemorySpaceNotFound { memory_id: 99 },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::OutOfMemory {
                    requested_bytes: 1024,
                    available_bytes: 512,
                },
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::DmaMappingFailed {
                    host_address: 0x1000,
                    size: 4096,
                    reason: String::from("unaligned"),
                },
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::BufferDeleted { buffer_id: 10 },
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::ExecutableDeleted { executable_id: 20 },
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::InvalidShape {
                    reason: String::from("bad rank"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::UnsupportedElementType { raw_type: -1 },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::ProtobufDecodeError {
                    message_type: "HloModuleProto",
                    reason: String::from("truncated varint"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::ProtobufEncodeError {
                    message_type: "XSpace",
                    reason: String::from("size overflow"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::ProtoSchemaDriftError {
                    message_type: "xla.TileProto",
                    field_name: String::from("dimensions"),
                    reason: String::from("tag mismatch"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::HloParseError {
                    line: 1,
                    column: 5,
                    reason: String::from("missing ENTRY"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidCompilationPhase {
                    phase_name: String::from("bad_phase"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::EventFdError {
                    operation: "eventfd",
                    errno: 24,
                    message: String::from("EMFILE"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::IntegerOverflow {
                    context: "cost_flops",
                },
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::StableHloParseError {
                    reason: String::from("invalid mlir op"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::CompilationFailed {
                    reason: String::from("syntax error"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::PhaseCompilationFailed {
                    phase_name: String::from("layout_assignment"),
                    reason: String::from("incompatible tile"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::SerializationFailed {
                    reason: String::from("io error"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::DeserializationFailed {
                    reason: String::from("bad magic"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::InvalidExecutableFormat {
                    reason: String::from("CRC mismatch"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::ExecutionFailed {
                    device_id: 0,
                    reason: String::from("halt"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::TransferFailed {
                    direction: "H2D",
                    reason: String::from("dma timeout"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::StreamOverflow {
                    attempted_bytes: 128,
                    remaining_bytes: 64,
                },
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::AsyncTransferError {
                    buffer_index: 2,
                    reason: String::from("aborted"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::AliasBufferAlreadyFulfilled { buffer_id: 88 },
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::EventError {
                    event_id: 5,
                    reason: String::from("aborted"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::EventFailed {
                    reason: String::from("failed"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::HardwareIoError {
                    operation: "open",
                    errno: 2,
                    message: String::from("ENOENT"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::IoctlFailed {
                    request: 0x4020_dc08,
                    errno: 22,
                    message: String::from("EINVAL"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::MmioOutOfBounds {
                    bar_index: 0,
                    offset: 0x10_0000,
                    size: 8,
                },
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::ProfilerNotActive,
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::ProfilerAlreadyActive,
                PjrtErrorCode::AlreadyExists,
            ),
            (
                LibTpuError::EmbeddingEngineNotInitialized,
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::EmbeddingTableNotFound {
                    table_name: String::from("vocab"),
                },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::MetricNotFound {
                    metric_name: String::from("bad_metric"),
                },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::CallbackNotFound { callback_id: 404 },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::TransformNotFound {
                    transform_name: String::from("custom_pass"),
                },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::ExtensionNotFound { extension_type: 99 },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::LockPoisoned { resource: "client" },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::Utf8ConversionError {
                    parameter: "metric_name",
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::from(goblin::error::Error::Malformed(String::from("bad elf"))),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::from(lexopt::Error::MissingValue {
                    option: Some(String::from("--flag")),
                }),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                object::File::parse(&b"bad"[..]).map_or_else(LibTpuError::from, |_| {
                    LibTpuError::ObjectParseFailed(ObjectErrorWrapper(String::from("bad")))
                }),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::from(gimli::Error::Io),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                cpp_demangle::Symbol::new(&b"_Z"[..]).map_or_else(LibTpuError::from, |_| {
                    LibTpuError::CppDemangleFailed(CppDemangleErrorWrapper(
                        cpp_demangle::error::Error::UnexpectedEnd,
                    ))
                }),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::from(std::io::Error::from_raw_os_error(2)),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::BinaryFormatError {
                    reason: String::from("not an ELF64 binary"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::UnimplementedOperation {
                    operation: "custom",
                },
                PjrtErrorCode::Unimplemented,
            ),
            (
                LibTpuError::UnsupportedGeneration {
                    raw_value: String::from("tpu_v99"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::BufferShapeMismatch {
                    expected_bytes: 256,
                    actual_bytes: 128,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::OutOfDeviceMemory {
                    requested: 1024,
                    available: 512,
                    memory_kind: "vmem",
                },
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::InvalidDeviceAddress {
                    address: 0xDEAD_BEEF,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::SysfsDiscoveryFailed {
                    path: String::from("/sys/class/accel"),
                    reason: String::from("ENOENT"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::HardwareFault {
                    device_id: 0,
                    status_csr: 0x04,
                    fault_description: "HBM_ECC_ERROR",
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::MlirParseError {
                    line: 10,
                    column: 4,
                    reason: String::from("unexpected token"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::MlirBytecodeDecodeError {
                    offset: 64,
                    section_id: 4,
                    reason: "truncated section",
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::HloVerificationError {
                    instruction_name: String::from("dot.1"),
                    reason: String::from("contracting dim mismatch"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::LayoutAssignmentError {
                    shape_summary: String::from("f32[8,128]"),
                    reason: "invalid minor_to_major permutation",
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::ElfInspectionError {
                    reason: String::from("missing .dynsym"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::DwarfCfiParseError {
                    offset: 0x20,
                    reason: "invalid CIE version",
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::BrotliDecompressionError {
                    resource_name: String::from("vfc_pf_csrs.br"),
                    reason: String::from("corrupt stream"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::IoError {
                    operation: "mmap",
                    reason: String::from("EPERM"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                prost_reflect::DescriptorPool::decode(&b"\x80"[..]).map_or_else(
                    LibTpuError::from,
                    |_| {
                        LibTpuError::ProstReflectDescriptorFailed(ProstReflectErrorWrapper(
                            String::from("bad pool"),
                        ))
                    },
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::SyncFlagTimeout {
                    device_id: 0,
                    sync_flag_id: 3,
                    expected_value: 2,
                    actual_value: 1,
                },
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::HostCommandError {
                    opcode: 3,
                    continuation_id: 99,
                    reason: String::from("callback failed"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::RegisterAllocationFailed {
                    reg_class: "VREG",
                    requested: 128,
                    capacity: 64,
                },
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::FfiBoundaryPanic {
                    symbol: "GetPjrtApi",
                    detail: String::from("unexpected panic"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::RegisterIndexOverflow {
                    slot_index: 300,
                    max_registers: 255,
                },
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::InvalidDimensionCount {
                    num_dims: 16,
                    max_dims: 8,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::BufferSizeMismatch {
                    expected_bytes: 64,
                    actual_bytes: 16,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::UnknownCompilationPhase {
                    phase_name: String::from("unknown_phase"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidTransportType { transport_type: 99 },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidCallbackId { callback_id: -1 },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::from(winnow::error::ContextError::new()),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::HloLexerError {
                    offset: 4,
                    snippet: String::from("@bad"),
                    reason: String::from("unexpected token"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::UnexpectedToken {
                    expected: String::from("identifier"),
                    found: String::from("}"),
                    line: 3,
                    column: 12,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::UnexpectedEof {
                    expected: String::from("closing brace '}'"),
                    line: 10,
                    column: 1,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::UndefinedSsaValue {
                    name: String::from("%missing"),
                    line: 5,
                    column: 8,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::UndefinedAlias {
                    alias: String::from("#unknown_attr"),
                    line: 2,
                    column: 4,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::DialectVerificationError {
                    dialect: String::from("sdy"),
                    op: String::from("manual_computation"),
                    reason: String::from("missing manual_axes"),
                    line: 6,
                    column: 10,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::ShapeInferenceError {
                    op: String::from("stablehlo.add"),
                    reason: String::from("operand shape mismatch"),
                    line: 4,
                    column: 15,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidOpcode { raw_opcode: 0xff },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidReductionOp { raw_op: 99 },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::JsonSerializationError {
                    target: "DynamicMessage",
                    reason: String::from("invalid json"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                serde_json::from_str::<serde_json::Value>("invalid").map_or_else(
                    LibTpuError::from,
                    |_| {
                        LibTpuError::JsonSerializationFailed(SerdeJsonErrorWrapper(String::from(
                            "bad json",
                        )))
                    },
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::TocPayloadChecksumMismatch {
                    entry_name: String::from("vfc_pf_csrs.br"),
                    expected_md5_hex: String::from("00112233445566778899aabbccddeeff"),
                    actual_md5_hex: String::from("ffeeddccbbaa99887766554433221100"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::InvalidMlirBytecodeGrouping {
                    section_id: 2,
                    offset: 12,
                    reason: "truncated dialect group header",
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::VmemHeapAllocationFailed {
                    slot_index: 4,
                    requested_bytes: 67_108_864,
                    first_pc: 0,
                    last_pc: 10,
                    reason: "exceeds VMEM capacity",
                },
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::HardwareRingTimeout {
                    device_id: 0,
                    queue_id: 1,
                    completion_seq: 42,
                },
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::HardwareTimeout {
                    device_id: 0,
                    timeout_ms: 50,
                    pc_csr: 0x0,
                    run_status_csr: 0x0,
                    vwait_sync_csr: 0x0,
                    diagnostic: String::from("ASIC sequencer not booted"),
                },
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::ProtoDescriptorNotFound {
                    proto_name: String::from("missing.proto"),
                },
                PjrtErrorCode::NotFound,
            ),
            (
                LibTpuError::MemorySpaceAssignmentOom {
                    memory_space: "vmem",
                    requested_bytes: 33_554_432,
                    limit_bytes: 16_777_216,
                },
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::LloSchedulingError {
                    bundle_pc: 12,
                    slot_name: "MXU0",
                    reason: String::from("pipeline hazard"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::VliwIsaCodecError {
                    generation_code: "jfc",
                    bundle_offset: 64,
                    reason: String::from("invalid slot encoding"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::SparseCoreCodecError {
                    core_id: 0,
                    pc_offset: 8,
                    reason: String::from("invalid gather subopcode"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::EccUncorrectableFault {
                    device_id: 0,
                    memory_class: "HBM",
                    failing_address: 0x1000_0000,
                    syndrome: 0xDEAD,
                },
                PjrtErrorCode::DataLoss,
            ),
            (
                LibTpuError::CoordinationServiceError {
                    rpc_method: "Barrier",
                    task_id: 1,
                    status_code: 4,
                    message: String::from("barrier timed out"),
                },
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::IciRoutingError {
                    src_chip: 0,
                    dst_chip: 7,
                    reason: String::from("link down"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::MegascaleRuntimeFault {
                    slice_id: 1,
                    task_id: 2,
                    error_type: 1,
                    hang_error_type: 1,
                    message: String::from("slice hang"),
                },
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::MegascaleRuntimeFault {
                    slice_id: 1,
                    task_id: 2,
                    error_type: 3,
                    hang_error_type: 0,
                    message: String::from("cancelled"),
                },
                PjrtErrorCode::Cancelled,
            ),
            (
                LibTpuError::MegascaleRuntimeFault {
                    slice_id: 1,
                    task_id: 2,
                    error_type: 2,
                    hang_error_type: 0,
                    message: String::from("unrecoverable DCN fault"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::HibSequencerHandshakeFailed {
                    device_id: 0,
                    generation: "v4",
                    hib_status_csr: 0x0,
                    pll_lock_csr: 0x0,
                    reason: String::from("HIB reset_on_open still gated"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::ClockIslandUngateTimeout {
                    device_id: 0,
                    island_mask: 0x07,
                    observed_mask: 0x01,
                    timeout_ms: 50,
                },
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::DmaRingSubmissionError {
                    device_id: 0,
                    queue_index: 1,
                    head: 0,
                    tail: 1024,
                    reason: String::from("ring full"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::PatternFusionError {
                    pass_name: "PrngBitwiseFusionPass",
                    computation_name: String::from("main"),
                    reason: String::from("non-canonical rotation constant"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::SimdKernelShapeMismatch {
                    kernel_name: "neon_f32_8x12",
                    expected_bytes: 4096,
                    actual_bytes: 2048,
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::IciOpticalLinkError {
                    chip_id: 2,
                    port_index: 3,
                    link_status_csr: 0xDEAD_0003,
                    reason: String::from("PCS lock lost"),
                },
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::SparseCoreDispatchFailed {
                    device_id: 0,
                    subcore_id: 2,
                    status_csr: 0x80,
                    reason: String::from("SPMEM tile overflow"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::AutotuneFailure {
                    program_name: String::from("matmul_4096"),
                    candidate_count: 6,
                    reason: String::from("all candidates exceeded VMEM budget"),
                },
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::external_pjrt_proxy_load_failed(
                    String::from("/opt/libtpu_ext.so"),
                    "GetPjrtApi",
                    String::from("recursive self-dlopen blocked"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::abi_version_mismatch(
                    "PJRT_Api",
                    String::from("0.119"),
                    String::from("0.40"),
                    String::from("strict minor version mismatch"),
                ),
                PjrtErrorCode::Unimplemented,
            ),
            (
                LibTpuError::MegascaleDigestDecodeError {
                    callback_id: 7,
                    reason: String::from("truncated wire varint"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::StepwatchConfigError {
                    field: "stall_timeout_ms",
                    reason: String::from("must be positive"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::FrameworkInteropError {
                    framework: "torchtpu",
                    operation: "torch.compile",
                    reason: String::from("invalid strided host buffer view"),
                },
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::firmware_trace_replay_mismatch(
                    0,
                    "v5e",
                    3,
                    0x0001_0020,
                    0x0000_0007,
                    0x0000_0003,
                    String::from("PLL lock bit 2 did not settle"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::optical_serdes_training_timeout(2, 4, 0x0000_0005, 17, 250),
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::buffer_donation_alias_conflict(
                    String::from("adamw_step"),
                    1,
                    0,
                    String::from("input buffer already deleted"),
                ),
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::flash_attention_tiling_error(
                    String::from("gqa_flash"),
                    8,
                    3,
                    128,
                    String::from("q_heads must be divisible by kv_heads"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::numa_worker_topology_error(
                    0,
                    64,
                    String::from("0-abc"),
                    String::from("invalid CPU range token"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::embedding_scatter_bounds_error(
                    1_000_000,
                    16,
                    1_000_005,
                    String::from("row index >= table_rows"),
                ),
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::post_flr_microcode_handshake_failed(
                    0,
                    "v5e",
                    "reset_on_open_triggered",
                    0x0000_0010,
                    0x0403_a000,
                    String::from("0123456789abcdef"),
                    String::from("PXC clock island remained gated after FLR"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::hugepage_h2d_staging_error(
                    1,
                    1_073_741_824,
                    8,
                    2_097_152,
                    Some(12),
                    String::from("2 MiB hugepage slab pool exhausted"),
                ),
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::ici_hardware_ring_collective_error(
                    "AllReduce",
                    42,
                    0,
                    1,
                    7,
                    0xdead_0001,
                    String::from("peer SyncFlag 7 did not increment"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::sparse_core_coo_dma_queue_error(
                    0,
                    2,
                    1_000_000,
                    65_536,
                    524_288,
                    262_144,
                    String::from("unsplit COO tile exceeds SPMEM window"),
                ),
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::megatron_tp_fusion_error(
                    String::from("megatron_layer_0"),
                    3,
                    4096,
                    11_008,
                    String::from("tp_degree must divide hidden_size"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::symbol_export_manifest_error(
                    String::from("target/release/libtpu.so"),
                    4,
                    Some(String::from("GetPjrtApi")),
                    String::from("unsanctioned global symbols leaked"),
                ),
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::vfio_bar2_p2p_pinning_error(
                    2,
                    14,
                    1,
                    0x0002_0000_0000,
                    67_108_864,
                    Some(12),
                    String::from("VFIO_IOMMU_MAP_DMA quota exceeded"),
                ),
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::microcode_firmware_discovery_error(
                    0,
                    "v6e",
                    vec![String::from("/lib/firmware/google/ghostfish_hib.bin")],
                    0x0000_0004,
                    String::from("firmware image absent on guest VM"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::autodiff_backward_fusion_error(
                    "FlashAttentionBackwardFusionPass",
                    String::from("attn_bwd"),
                    4096,
                    2048,
                    String::from("missing saved LSE output slot"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::sparse_core_silicon_queue_timeout(
                    1,
                    0x0f,
                    0,
                    0x0000_0001,
                    0x0000_0000,
                    50_000,
                    String::from("SC0..SC3 COO dedup doorbell stalled"),
                ),
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::optical_rdma_pod_collective_error(
                    0,
                    3,
                    2,
                    0x0001,
                    1,
                    true,
                    String::from("PCS lane deskew lost; rerouted to multi-rail DCN"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::hardware_pmu_telemetry_error(
                    0,
                    "mxu",
                    0x0401_2000,
                    String::from("BAR0 PMU counter aperture gated"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::authenticated_hib_firmware_error(
                    0,
                    "v5p",
                    1,
                    [0xAB; 32],
                    0x0000_0008,
                    0x0000_0000,
                    String::from("signed HIB certificate absent on multi-tenant guest"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::amx_tile_configuration_error(
                    1_u64 << 18,
                    1,
                    4,
                    16,
                    64,
                    Some(1),
                    String::from("ARCH_REQ_XCOMP_PERM denied XTILEDATA"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::p2p_dmabuf_transfer_error(
                    0,
                    -1,
                    0x0020_0000,
                    4_194_304,
                    "CrossSocketHostBounceRequired",
                    Some(95),
                    String::from("VFIO_DEVICE_FEATURE_DMA_BUF unsupported on host kernel"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::mlir_dense_resource_borrow_error(
                    String::from("w_qkv_16384"),
                    536_870_912,
                    1024,
                    64,
                    String::from("truncated asm_resource_blob section"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::sparse_core_spmem_overlap_error(
                    0,
                    0x0f,
                    0x0004_0000,
                    4,
                    5,
                    16_777_216,
                    String::from("subcore SPMEM scratchpad window exceeded"),
                ),
                PjrtErrorCode::ResourceExhausted,
            ),
            (
                LibTpuError::optical_ocs_topology_reconfig_error(
                    0,
                    16,
                    3,
                    [3, 3, 3],
                    0x0002,
                    String::from("OCS wrap link open without DCN failover"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::vpu_subnormal_characterization_error(
                    "v5p",
                    "pallas.vpu.exp2",
                    0x0040_0000,
                    2,
                    1,
                    String::from("subnormal output not flushed to +0.0"),
                ),
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::pmu_silicon_ring_calibration_error(
                    0,
                    "mxu",
                    0x0401_2010,
                    0,
                    4096,
                    String::from("PLL reference divider reported zero kHz"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::hib_command_ring_interrupt_error(
                    0,
                    1,
                    12,
                    16,
                    9,
                    0x0004,
                    String::from("MSI-X completion eventfd timed out with PCIE_DEVSTA_FATAL_ERR"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::pcie_acs_p2p_topology_error(
                    String::from("0000:81:00.0"),
                    String::from("0000:84:00.0"),
                    Some(String::from("0000:80:01.0")),
                    0x001D,
                    14,
                    String::from("ACS P2P Request Redirect bit enabled on upstream switch"),
                ),
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::safetensors_checkpoint_format_error(
                    String::from("/mnt/nvme/model-00001-of-00004.safetensors"),
                    4096,
                    String::from("layers.0.wq.weight"),
                    536_870_912,
                    1_048_576,
                    String::from("tensor data_offsets exceed file payload"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::streaming_mlir_parameter_ingest_error(
                    String::from("w_gate_16384"),
                    7,
                    1_835_008,
                    536_870_912,
                    String::from("invalid hex nibble in dense resource stream"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::whole_step_training_donation_error(
                    "jax",
                    16384,
                    0,
                    4,
                    String::from("donated parameter buffer overlaps non-donated output slot"),
                ),
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::sparse_core_hardware_doorbell_error(
                    0,
                    2,
                    3,
                    256,
                    0x55,
                    String::from("SC2 V3 BAR0 descriptor ring completion fault"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::ironwood_mx_block_scale_error(
                    "f4e2m1fn",
                    "f8e8m0fnu",
                    32,
                    100,
                    vec![16, 4],
                    String::from("contraction K=100 is not divisible by MX block size 32"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::multi_slice_ptp_clock_sync_error(
                    1,
                    3,
                    -2500,
                    500,
                    42,
                    String::from("cross-host PTP offset exceeded 500ns XSpace correlation budget"),
                ),
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::pre_ungated_silicon_lease_error(
                    0,
                    -1,
                    String::from("/var/run/libtpu/vfio_lease.sock"),
                    "hypervisor_gated_guest_vm",
                    String::from("SCM_RIGHTS lease socket absent or clock islands gated"),
                ),
                PjrtErrorCode::FailedPrecondition,
            ),
            (
                LibTpuError::rdma_nic_dmabuf_registration_error(
                    String::from("mlx5_0"),
                    String::from("0000:84:00.0"),
                    12,
                    0x0020_0000,
                    67_108_864,
                    String::from("ibv_reg_dmabuf_mr rejected peer BAR2 aperture"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    String::from("/mnt/nvme/ckpt/manifest.ocdbt"),
                    String::from("params.layers_0.w_qkv"),
                    2,
                    134_217_728,
                    4096,
                    String::from("OCDBT leaf chunk span truncated before end of zarr tile"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::fused_backward_adamw_tile_error(
                    "streaming_outer_product_fp32_master",
                    4,
                    16384,
                    16384,
                    "f32",
                    String::from("moment tensor shape does not match master parameter"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::sparse_core_async_overlap_sync_error(
                    0,
                    0x0F,
                    2,
                    5,
                    16_777_216,
                    String::from("SC0..SC3 completion semaphore timed out waiting on TC0"),
                ),
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::multi_host_pod_collective_rendezvous_error(
                    String::from("v5p-16"),
                    1,
                    2,
                    8,
                    "all_reduce",
                    String::from("peer host rank 0 rendezvous barrier deadline exceeded"),
                ),
                PjrtErrorCode::DeadlineExceeded,
            ),
            (
                LibTpuError::ironwood_hardware_silicon_parity_error(
                    String::from("ironwood_mxfp4_megatron_dot"),
                    "mxfp4_e2m1_e8m0",
                    32,
                    9.5e-6,
                    2.5e-6,
                    String::from("MXFP4 E8M0 shared exponent rounding exceeded tolerance"),
                ),
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::multi_host_xspace_merge_error(
                    0,
                    4,
                    840,
                    50,
                    String::from("inter-host PTP clock drift exceeded 50ns XSpace merge budget"),
                ),
                PjrtErrorCode::OutOfRange,
            ),
            (
                LibTpuError::vfio_container_attach_error(
                    0,
                    3,
                    String::from("0000:00:04.0"),
                    String::from("VFIO_SET_IOMMU"),
                    Some(1),
                    String::from("VFIO_TYPE1v2_IOMMU permission denied"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::vfio_region_map_error(
                    0,
                    2,
                    0x1000_0000,
                    0x8000_0000,
                    None,
                    String::from("BAR2 mmap returned MAP_FAILED"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::physical_hib_bring_up_error(
                    0,
                    String::from("v6e"),
                    String::from("pll_lock"),
                    0x0001_0108,
                    0x1F,
                    0x01,
                    String::from("PLL lock mask did not converge before deadline"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::physical_hbm_dma_engine_error(
                    0,
                    0,
                    String::from("H2D"),
                    0x0040_0000,
                    0x0100_0000,
                    0xDEAD_0010,
                    String::from("HIB DMA queue 0 IOVA page fault"),
                ),
                PjrtErrorCode::Unavailable,
            ),
            (
                LibTpuError::deepsea_hardware_isa_encode_error(
                    String::from("glc"),
                    14,
                    String::from("vector_alu_0"),
                    String::from("vreg_dst"),
                    128,
                    String::from("vreg index 128 exceeds 6-bit register bank encoding"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::executable_relocation_segment_error(
                    String::from("CODE"),
                    165,
                    0x0100_0000,
                    65_536,
                    String::from("base_abi_version 165 != required 167"),
                ),
                PjrtErrorCode::InvalidArgument,
            ),
            (
                LibTpuError::hardware_asic_trap_error(
                    0,
                    String::from("TC0"),
                    0x0000_0440,
                    0x0000_0081,
                    String::from("dot_general.12"),
                    String::from("SCALAR_PROGRAM_ERROR_DATA asserted illegal instruction trap"),
                ),
                PjrtErrorCode::Internal,
            ),
            (
                LibTpuError::physical_ici_fabric_error(
                    0,
                    2,
                    1,
                    0x0000_0004,
                    19,
                    String::from("optical SerDes PCS lane alignment lost on +Y port"),
                ),
                PjrtErrorCode::Unavailable,
            ),
        ];

        // Verify exact bijective round-trip for all 8 real-silicon variants across StatusProto,
        // TpuCoreStatus, SiliconErrorEnvelopeProto, and MegascaleErrorDigestEventProto.
        let silicon_variants = [
            LibTpuError::vfio_container_attach_error(
                0,
                2,
                String::from("0000:00:04.0"),
                String::from("VFIO_GROUP_GET_DEVICE_FD"),
                Some(16),
                String::from("device group busy"),
            ),
            LibTpuError::vfio_region_map_error(
                1,
                0,
                0,
                0x0400_0000,
                Some(12),
                String::from("BAR0 mmap ENOMEM"),
            ),
            LibTpuError::physical_hib_bring_up_error(
                0,
                String::from("v5p"),
                String::from("clock_island_ungate"),
                0x0001_0118,
                0x3F,
                0x1F,
                String::from("SparseCore island remained gated"),
            ),
            LibTpuError::physical_hbm_dma_engine_error(
                2,
                1,
                String::from("D2H"),
                0x0080_0000,
                0x0200_0000,
                0x0000_0008,
                String::from("HIB D2H descriptor ring timeout"),
            ),
            LibTpuError::deepsea_hardware_isa_encode_error(
                String::from("vfc"),
                7,
                String::from("scalar_alu_1"),
                String::from("sreg_src0"),
                64,
                String::from("out-of-range scalar register"),
            ),
            LibTpuError::executable_relocation_segment_error(
                String::from("DATA"),
                167,
                0x0200_0000,
                131_072,
                String::from("DATA segment overlaps CODE segment"),
            ),
            LibTpuError::hardware_asic_trap_error(
                3,
                String::from("SC0"),
                0x0000_0120,
                0x0000_0002,
                String::from("sparse_gather.4"),
                String::from("SYNC_FLAG_OVERFLOW_REMOTE_ERROR_DATA trap"),
            ),
            LibTpuError::physical_ici_fabric_error(
                1,
                4,
                3,
                0x0000_0000,
                7,
                String::from("uncorrectable ICI FEC syndrome"),
            ),
        ];
        for sil_err in &silicon_variants {
            assert!(sil_err.payloads().len() >= 3);
            let status_pb = sil_err.to_status_proto();
            assert_eq!(
                LibTpuError::from_status_proto(&status_pb),
                Err(sil_err.clone())
            );
            let core_st = crate::driver::TpuCoreStatus::from_error(sil_err.clone());
            assert_eq!(core_st.to_result(), Err(sil_err.clone()));
            let digest_ev = sil_err.to_megascale_error_digest_event_proto();
            assert_eq!(
                LibTpuError::from_megascale_error_digest_event_proto(&digest_ev),
                Err(sil_err.clone())
            );
        }
        assert!(crate::driver::TpuCoreStatus::ok().to_result().is_ok());
        let mut raw_core_st = crate::driver::TpuCoreStatus::new(14, String::from("unavail"));
        raw_core_st.error = None;
        assert!(raw_core_st.to_result().is_err());
        assert!(
            LibTpuError::from_silicon_error_envelope_proto(
                &crate::proto::SiliconErrorEnvelopeProto {
                    variant_tag: String::from("UnknownTag"),
                    ..crate::proto::SiliconErrorEnvelopeProto::default()
                }
            )
            .is_none()
        );
        assert!(
            LibTpuError::from_megascale_error_digest_event_proto(
                &crate::proto::MegascaleErrorDigestEventProto::default()
            )
            .is_ok()
        );
        let non_sil_digest =
            LibTpuError::NullPointer { parameter: "p" }.to_megascale_error_digest_event_proto();
        assert!(LibTpuError::from_megascale_error_digest_event_proto(&non_sil_digest).is_err());
        let hang_digest = LibTpuError::SyncFlagTimeout {
            device_id: 0,
            sync_flag_id: 1,
            expected_value: 2,
            actual_value: 1,
        }
        .to_megascale_error_digest_event_proto();
        assert!(LibTpuError::from_megascale_error_digest_event_proto(&hang_digest).is_err());
        let bad_hex_digest = crate::proto::MegascaleErrorDigestEventProto {
            metadata: None,
            payload: Some(crate::proto::MegascaleErrorDigestEventPayloadProto {
                potential_cause: String::from("silicon_env:zz00"),
                ..crate::proto::MegascaleErrorDigestEventPayloadProto::default()
            }),
        };
        assert!(LibTpuError::from_megascale_error_digest_event_proto(&bad_hex_digest).is_err());
        for cause in [
            String::from("silicon_env:a"),
            String::from("silicon_env:0z00"),
            String::from("silicon_env:ffff"),
            String::from("silicon_env:"),
        ] {
            let ev = crate::proto::MegascaleErrorDigestEventProto {
                metadata: None,
                payload: Some(crate::proto::MegascaleErrorDigestEventPayloadProto {
                    potential_cause: cause,
                    formatted_digest: String::new(),
                    ..crate::proto::MegascaleErrorDigestEventPayloadProto::default()
                }),
            };
            assert!(LibTpuError::from_megascale_error_digest_event_proto(&ev).is_err());
        }

        assert!(LibTpuError::from_status_proto(&crate::proto::StatusProto::default()).is_ok());
        assert!(
            LibTpuError::from_megascale_runtime_error_proto(
                &crate::proto::MegaScaleRuntimeErrorProto::default()
            )
            .is_ok()
        );
        let hang_err = LibTpuError::SyncFlagTimeout {
            device_id: 0,
            sync_flag_id: 1,
            expected_value: 2,
            actual_value: 1,
        };
        assert_eq!(hang_err.to_megascale_runtime_error_proto().error_type, 1);

        let mut corrupt_sil_status = crate::proto::StatusProto {
            code: 13,
            message: String::from("corrupt silicon envelope fallback"),
            payload: std::collections::BTreeMap::new(),
        };
        corrupt_sil_status.payload.insert(
            String::from("type.googleapis.com/libtpu.ext.deepsea.SiliconErrorEnvelopeProto"),
            vec![0xFF],
        );
        assert!(LibTpuError::from_status_proto(&corrupt_sil_status).is_err());

        let mut empty_sil_status = crate::proto::StatusProto {
            code: 13,
            message: String::from("empty silicon envelope fallback"),
            payload: std::collections::BTreeMap::new(),
        };
        empty_sil_status.payload.insert(
            String::from("type.googleapis.com/libtpu.ext.deepsea.SiliconErrorEnvelopeProto"),
            Vec::new(),
        );
        assert!(LibTpuError::from_status_proto(&empty_sil_status).is_err());

        let mut corrupt_ms_status = crate::proto::StatusProto {
            code: 13,
            message: String::from("corrupt payload fallback"),
            payload: std::collections::BTreeMap::new(),
        };
        corrupt_ms_status.payload.insert(
            String::from(
                "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
            ),
            vec![0xFF],
        );
        assert!(LibTpuError::from_status_proto(&corrupt_ms_status).is_err());

        let mut zero_ms_status = crate::proto::StatusProto {
            code: 13,
            message: String::from("zero ms type fallback"),
            payload: std::collections::BTreeMap::new(),
        };
        zero_ms_status.payload.insert(
            String::from(
                "type.googleapis.com/xla.megascale.runtime.external.MegaScaleRuntimeError",
            ),
            Vec::new(),
        );
        assert!(LibTpuError::from_status_proto(&zero_ms_status).is_err());

        for (err, expected_code) in variants {
            let status_pb = err.to_status_proto();
            assert_eq!(status_pb.code, expected_code.as_raw());
            let roundtrip_err = LibTpuError::from_status_proto(&status_pb);
            assert!(roundtrip_err.is_err());
            if let Err(reconstructed) = roundtrip_err {
                assert_eq!(reconstructed.error_code(), expected_code);
            }
            let cloned = err.clone();
            assert_eq!(cloned.to_string(), err.to_string());
            assert_eq!(cloned.error_code(), expected_code);
            assert_eq!(cloned.pjrt_code(), expected_code);
            assert_eq!(cloned.pjrt_error_code(), expected_code);
            assert_eq!(cloned.abseil_code(), expected_code);
            assert_eq!(cloned.abseil_status_code(), expected_code);
            assert_eq!(cloned.to_c_status_code(), expected_code.as_raw());
            assert_eq!(cloned.tensorflow_error_code(), expected_code.as_raw());
            let _ = cloned.megascale_error_type();
            assert_ne!(cloned.category(), "");
            assert_eq!(
                cloned.is_retriable(),
                matches!(
                    expected_code,
                    PjrtErrorCode::Unavailable | PjrtErrorCode::DeadlineExceeded
                )
            );
            assert_eq!(
                cloned.sdk_error_code(),
                LibtpuSdkErrorCode::from_pjrt_code(expected_code)
            );
            assert_eq!(
                cloned.sdk_code(),
                LibtpuSdkErrorCode::from_pjrt_code(expected_code)
            );
            let payloads = cloned.payloads();
            assert!(payloads.len() >= 2);
            assert_eq!(
                payloads.first().map(|p| p.key.as_str()),
                Some("type.googleapis.com/xla.TpuErrorPayload")
            );
            assert_eq!(
                payloads.get(1).map(|p| p.key.as_str()),
                Some("type.googleapis.com/xla.StatusCode")
            );
            let _ = cloned.is_predetermined_error();
            let _ = cloned.is_cancellation_placeholder_error();
            let cloned_payload = payloads.clone();
            assert_eq!(payloads, cloned_payload);
            assert_ne!(format!("{payloads:?}"), "");
            assert_ne!(cloned.to_string(), "");
            assert_ne!(format!("{cloned:?}"), "");
            let (grpc_code, grpc_msg) = cloned.clone().grpc_status_and_message();
            assert_eq!(grpc_code, expected_code.as_raw());
            assert_ne!(grpc_msg, "");
            assert!(cloned.source().is_none());
        }
    }
}
