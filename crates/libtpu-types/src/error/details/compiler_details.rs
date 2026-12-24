//! Boxed diagnostic `*Detail` payloads for MLIR, HLO, LLO, ISA, and `SparseCore` errors.

use derive_more::Display;

/// Boxed diagnostic payload for [`crate::error::LibTpuError::BufferDonationAliasConflict`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::FlashAttentionTilingError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::EmbeddingScatterBoundsError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::SparseCoreCooDmaQueueError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::MegatronTpFusionError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::AutodiffBackwardFusionError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::SparseCoreSiliconQueueTimeout`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::MlirDenseResourceBorrowError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::SparseCoreSpmemOverlapError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::VpuSubnormalCharacterizationError`] keeping `size_of::<LibTpuError>() <= 96` under
///
/// `variant_size_differences = "deny"`.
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::StreamingMlirParameterIngestError`] keeping `size_of::<LibTpuError>() <= 96` under
///
/// `variant_size_differences = "deny"`.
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::WholeStepTrainingDonationError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::SparseCoreHardwareDoorbellError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::IronwoodMxBlockScaleError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::FusedBackwardAdamWTileError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::SparseCoreAsyncOverlapSyncError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::IronwoodHardwareSiliconParityError`] keeping `size_of::<LibTpuError>() <= 96` under
///
/// `variant_size_differences = "deny"`.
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::DeepseaHardwareIsaEncodeError`] keeping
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::ExecutableRelocationSegmentError`] keeping `size_of::<LibTpuError>() <= 96` under
///
/// `variant_size_differences = "deny"`.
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

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PagedKvCacheBlockTableError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Paged KV-cache block-table error at batch {batch_index} logical_block {logical_block} (block_id={block_id}, physical_blocks={num_physical_blocks}, page_tokens={page_block_tokens}): {reason}"
)]
pub struct PagedKvCacheBlockTableDetail {
    /// Zero-based sequence index in the active continuous batch.
    pub batch_index: usize,
    /// Zero-based logical page index along the sequence context length.
    pub logical_block: usize,
    /// Signed physical KV page block identifier read from `block_tables[batch_index, logical_block]`.
    pub block_id: i32,
    /// Total number of allocated physical KV cache pages (`NumPages`).
    pub num_physical_blocks: usize,
    /// Number of tokens stored per physical KV cache page (`PageSize`).
    pub page_block_tokens: usize,
    /// Detailed Pallas Ragged Paged KV-Cache block-table bounds diagnostic.
    pub reason: String,
}
