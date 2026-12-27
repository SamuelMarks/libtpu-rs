//! Dependency-injected `WgpuRuntimePort` abstraction decoupling `WgpuTpuHal` from physical GPU drivers (`runtime_port.rs`).
//!
//! Enables `100.00%` deterministic function, line, and branch test coverage on headless CI runners via
//! [`crate::software_wgsl_backend::DeterministicWgslSoftwareBackend`] while executing identically over
//! Apple Metal, Linux Vulkan, Windows DirectX 12, and Browser `navigator.gpu` via
//! [`crate::real_wgpu_backend::RealWgpuBackend`].

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use libtpu_core::compiler::CompiledProgram;
use libtpu_proto::{WebGpuAdapterTelemetryProto, WgslComputeStageProto};
use libtpu_types::{
    LibTpuResult, TpuGeneration, WgpuAdapterFeatureMask, WgpuBufferHandleId, WgslPipelineDigest64,
};

/// Boxed future alias returned by [`WgpuRuntimePort::read_buffer_async`] and [`WgpuRuntimePort::submit_command_batch_async`].
#[cfg(not(target_family = "wasm"))]
pub type WgpuPortFuture<'a, T> = Pin<Box<dyn Future<Output = LibTpuResult<T>> + Send + 'a>>;

/// Single-threaded Wasm boxed future alias returned by [`WgpuRuntimePort::read_buffer_async`] on `wasm32`.
#[cfg(target_family = "wasm")]
pub type WgpuPortFuture<'a, T> = Pin<Box<dyn Future<Output = LibTpuResult<T>> + 'a>>;

/// Strongly-typed handle identifying a compiled `wgpu::ComputePipeline` inside a [`WgpuRuntimePort`] (`WgpuCompiledPipelineId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WgpuCompiledPipelineId(pub u64);

/// Execution payload kind attached to a [`WgpuCommandBatchSpec`] so software and hardware backends
/// share one strongly-typed command submission descriptor (`WgpuBatchWorkloadKind`).
#[derive(Debug, Clone)]
pub enum WgpuBatchWorkloadKind {
    /// Structured ahead-of-time `WGSL` compute stages lowered from a [`CompiledProgram`].
    StructuredProgram {
        /// Target Cloud TPU generation (`V2`–`V7x`).
        generation: TpuGeneration,
        /// Lowered [`CompiledProgram`] reference.
        program: Arc<CompiledProgram>,
        /// Input storage buffer handles aligned with `program.parameter_shapes`.
        input_buffers: Vec<WgpuBufferHandleId>,
        /// Output storage buffer handles aligned with `program.output_shapes`.
        output_buffers: Vec<WgpuBufferHandleId>,
    },
    /// `@workgroup_size(128, 1, 1)` in-WGSL raw binary `DeepSea` VLIW (`jfc`–`iwc`) & `SparseCore` (`V2`/`V3`) VM pass sequence.
    RawVliwBitstreamVm {
        /// Target Cloud TPU generation (`V2`–`V7x`).
        generation: TpuGeneration,
        /// Storage buffer `@binding(0)` holding raw `TensorCore` `IMEM` words.
        imem_buffer: WgpuBufferHandleId,
        /// Byte length of the raw `TensorCore` `IMEM` payload.
        imem_byte_len: usize,
        /// Storage buffer `@binding(1)` holding optional raw `SparseCore` `SC_IMEM` words.
        sc_imem_buffer: WgpuBufferHandleId,
        /// Byte length of the raw `SparseCore` `SC_IMEM` payload (`0` when absent).
        sc_imem_byte_len: usize,
        /// Storage buffer `@binding(2)` holding compact `CMEM` `.rodata` attribute descriptor words.
        cmem_attr_buffer: WgpuBufferHandleId,
        /// Optional serialized `LTPUEXEC` `.rodata` payload when lowered from a structured [`CompiledProgram`].
        cmem_rodata_bytes: Vec<u8>,
        /// Storage buffer `@binding(3)` holding flat `HBM` input/output words.
        hbm_buffer: WgpuBufferHandleId,
        /// Storage buffer `@binding(4)` holding the 256-slot `VREG` tile arena.
        vreg_arena_buffer: WgpuBufferHandleId,
        /// Storage buffer `@binding(5)` holding the `VMEM` scratchpad arena.
        vmem_arena_buffer: WgpuBufferHandleId,
        /// Storage buffer `@binding(6)` holding the `1024 x 32` B `HardwareTraceRingRecord` buffer.
        trace_ring_buffer: WgpuBufferHandleId,
        /// Storage buffer `@binding(7)` holding the 12-word `vm_status_out` summary/trap array.
        vm_status_buffer: WgpuBufferHandleId,
        /// Per-input `(hbm_byte_offset, byte_len)` slices staged inside `hbm_buffer`.
        input_slices: Vec<(u64, usize)>,
        /// Per-output `(hbm_byte_offset, byte_len)` slices read back from `hbm_buffer` or `vreg_arena_buffer`.
        output_slices: Vec<(u64, usize)>,
        /// Whether `32`-byte `HardwareTraceRingRecord` emission is enabled.
        profiler_active: bool,
    },
}

/// Single compute pass dispatch entry within a [`WgpuCommandBatchSpec`] (`WgpuDispatchPassSpec`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgpuDispatchPassSpec {
    /// Compiled compute pipeline handle returned by [`WgpuRuntimePort::compile_compute_pipeline`].
    pub pipeline_id: WgpuCompiledPipelineId,
    /// `Blake3` 64-bit pipeline tag.
    pub pipeline_digest: WgslPipelineDigest64,
    /// Originating [`WgslComputeStageProto`] metadata (`entry_point`, workgroup & dispatch extents).
    pub stage: WgslComputeStageProto,
    /// Ordered storage buffer handles bound at `@group(0) @binding(0..N)`.
    pub bound_buffers: Vec<WgpuBufferHandleId>,
}

/// Atomic multi-pass GPU command buffer submission descriptor (`WgpuCommandBatchSpec`).
#[derive(Debug, Clone)]
pub struct WgpuCommandBatchSpec {
    /// Human-readable debug label attached to the `wgpu::CommandEncoder`.
    pub label: String,
    /// Ordered `@compute` pass dispatches recorded into one command buffer.
    pub passes: Vec<WgpuDispatchPassSpec>,
    /// Semantic workload metadata enabling software and hardware backends to bind storage slabs uniformly.
    pub workload: WgpuBatchWorkloadKind,
    /// Whether WebGPU `TIMESTAMP_QUERY` pass timing should be sampled when supported by the adapter.
    pub capture_timestamps: bool,
}

/// Timing and execution telemetry returned upon completion of a [`WgpuCommandBatchSpec`] (`WgpuBatchExecutionMetrics`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WgpuBatchExecutionMetrics {
    /// Number of `@compute` passes submitted in the command buffer.
    pub passes_dispatched: u32,
    /// Per-pass GPU execution durations in nanoseconds from `TIMESTAMP_QUERY` (empty when unsupported).
    pub pass_durations_ns: Vec<u64>,
    /// Total batch wall/GPU duration in nanoseconds.
    pub total_duration_ns: u64,
}

/// Port trait abstracting `wgpu` / Browser `WebGPU` device, buffer, pipeline, and queue operations (`WgpuRuntimePort`).
pub trait WgpuRuntimePort: Send + Sync + std::fmt::Debug {
    /// Returns negotiated [`WgpuAdapterFeatureMask`] flags (`SHADER_F16`, `TIMESTAMP_QUERY`, etc.).
    fn adapter_features(&self) -> WgpuAdapterFeatureMask;

    /// Snapshots [`WebGpuAdapterTelemetryProto`] describing adapter limits, backend API, and pipeline counts.
    ///
    /// # Arguments
    ///
    /// * `cached_pipelines` - Number of resident pipelines in [`crate::pipeline_cache::WgslPipelineCache`].
    /// * `active_mode` - Canonical active [`libtpu_types::WgslDispatchMode`] label.
    fn adapter_telemetry(
        &self,
        cached_pipelines: u64,
        active_mode: &str,
    ) -> WebGpuAdapterTelemetryProto;

    /// Allocates a GPU `STORAGE | COPY_SRC | COPY_DST` buffer of `size_bytes` (`>= 4` bytes, 4-byte aligned).
    ///
    /// # Arguments
    ///
    /// * `size_bytes` - Requested byte capacity.
    /// * `label` - Diagnostic buffer label.
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_types::LibTpuError::WebGpuDeviceExecutionError`] if `size_bytes` exceeds adapter limits or VRAM is exhausted.
    fn create_storage_buffer(
        &self,
        size_bytes: u64,
        label: &str,
    ) -> LibTpuResult<WgpuBufferHandleId>;

    /// Destroys a previously allocated GPU storage buffer handle.
    ///
    /// # Arguments
    ///
    /// * `handle` - Buffer handle returned by [`Self::create_storage_buffer`].
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_types::LibTpuError::WebGpuDeviceExecutionError`] if `handle` is unknown.
    fn destroy_storage_buffer(&self, handle: WgpuBufferHandleId) -> LibTpuResult<()>;

    /// Uploads `data` to `handle` starting at `offset_bytes` (`queue.write_buffer`).
    ///
    /// # Arguments
    ///
    /// * `handle` - Destination storage buffer handle.
    /// * `offset_bytes` - Byte offset inside `handle`.
    /// * `data` - Host byte payload.
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_types::LibTpuError::WebGpuDeviceExecutionError`] if `handle` is invalid or `offset_bytes + data.len()` overflows the buffer.
    fn write_buffer(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        data: &[u8],
    ) -> LibTpuResult<()>;

    /// Copies `len_bytes` from `(src, src_offset)` to `(dst, dst_offset)` entirely on the GPU.
    ///
    /// # Arguments
    ///
    /// * `src` - Source storage buffer handle.
    /// * `src_offset` - Byte offset in `src`.
    /// * `dst` - Destination storage buffer handle.
    /// * `dst_offset` - Byte offset in `dst`.
    /// * `len_bytes` - Number of bytes to copy.
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_types::LibTpuError::WebGpuDeviceExecutionError`] on invalid handles or out-of-bounds ranges.
    fn copy_buffer_to_buffer(
        &self,
        src: WgpuBufferHandleId,
        src_offset: u64,
        dst: WgpuBufferHandleId,
        dst_offset: u64,
        len_bytes: u64,
    ) -> LibTpuResult<()>;

    /// Reads `len_bytes` synchronously from `handle` at `offset_bytes` (supported on native Metal/Vulkan/DX12 and software backend).
    ///
    /// # Arguments
    ///
    /// * `handle` - Source storage buffer handle.
    /// * `offset_bytes` - Byte offset inside `handle`.
    /// * `len_bytes` - Number of bytes to read back.
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_types::LibTpuError::WasmRuntimeUnsupported`] if called synchronously on a browser UI thread,
    /// or [`libtpu_types::LibTpuError::WebGpuDeviceExecutionError`] on buffer-map failure.
    fn read_buffer_blocking(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        len_bytes: usize,
    ) -> LibTpuResult<Vec<u8>>;

    /// Reads `len_bytes` asynchronously from `handle` at `offset_bytes` (`GPUBuffer.mapAsync(GPUMapMode.READ)`).
    ///
    /// # Arguments
    ///
    /// * `handle` - Source storage buffer handle.
    /// * `offset_bytes` - Byte offset inside `handle`.
    /// * `len_bytes` - Number of bytes to read back.
    fn read_buffer_async(
        &self,
        handle: WgpuBufferHandleId,
        offset_bytes: u64,
        len_bytes: usize,
    ) -> WgpuPortFuture<'_, Vec<u8>>;

    /// Compiles a `WGSL` `@compute` shader stage into a reusable [`WgpuCompiledPipelineId`].
    ///
    /// # Arguments
    ///
    /// * `stage` - Lowered [`WgslComputeStageProto`].
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_types::LibTpuError::WebGpuDeviceExecutionError`] if `WGSL` validation or pipeline creation fails.
    fn compile_compute_pipeline(
        &self,
        stage: &WgslComputeStageProto,
    ) -> LibTpuResult<WgpuCompiledPipelineId>;

    /// Submits an atomic multi-pass [`WgpuCommandBatchSpec`] synchronously.
    ///
    /// # Arguments
    ///
    /// * `batch` - Multi-pass command batch specification.
    ///
    /// # Errors
    ///
    /// Returns [`libtpu_types::LibTpuError::WebGpuDeviceExecutionError`] on GPU execution or device-lost failure.
    fn submit_command_batch(
        &self,
        batch: &WgpuCommandBatchSpec,
    ) -> LibTpuResult<WgpuBatchExecutionMetrics>;

    /// Submits an atomic multi-pass [`WgpuCommandBatchSpec`] asynchronously (browser `WebGPU` & native compatible).
    ///
    /// # Arguments
    ///
    /// * `batch` - Multi-pass command batch specification.
    fn submit_command_batch_async<'a>(
        &'a self,
        batch: &'a WgpuCommandBatchSpec,
    ) -> WgpuPortFuture<'a, WgpuBatchExecutionMetrics>;
}
