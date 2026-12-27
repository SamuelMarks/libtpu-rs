//! Boxed WebGPU, WGSL shader lowering, in-WGSL VLIW VM trap, and WebAssembly runtime error payloads.

use derive_more::{Display, Error};

/// Diagnostic payload for `WebGPU` adapter discovery failures (`WebGpuAdapterUnavailableDetail`).
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "WebGPU adapter unavailable (power_preference={power_preference}, backend_mask={backend_mask}, fallback_active={fallback_active}): {reason}"
)]
pub struct WebGpuAdapterUnavailableDetail {
    /// Requested `wgpu` / `navigator.gpu` power preference (`"high_performance"` or `"low_power"`).
    pub power_preference: &'static str,
    /// Candidate backend API mask (`"webgpu"`, `"metal"`, `"vulkan"`, `"dx12"`, or `"primary"`).
    pub backend_mask: &'static str,
    /// Whether automatic fallback to `VirtualVfioGasketDevice` (`WasmSimd128` / host SIMD) is active.
    pub fallback_active: bool,
    /// Detailed adapter discovery failure reason.
    pub reason: String,
}

/// Diagnostic payload for `WebGPU` / `wgpu` buffer, pipeline, or queue execution failures (`WebGpuDeviceExecutionDetail`).
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "WebGPU device {device_id} execution error during '{operation}' (bytes={buffer_bytes}, limit={adapter_limit_bytes}): {reason}"
)]
pub struct WebGpuDeviceExecutionDetail {
    /// Logical TPU device ordinal (`0..N`).
    pub device_id: u32,
    /// Failing `WebGPU` / `wgpu` operation name (e.g., `"create_buffer"`, `"map_async"`, `"submit"`).
    pub operation: &'static str,
    /// Requested buffer or dispatch byte footprint.
    pub buffer_bytes: u64,
    /// Reported `GPUDevice` / `wgpu::Limits` byte ceiling (`0` when not applicable).
    pub adapter_limit_bytes: u64,
    /// Detailed execution failure diagnostic.
    pub reason: String,
}

/// Diagnostic payload for `CompiledProgram` -> `WGSL` compute shader lowering failures (`WgslShaderLoweringDetail`).
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "WGSL shader lowering failed at bundle {bundle_index} (opcode={opcode}, dtype={element_type}): {reason}"
)]
pub struct WgslShaderLoweringDetail {
    /// Symbolic `TpuOpCode` mnemonic being lowered.
    pub opcode: &'static str,
    /// Symbolic `OpenXLA` `ElementType` mnemonic.
    pub element_type: &'static str,
    /// Zero-based `TpuInstructionBundle` index within `CompiledProgram`.
    pub bundle_index: usize,
    /// Detailed WGSL lowering failure reason.
    pub reason: String,
}

/// Diagnostic payload for in-WGSL raw `DeepSea` VLIW / `SparseCore` bitstream VM traps (`WgslVliwBitstreamTrapDetail`).
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "WGSL VLIW bitstream trap '{trap_kind}' on core {core_id} (isa={isa_code}, pc={pc_byte_offset:#x}, expected={expected_byte:#04x}, observed={observed_byte:#04x}): {reason}"
)]
pub struct WgslVliwBitstreamTrapDetail {
    /// Short ISA codec mnemonic (`"jfc"`, `"dfc"`, `"pfc"`, `"vfc"`, `"gfc"`, `"iwc"`, `"sc_v2"`, `"sc_v3"`).
    pub isa_code: &'static str,
    /// Executing virtual `TensorCore` / `SparseCore` ordinal.
    pub core_id: u32,
    /// Faulting byte offset within `IMEM`.
    pub pc_byte_offset: u32,
    /// Symbolic trap classification (`"invalid_bundle_magic"`, `"highway_hash_tag_mismatch"`, etc.).
    pub trap_kind: &'static str,
    /// Expected magic or `HighwayHash64` tag byte.
    pub expected_byte: u8,
    /// Observed magic or `HighwayHash64` tag byte read from `IMEM`.
    pub observed_byte: u8,
    /// Detailed trap explanation.
    pub reason: String,
}

/// Diagnostic payload for unsupported `WebAssembly` host capabilities (`WasmRuntimeUnsupportedDetail`).
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display("WebAssembly capability '{feature}' unsupported on target '{target_triple}': {reason}")]
pub struct WasmRuntimeUnsupportedDetail {
    /// Active compilation target triple (e.g., `"wasm32-unknown-unknown"`).
    pub target_triple: &'static str,
    /// Unsupported capability identifier (e.g., `"posix_tcp_socket"`, `"shared_array_buffer_workers"`).
    pub feature: &'static str,
    /// Detailed explanation and suggested configuration or fallback.
    pub reason: String,
}
