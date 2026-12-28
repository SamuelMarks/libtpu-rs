//! Lossless `SiliconErrorEnvelopeProto` bidirectional wire conversions for `WebGPU`, `WGSL`, and Wasm
//! [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;

/// Maps wire strings back to static `WebGPU` power preference labels.
///
/// # Arguments
///
/// * `raw` - Decoded power preference label.
fn intern_power_pref(raw: &str) -> &'static str {
    match raw {
        "low_power" => "low_power",
        _ => "high_performance",
    }
}

/// Maps wire strings back to static `WebGPU` backend API mask labels.
///
/// # Arguments
///
/// * `raw` - Decoded backend mask label.
fn intern_backend_mask(raw: &str) -> &'static str {
    match raw {
        "metal" => "metal",
        "vulkan" => "vulkan",
        "dx12" => "dx12",
        "primary" => "primary",
        _ => "webgpu",
    }
}

/// Maps wire strings back to static `WebGPU` operation labels.
///
/// # Arguments
///
/// * `raw` - Decoded `WebGPU` operation label.
fn intern_webgpu_op(raw: &str) -> &'static str {
    match raw {
        "map_async" => "map_async",
        "submit" => "submit",
        "create_compute_pipeline" => "create_compute_pipeline",
        _ => "create_buffer",
    }
}

/// Maps wire strings back to static `TpuOpCode` mnemonics for WGSL lowering errors.
///
/// # Arguments
///
/// * `raw` - Decoded opcode mnemonic.
fn intern_wgsl_opcode(raw: &str) -> &'static str {
    match raw {
        "Convolution" => "Convolution",
        "FlashAttentionFused" => "FlashAttentionFused",
        "CustomCall" => "CustomCall",
        _ => "DotGeneralF32",
    }
}

/// Maps wire strings back to static `ElementType` mnemonics for WGSL lowering errors.
///
/// # Arguments
///
/// * `raw` - Decoded element type mnemonic.
fn intern_wgsl_dtype(raw: &str) -> &'static str {
    match raw {
        "BF16" => "BF16",
        "F8E4M3FN" => "F8E4M3FN",
        "C128" => "C128",
        _ => "F32",
    }
}

/// Maps wire strings back to static ISA codec mnemonics for WGSL VLIW traps.
///
/// # Arguments
///
/// * `raw` - Decoded ISA codec mnemonic.
fn intern_vliw_isa(raw: &str) -> &'static str {
    match raw {
        "jfc" => "jfc",
        "dfc" => "dfc",
        "pfc" => "pfc",
        "vfc" => "vfc",
        "iwc" => "iwc",
        "sc_v2" => "sc_v2",
        "sc_v3" => "sc_v3",
        _ => "gfc",
    }
}

/// Maps wire strings back to static WGSL VLIW trap classification labels.
///
/// # Arguments
///
/// * `raw` - Decoded trap kind label.
fn intern_vliw_trap_kind(raw: &str) -> &'static str {
    match raw {
        "misaligned_imem_length" => "misaligned_imem_length",
        "highway_hash_tag_mismatch" => "highway_hash_tag_mismatch",
        "invalid_sparsecore_magic" => "invalid_sparsecore_magic",
        "sparsecore_highway_tag_mismatch" => "sparsecore_highway_tag_mismatch",
        "invalid_sparsecore_opcode" => "invalid_sparsecore_opcode",
        "out_of_bounds_hbm_dma" => "out_of_bounds_hbm_dma",
        _ => "invalid_bundle_magic",
    }
}

/// Maps wire strings back to static `WebAssembly` target triple labels.
///
/// # Arguments
///
/// * `raw` - Decoded target triple label.
fn intern_wasm_triple(raw: &str) -> &'static str {
    match raw {
        "wasm32-wasip1" => "wasm32-wasip1",
        "wasm32-wasip2" => "wasm32-wasip2",
        "wasm32-unknown-emscripten" => "wasm32-unknown-emscripten",
        _ => "wasm32-unknown-unknown",
    }
}

/// Maps wire strings back to static `WebAssembly` capability identifiers.
///
/// # Arguments
///
/// * `raw` - Decoded capability identifier.
fn intern_wasm_feature(raw: &str) -> &'static str {
    match raw {
        "shared_array_buffer_workers" => "shared_array_buffer_workers",
        _ => "posix_tcp_socket",
    }
}

/// Encodes a `WebGPU`, `WGSL`, or Wasm [`LibTpuError`] variant into [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `err` - Candidate [`LibTpuError`] reference.
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn to_web_wgsl_silicon_envelope(
    err: &LibTpuError,
) -> Option<crate::SiliconErrorEnvelopeProto> {
    let pjrt_code = err.error_code().as_raw();
    match err {
        LibTpuError::WebGpuAdapterUnavailable(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("WebGpuAdapterUnavailable"),
            pjrt_code,
            region_or_port: u32::from(d.fallback_active),
            subsystem: String::from(d.power_preference),
            context_label: String::from(d.backend_mask),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::WebGpuDeviceExecutionError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("WebGpuDeviceExecutionError"),
            pjrt_code,
            device_or_chip_id: d.device_id,
            primary_addr: d.buffer_bytes,
            expected_or_mask: d.adapter_limit_bytes,
            subsystem: String::from(d.operation),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::WgslShaderLoweringError(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("WgslShaderLoweringError"),
            pjrt_code,
            primary_addr: d.bundle_index as u64,
            subsystem: String::from(d.opcode),
            context_label: String::from(d.element_type),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::WgslVliwBitstreamTrap(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("WgslVliwBitstreamTrap"),
            pjrt_code,
            device_or_chip_id: d.core_id,
            primary_addr: u64::from(d.pc_byte_offset),
            expected_or_mask: u64::from(d.expected_byte),
            observed_or_csr: u64::from(d.observed_byte),
            subsystem: String::from(d.isa_code),
            context_label: String::from(d.trap_kind),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::WasmRuntimeUnsupported(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("WasmRuntimeUnsupported"),
            pjrt_code,
            secondary_addr: 1,
            subsystem: String::from(d.target_triple),
            context_label: String::from(d.feature),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        _ => super::provenance_audit_envelopes::to_provenance_audit_silicon_envelope(err),
    }
}

/// Reconstructs a `WebGPU`, `WGSL`, or Wasm [`LibTpuError`] variant from [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `env` - Decoded [`crate::SiliconErrorEnvelopeProto`].
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn from_web_wgsl_silicon_envelope(
    env: &crate::SiliconErrorEnvelopeProto,
) -> Option<LibTpuError> {
    match env.variant_tag.as_str() {
        "WebGpuAdapterUnavailable" => Some(LibTpuError::webgpu_adapter_unavailable(
            intern_power_pref(&env.subsystem),
            intern_backend_mask(&env.context_label),
            env.region_or_port != 0,
            env.reason.clone(),
        )),
        "WebGpuDeviceExecutionError" => Some(LibTpuError::webgpu_device_execution_error(
            env.device_or_chip_id,
            intern_webgpu_op(&env.subsystem),
            env.primary_addr,
            env.expected_or_mask,
            env.reason.clone(),
        )),
        "WgslShaderLoweringError" => Some(LibTpuError::wgsl_shader_lowering_error(
            intern_wgsl_opcode(&env.subsystem),
            intern_wgsl_dtype(&env.context_label),
            usize::try_from(env.primary_addr).unwrap_or(usize::MAX),
            env.reason.clone(),
        )),
        "WgslVliwBitstreamTrap" => Some(LibTpuError::wgsl_vliw_bitstream_trap(
            intern_vliw_isa(&env.subsystem),
            env.device_or_chip_id,
            u32::try_from(env.primary_addr).unwrap_or(u32::MAX),
            intern_vliw_trap_kind(&env.context_label),
            u8::try_from(env.expected_or_mask).unwrap_or(0),
            u8::try_from(env.observed_or_csr).unwrap_or(0),
            env.reason.clone(),
        )),
        "WasmRuntimeUnsupported" => Some(LibTpuError::wasm_runtime_unsupported(
            intern_wasm_triple(&env.subsystem),
            intern_wasm_feature(&env.context_label),
            env.reason.clone(),
        )),
        _ => super::provenance_audit_envelopes::from_provenance_audit_silicon_envelope(env),
    }
}
