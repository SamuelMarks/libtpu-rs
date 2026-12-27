//! Unit tests covering `WebGPU`, `WGSL`, and `WebAssembly` [`LibTpuError`] variants, projections, and payloads.

use super::{LibTpuError, PjrtErrorCode, assert_variant_projections_and_roundtrips};

/// Verifies status-code projections, diagnostic payloads, and wire-envelope branch coverage
/// across all `WebGPU`, `WGSL`, and `WebAssembly` [`LibTpuError`] variants.
#[test]
fn test_web_wgsl_error_variants_and_wire_branches() {
    let cases = vec![
        (
            LibTpuError::webgpu_adapter_unavailable(
                "high_performance",
                "webgpu",
                true,
                String::from("navigator.gpu returned null"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::webgpu_adapter_unavailable("", "metal", false, String::new()),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::webgpu_device_execution_error(
                1,
                "create_buffer",
                67_108_864,
                33_554_432,
                String::from("storage buffer exceeds limit"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::webgpu_device_execution_error(
                0,
                "map_async",
                0,
                0,
                String::from("mapAsync aborted"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::wgsl_shader_lowering_error(
                "DotGeneralF32",
                "BF16",
                3,
                String::from("unsupported contracting rank"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::wgsl_vliw_bitstream_trap(
                "gfc",
                2,
                128,
                "highway_hash_tag_mismatch",
                0xA5,
                0x5A,
                String::from("corrupt byte 7 tag"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::wgsl_vliw_bitstream_trap(
                "jfc",
                0,
                0,
                "invalid_bundle_magic",
                0,
                0,
                String::from("zero magic word"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::wasm_runtime_unsupported(
                "wasm32-unknown-unknown",
                "posix_tcp_socket",
                String::from("raw TCP sockets unavailable in browser sandbox"),
            ),
            PjrtErrorCode::Unimplemented,
        ),
    ];
    assert_variant_projections_and_roundtrips(cases);
}
