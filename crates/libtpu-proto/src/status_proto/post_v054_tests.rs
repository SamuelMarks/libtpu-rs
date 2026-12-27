//! Unit tests verifying lossless `StatusProto`, `SiliconErrorEnvelopeProto`, and
//! `MegascaleErrorDigestEventProto` round-trips for all 10 post-`v0.0.54` [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;

use super::LibTpuErrorStatusProtoExt as _;

/// Verifies bidirectional `StatusProto` and `MegascaleErrorDigestEventProto` round-trips and all
/// static-label interner branches for post-`v0.0.54` variants.
#[test]
#[allow(clippy::too_many_lines)]
fn test_post_v054_status_and_silicon_envelope_roundtrips() {
    let cases = [
        LibTpuError::authenticated_hib_microcode_graduation_error(
            0,
            "v6e",
            "authenticated_silicon",
            0x11,
            String::from("auth state test"),
        ),
        LibTpuError::authenticated_hib_microcode_graduation_error(
            1,
            "v5p",
            "unverified",
            0x22,
            String::from("unverified state test"),
        ),
        LibTpuError::authenticated_hib_microcode_graduation_error(
            2,
            "v4",
            "hypervisor_gated_guest_vm",
            0x33,
            String::from("gated state test"),
        ),
        LibTpuError::host_simd_permission_activation_error(
            "x86_amx_bf16",
            0xE7,
            0x1023,
            1,
            String::from("amx denied"),
        ),
        LibTpuError::host_simd_permission_activation_error(
            "x86_avx512_bf16",
            0xE7,
            0x1023,
            2,
            String::from("avx512 denied"),
        ),
        LibTpuError::host_simd_permission_activation_error(
            "aarch64_neon_bf16",
            0,
            0,
            0,
            String::from("neon test"),
        ),
        LibTpuError::bare_metal_pcie_switch_p2p_error(
            String::from("0000:10:00.0"),
            String::from("0000:11:00.0"),
            String::from("0000:0f:00.0"),
            0x1F,
            5,
            16,
            String::from("acs blocked"),
        ),
        LibTpuError::device_resident_whole_step_schedule_error(
            "jax",
            8192,
            16,
            40_000,
            32_000,
            String::from("jax oom"),
        ),
        LibTpuError::device_resident_whole_step_schedule_error(
            "torchtpu",
            4096,
            8,
            20_000,
            16_000,
            String::from("torchtpu oom"),
        ),
        LibTpuError::device_resident_whole_step_schedule_error(
            "tensorflow",
            16384,
            32,
            80_000,
            64_000,
            String::from("tf oom"),
        ),
        LibTpuError::indexed_sparse_core_sg_dma_error(
            3,
            1_000_000,
            16,
            4096,
            4096,
            String::from("sg timeout"),
        ),
        LibTpuError::hierarchical_multi_rack_ocs_routing_error(
            String::from("v6e-256"),
            4,
            64,
            256,
            9,
            String::from("ocs epoch drift"),
        ),
        LibTpuError::pipelined_large_collective_chunk_error(
            "all_reduce",
            268_435_456,
            8_388_608,
            8,
            String::from("all_reduce chunk"),
        ),
        LibTpuError::pipelined_large_collective_chunk_error(
            "reduce_scatter",
            268_435_456,
            8_388_608,
            8,
            String::from("reduce_scatter chunk"),
        ),
        LibTpuError::pipelined_large_collective_chunk_error(
            "all_gather",
            268_435_456,
            8_388_608,
            8,
            String::from("all_gather chunk"),
        ),
        LibTpuError::pipelined_large_collective_chunk_error(
            "all_to_all",
            268_435_456,
            8_388_608,
            8,
            String::from("all_to_all chunk"),
        ),
        LibTpuError::ironwood_physical_silicon_bring_up_error(
            0,
            0x0076,
            "fp4_e2m1_e8m0",
            32,
            0x55,
            String::from("fp4 bringup"),
        ),
        LibTpuError::ironwood_physical_silicon_bring_up_error(
            1,
            0x0076,
            "mxfp8_e4m3_e8m0",
            64,
            0x66,
            String::from("mxfp8 bringup"),
        ),
        LibTpuError::multi_rack_ptp_xspace_merge_error(2, 16, 95, 50, String::from("ptp skew")),
        LibTpuError::zero_copy_donated_host_alias_error(
            0x1040,
            64,
            4096,
            "zero_copy_donated",
            String::from("donated alias"),
        ),
        LibTpuError::zero_copy_donated_host_alias_error(
            0x2020,
            64,
            4096,
            "direct_privateuse1_f32",
            String::from("privateuse1 alias"),
        ),
    ];

    for err in cases {
        let sp = err.to_status_proto();
        let restored = LibTpuError::from_status_proto(&sp);
        assert_eq!(restored, Err(err.clone()));

        let digest = err.to_megascale_error_digest_event_proto();
        let from_digest = LibTpuError::from_megascale_error_digest_event_proto(&digest);
        assert_eq!(from_digest, Err(err));
    }

    // Verify unknown `AuthenticatedHibMicrocodeGraduationError` subsystem fallback (`"v6e"`):
    let unknown_gen_env = crate::SiliconErrorEnvelopeProto {
        variant_tag: String::from("AuthenticatedHibMicrocodeGraduationError"),
        subsystem: String::from("unknown_sku"),
        context_label: String::from("other"),
        reason: String::from("fallback gen"),
        ..crate::SiliconErrorEnvelopeProto::default()
    };
    let decoded = LibTpuError::from_silicon_error_envelope_proto(&unknown_gen_env);
    assert!(matches!(
        decoded,
        Some(LibTpuError::AuthenticatedHibMicrocodeGraduationError(_))
    ));
}

/// Verifies bidirectional `StatusProto` / `SiliconErrorEnvelopeProto` round-trips for all `WebGPU`,
/// `WGSL`, and Wasm error variants alongside `ProtoSchemaMessage` parity for the 4 `WGSL`/`WebGPU` protos.
#[test]
#[allow(clippy::too_many_lines)]
fn test_web_wgsl_status_and_proto_schema_roundtrips() {
    use crate::ProtoSchemaMessage as _;

    let cases = [
        LibTpuError::webgpu_adapter_unavailable(
            "high_performance",
            "webgpu",
            true,
            String::from("no browser gpu"),
        ),
        LibTpuError::webgpu_adapter_unavailable(
            "low_power",
            "metal",
            false,
            String::from("no low power metal"),
        ),
        LibTpuError::webgpu_adapter_unavailable(
            "high_performance",
            "vulkan",
            true,
            String::from("no vulkan"),
        ),
        LibTpuError::webgpu_adapter_unavailable(
            "high_performance",
            "dx12",
            false,
            String::from("no dx12"),
        ),
        LibTpuError::webgpu_adapter_unavailable(
            "high_performance",
            "primary",
            true,
            String::from("no primary"),
        ),
        LibTpuError::webgpu_device_execution_error(
            0,
            "create_buffer",
            4096,
            2048,
            String::from("buffer oom"),
        ),
        LibTpuError::webgpu_device_execution_error(
            1,
            "map_async",
            1024,
            0,
            String::from("map rejected"),
        ),
        LibTpuError::webgpu_device_execution_error(2, "submit", 0, 0, String::from("device lost")),
        LibTpuError::webgpu_device_execution_error(
            3,
            "create_compute_pipeline",
            0,
            0,
            String::from("pipeline invalid"),
        ),
        LibTpuError::wgsl_shader_lowering_error("DotGeneralF32", "F32", 0, String::from("dot err")),
        LibTpuError::wgsl_shader_lowering_error("Convolution", "BF16", 1, String::from("conv err")),
        LibTpuError::wgsl_shader_lowering_error(
            "FlashAttentionFused",
            "F8E4M3FN",
            2,
            String::from("attn err"),
        ),
        LibTpuError::wgsl_shader_lowering_error(
            "CustomCall",
            "C128",
            4,
            String::from("custom err"),
        ),
        LibTpuError::wgsl_vliw_bitstream_trap(
            "jfc",
            0,
            0,
            "invalid_bundle_magic",
            0x22,
            0x00,
            String::from("jfc magic"),
        ),
        LibTpuError::wgsl_vliw_bitstream_trap(
            "dfc",
            0,
            32,
            "misaligned_imem_length",
            0x33,
            0x11,
            String::from("dfc len"),
        ),
        LibTpuError::wgsl_vliw_bitstream_trap(
            "pfc",
            1,
            40,
            "highway_hash_tag_mismatch",
            0xAA,
            0xBB,
            String::from("pfc tag"),
        ),
        LibTpuError::wgsl_vliw_bitstream_trap(
            "vfc",
            1,
            52,
            "invalid_sparsecore_magic",
            0x52,
            0x00,
            String::from("sc magic"),
        ),
        LibTpuError::wgsl_vliw_bitstream_trap(
            "gfc",
            2,
            64,
            "sparsecore_highway_tag_mismatch",
            0xCC,
            0xDD,
            String::from("sc tag"),
        ),
        LibTpuError::wgsl_vliw_bitstream_trap(
            "iwc",
            3,
            128,
            "invalid_sparsecore_opcode",
            6,
            9,
            String::from("sc op"),
        ),
        LibTpuError::wgsl_vliw_bitstream_trap(
            "sc_v2",
            0,
            16,
            "out_of_bounds_hbm_dma",
            0,
            1,
            String::from("sc_v2 dma"),
        ),
        LibTpuError::wgsl_vliw_bitstream_trap(
            "sc_v3",
            0,
            24,
            "invalid_bundle_magic",
            0x53,
            0x00,
            String::from("sc_v3 magic"),
        ),
        LibTpuError::wasm_runtime_unsupported(
            "wasm32-unknown-unknown",
            "posix_tcp_socket",
            String::from("no tcp"),
        ),
        LibTpuError::wasm_runtime_unsupported(
            "wasm32-wasip1",
            "shared_array_buffer_workers",
            String::from("no sab wasip1"),
        ),
        LibTpuError::wasm_runtime_unsupported(
            "wasm32-wasip2",
            "posix_tcp_socket",
            String::from("no tcp wasip2"),
        ),
        LibTpuError::wasm_runtime_unsupported(
            "wasm32-unknown-emscripten",
            "shared_array_buffer_workers",
            String::from("no sab emscripten"),
        ),
    ];

    for err in cases {
        let sp = err.to_status_proto();
        assert_eq!(LibTpuError::from_status_proto(&sp), Err(err.clone()));
        let digest = err.to_megascale_error_digest_event_proto();
        assert_eq!(
            LibTpuError::from_megascale_error_digest_event_proto(&digest),
            Err(err)
        );
    }

    let unknown_env = crate::SiliconErrorEnvelopeProto {
        variant_tag: String::from("UnregisteredFutureVariant"),
        ..crate::SiliconErrorEnvelopeProto::default()
    };
    assert_eq!(
        LibTpuError::from_silicon_error_envelope_proto(&unknown_env),
        None
    );
    assert_eq!(
        LibTpuError::ProfilerNotActive.to_silicon_error_envelope_proto(),
        None
    );

    let stage = crate::WgslComputeStageProto {
        stage_index: 0,
        entry_point: String::from("mxu_tiled_gemm_main"),
        wgsl_source: String::from(
            "@compute @workgroup_size(16, 16, 1) fn mxu_tiled_gemm_main() {}",
        ),
        workgroup_x: 16,
        workgroup_y: 16,
        workgroup_z: 1,
        dispatch_x: 4,
        dispatch_y: 4,
        dispatch_z: 1,
        uses_shader_f16: true,
        is_ici_collective_barrier: false,
        pipeline_blake3_tag64: 0xDEAD_BEEF_CAFE_BABE,
        input_buffer_slots: vec![0, 1],
        output_buffer_slots: vec![2],
    };
    let bundle = crate::WgslExecutableBundleProto {
        tpu_generation: 7,
        dispatch_mode: 1,
        stages: vec![stage],
        vmem_workgroup_bytes: 8192,
        requires_raw_vliw_vm: false,
        imem_bundle_byte_width: 64,
        sc_bundle_byte_width: 24,
    };
    let decoded_bundle = crate::WgslExecutableBundleProto::decode_proto(&bundle.encode_proto());
    assert_eq!(decoded_bundle, Ok(bundle));

    let vm_summary = crate::WgslVliwVmExecutionSummaryProto {
        cycles_elapsed: 48,
        tc_bundles_retired: 6,
        sc_instructions_retired: 2,
        final_pc_bytes: 384,
        final_sync_flag: 3,
        trace_records_emitted: 8,
        trap_code: 0,
        trap_pc_offset: 0,
    };
    assert_eq!(
        crate::WgslVliwVmExecutionSummaryProto::decode_proto(&vm_summary.encode_proto()),
        Ok(vm_summary)
    );

    let telem = crate::WebGpuAdapterTelemetryProto {
        adapter_name: String::from("Apple M-Series GPU"),
        backend_api: String::from("webgpu"),
        device_type: String::from("IntegratedGpu"),
        feature_mask: 5,
        max_storage_buffer_binding_bytes: 134_217_728,
        max_buffer_bytes: 268_435_456,
        max_compute_workgroup_storage_bytes: 32_768,
        active_wgsl_mode: String::from("auto"),
        cached_pipelines: 3,
    };
    assert_eq!(
        crate::WebGpuAdapterTelemetryProto::decode_proto(&telem.encode_proto()),
        Ok(telem)
    );
}
