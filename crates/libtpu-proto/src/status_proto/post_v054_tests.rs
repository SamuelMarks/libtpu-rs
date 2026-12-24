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
