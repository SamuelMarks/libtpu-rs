//! Unit tests for post-`v0.0.54` [`LibTpuError`] variants, outlined constructors, projections,
//! and `SiliconErrorEnvelopeProto` wire encoding (`100%` line, function, and branch coverage).

use super::{LibTpuError, PjrtErrorCode, assert_variant_projections_and_roundtrips};

/// Verifies status-code projections, `megascale_error_type`, diagnostic payloads, and zero-value
/// vs non-zero-value `SiliconErrorEnvelopeProto` wire branches for all 10 post-`v0.0.54` variants.
#[test]
#[allow(clippy::too_many_lines)]
fn test_post_v054_error_variants_projections_and_wire_payloads() {
    let variants = vec![
        (
            LibTpuError::authenticated_hib_microcode_graduation_error(
                1,
                "v6e",
                "hypervisor_gated_guest_vm",
                0xDEAD_0001,
                String::from("gated PXC clock island"),
            ),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::authenticated_hib_microcode_graduation_error(0, "", "", 0, String::new()),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::host_simd_permission_activation_error(
                "x86_amx_bf16",
                0xE7,
                0x1023,
                1,
                String::from("EPERM on ARCH_REQ_XCOMP_PERM"),
            ),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::host_simd_permission_activation_error("", 0, 0, 0, String::new()),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::bare_metal_pcie_switch_p2p_error(
                String::from("0000:81:00.0"),
                String::from("0000:82:00.0"),
                String::from("0000:80:01.0"),
                0x001D,
                5,
                16,
                String::from("ACS P2P redirect enabled"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::bare_metal_pcie_switch_p2p_error(
                String::new(),
                String::new(),
                String::new(),
                0,
                0,
                0,
                String::new(),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::device_resident_whole_step_schedule_error(
                "jax",
                16384,
                32,
                68_719_476_736,
                34_359_738_368,
                String::from("whole-step HBM budget exceeded"),
            ),
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::device_resident_whole_step_schedule_error("", 0, 0, 0, 0, String::new()),
            PjrtErrorCode::ResourceExhausted,
        ),
        (
            LibTpuError::indexed_sparse_core_sg_dma_error(
                2,
                16_777_216,
                16,
                4096,
                2048,
                String::from("SG-DMA descriptor ring full"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::indexed_sparse_core_sg_dma_error(0, 0, 0, 0, 0, String::new()),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::hierarchical_multi_rack_ocs_routing_error(
                String::from("v6e-256"),
                4,
                64,
                256,
                77,
                String::from("wraparound OCS circuit epoch mismatch"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::hierarchical_multi_rack_ocs_routing_error(
                String::new(),
                0,
                0,
                0,
                0,
                String::new(),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::pipelined_large_collective_chunk_error(
                "all_reduce",
                1_073_741_824,
                8_388_608,
                16,
                String::from("unaligned optical ring chunk"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::pipelined_large_collective_chunk_error("", 0, 0, 0, String::new()),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::ironwood_physical_silicon_bring_up_error(
                3,
                0x0076,
                "fp4_e2m1_e8m0",
                32,
                0xCAFE_BABE,
                String::from("iwc sequencer trap"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::ironwood_physical_silicon_bring_up_error(0, 0, "", 0, 0, String::new()),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::multi_rack_ptp_xspace_merge_error(
                4,
                64,
                125,
                50,
                String::from("PHC skew exceeded 50ns budget"),
            ),
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::multi_rack_ptp_xspace_merge_error(0, 0, 0, 0, String::new()),
            PjrtErrorCode::OutOfRange,
        ),
        (
            LibTpuError::zero_copy_donated_host_alias_error(
                0x1000_0020,
                64,
                67_108_864,
                "zero_copy_donated",
                String::from("host pointer not 64-byte aligned"),
            ),
            PjrtErrorCode::FailedPrecondition,
        ),
        (
            LibTpuError::zero_copy_donated_host_alias_error(0, 0, 0, "", String::new()),
            PjrtErrorCode::FailedPrecondition,
        ),
    ];

    for (err, _) in &variants {
        assert!(err.encode_silicon_error_envelope_wire_bytes().is_some());
    }
    assert_variant_projections_and_roundtrips(variants);

    // Exercise fallback `_ => return` / `_ => None` arms on `append_post_v054_payload` &
    // `encode_post_v054_silicon_envelope_wire_bytes`:
    let non_post = LibTpuError::NullPointer { parameter: "arg" };
    let mut dummy_out = Vec::new();
    non_post.append_post_v054_payload(&mut dummy_out);
    assert_eq!(dummy_out.len(), 0);
    assert!(
        non_post
            .encode_post_v054_silicon_envelope_wire_bytes()
            .is_none()
    );
}
