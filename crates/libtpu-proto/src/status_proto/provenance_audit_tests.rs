//! Unit tests verifying lossless `StatusProto`, `SiliconErrorEnvelopeProto`, and
//! `MegascaleErrorDigestEventProto` round-trips for provenance-audit [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;

use super::LibTpuErrorStatusProtoExt as _;
use crate::ProtoSchemaMessage as _;

/// Verifies bidirectional `StatusProto`, `SiliconErrorEnvelopeProto`, and `MegascaleErrorDigestEventProto`
/// round-trips and all static-label interner branches for provenance-audit variants.
#[test]
#[allow(clippy::too_many_lines)]
fn test_provenance_audit_status_and_silicon_envelope_roundtrips() {
    let cases = [
        LibTpuError::real_hardware_compute_unavailable(
            0,
            "v6e",
            "linux_vfio_pci",
            "hypervisor_gated_guest_vm",
            "LIBTPU_REQUIRE_REAL_HARDWARE=1",
            String::from("BAR0 sequencer gated"),
        ),
        LibTpuError::real_hardware_compute_unavailable(
            1,
            "v4",
            "linux_gasket_accel",
            "authenticated_silicon",
            "hardware",
            String::from("accel0 busy"),
        ),
        LibTpuError::real_hardware_compute_unavailable(
            2,
            "v5e",
            "offline_unattached",
            "unverified",
            "LIBTPU_REQUIRE_REAL_HARDWARE=1",
            String::from("no PCIe 0x1ae0 node"),
        ),
        LibTpuError::dot_general_dimension_contract_mismatch(
            vec![2, 4, 6],
            vec![2, 5, 4],
            vec![2, 6, 5],
            vec![0],
            vec![0],
            vec![1],
            vec![2],
            String::from("shape contract mismatch"),
        ),
        LibTpuError::dot_general_dimension_contract_mismatch(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            String::from("empty axes"),
        ),
        LibTpuError::silicon_anti_emulation_gate_failed(
            1,
            "zero_host_vm_and_gemm",
            "v6e",
            0.0,
            400.0,
            35.2,
            2.5,
            16,
            String::from("host VM executed 16 bundles"),
        ),
        LibTpuError::silicon_anti_emulation_gate_failed(
            2,
            "mxu_sustained_tflops",
            "v5p",
            1.35,
            200.0,
            33.0,
            2.5,
            0,
            String::from("CPU TFLOP/s"),
        ),
        LibTpuError::silicon_anti_emulation_gate_failed(
            3,
            "low_host_cpu_cores",
            "v5e",
            120.0,
            100.0,
            12.0,
            2.5,
            0,
            String::from("too many host cores"),
        ),
        LibTpuError::silicon_anti_emulation_gate_failed(
            4,
            "physical_hbm_flat_vmrss",
            "v4",
            150.0,
            100.0,
            1.1,
            2.5,
            0,
            String::from("VmRSS grew by 4 GiB"),
        ),
        LibTpuError::silicon_anti_emulation_gate_failed(
            5,
            "volatile_bar_csr_progression",
            "v6e",
            450.0,
            400.0,
            0.8,
            2.5,
            0,
            String::from("PC CSR stationary"),
        ),
        LibTpuError::silicon_anti_emulation_gate_failed(
            6,
            "fresh_input_numerical_parity",
            "v6e",
            460.0,
            400.0,
            0.9,
            2.5,
            0,
            String::from("max diff exceeded"),
        ),
    ];

    for err in &cases {
        let env = err.to_silicon_error_envelope_proto();
        assert!(env.is_some());
        if let Some(env_pb) = env {
            assert_eq!(
                LibTpuError::from_silicon_error_envelope_proto(&env_pb),
                Some(err.clone())
            );
        }
        let st = err.to_status_proto();
        assert_eq!(LibTpuError::from_status_proto(&st), Err(err.clone()));
        let digest = err.to_megascale_error_digest_event_proto();
        assert_eq!(
            LibTpuError::from_megascale_error_digest_event_proto(&digest),
            Err(err.clone())
        );
    }

    let unknown_env = crate::SiliconErrorEnvelopeProto {
        variant_tag: String::from("UnrecognizedAuditTag"),
        ..crate::SiliconErrorEnvelopeProto::default()
    };
    assert!(LibTpuError::from_silicon_error_envelope_proto(&unknown_env).is_none());
    assert!(
        super::provenance_audit_envelopes::to_provenance_audit_silicon_envelope(
            &LibTpuError::NullPointer { parameter: "x" }
        )
        .is_none()
    );

    let prov = crate::ComputeProvenanceReportProto {
        pci_attachment: String::from("linux_vfio_pci"),
        compute_provenance: String::from("host_cpu_simd_runtime"),
        hib_security_state: String::from("hypervisor_gated_guest_vm"),
        host_simd_isa: String::from("x86_amx_bf16"),
        host_gemm_worker_invocations: 8,
        host_vm_bundle_executions: 16,
        busy_host_cpu_cores: 33.2,
    };
    let prov_dec = crate::ComputeProvenanceReportProto::decode_proto(&prov.encode_proto());
    assert_eq!(prov_dec, Ok(prov));

    let gemm = crate::ChainedGemmVerificationProto {
        chain_depth: 8,
        matrix_dim: 8192,
        dead_output_elision_disabled: true,
        fresh_inputs_per_call: true,
        sustained_tflops: 323.4,
        busy_host_cpu_cores: 1.9,
        bit_identical_to_cpu_emulator: false,
    };
    let gemm_dec = crate::ChainedGemmVerificationProto::decode_proto(&gemm.encode_proto());
    assert_eq!(gemm_dec, Ok(gemm));
}
