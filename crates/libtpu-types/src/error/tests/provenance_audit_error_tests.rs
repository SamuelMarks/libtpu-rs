//! Unit tests covering provenance, `dot_general` contract, and anti-emulation gate
//! [`LibTpuError`] variants, projections, equality, and `SiliconErrorEnvelopeProto` wire encoding.

use super::{LibTpuError, PjrtErrorCode, assert_variant_projections_and_roundtrips};

/// Verifies status-code projections, diagnostic payloads, `PartialEq` bitwise `f64` comparisons,
/// and zero-value vs non-zero-value wire-envelope branches across all 3 provenance-audit variants.
#[test]
fn test_provenance_audit_error_variants_and_wire_branches() {
    let gate_a = LibTpuError::silicon_anti_emulation_gate_failed(
        2,
        "mxu_sustained_tflops",
        "v6e",
        1.35,
        400.0,
        33.4,
        2.5,
        8,
        String::from("ran on host CPU cores"),
    );
    let gate_b = LibTpuError::silicon_anti_emulation_gate_failed(
        2,
        "mxu_sustained_tflops",
        "v6e",
        1.35,
        400.0,
        33.4,
        2.5,
        8,
        String::from("ran on host CPU cores"),
    );
    let gate_c = LibTpuError::silicon_anti_emulation_gate_failed(
        2,
        "mxu_sustained_tflops",
        "v6e",
        2.50,
        400.0,
        33.4,
        2.5,
        8,
        String::from("different tflops"),
    );
    assert_eq!(gate_a, gate_b);
    assert_ne!(gate_a, gate_c);

    let cases = vec![
        (
            LibTpuError::real_hardware_compute_unavailable(
                1,
                "v6e",
                "linux_vfio_pci",
                "hypervisor_gated_guest_vm",
                "LIBTPU_REQUIRE_REAL_HARDWARE=1",
                String::from("TensorCore sequencer not ungated"),
            ),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::real_hardware_compute_unavailable(0, "", "", "", "", String::new()),
            PjrtErrorCode::Unavailable,
        ),
        (
            LibTpuError::dot_general_dimension_contract_mismatch(
                vec![2, 4, 6],
                vec![2, 5, 4],
                vec![2, 6, 5],
                vec![0],
                vec![0],
                vec![],
                vec![],
                String::from("missing contracting dimensions"),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (
            LibTpuError::dot_general_dimension_contract_mismatch(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                String::new(),
            ),
            PjrtErrorCode::InvalidArgument,
        ),
        (gate_a, PjrtErrorCode::Internal),
        (
            LibTpuError::silicon_anti_emulation_gate_failed(
                0,
                "",
                "",
                0.0,
                0.0,
                0.0,
                0.0,
                0,
                String::new(),
            ),
            PjrtErrorCode::Internal,
        ),
    ];

    for (err, _) in &cases {
        assert!(err.encode_silicon_error_envelope_wire_bytes().is_some());
    }
    assert_variant_projections_and_roundtrips(cases);

    let non_audit = LibTpuError::NullPointer { parameter: "ptr" };
    let mut out = Vec::new();
    non_audit.append_provenance_audit_payload(&mut out);
    assert_eq!(out.len(), 0);
    assert!(
        non_audit
            .encode_provenance_audit_envelope_wire_bytes()
            .is_none()
    );
}
