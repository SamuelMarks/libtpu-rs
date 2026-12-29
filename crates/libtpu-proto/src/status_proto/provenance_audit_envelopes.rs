//! Lossless `SiliconErrorEnvelopeProto` bidirectional wire conversions for strict hardware
//! availability, `dot_general` dimension-contract, and 6-proof anti-emulation [`LibTpuError`] variants.

use libtpu_types::error::LibTpuError;
use libtpu_types::types::TpuGeneration;

/// Formats a slice of `Display` integers as comma-separated ASCII digits.
///
/// # Arguments
///
/// * `vals` - Slice of integer values to join with commas.
fn join_csv<T: std::fmt::Display>(vals: &[T]) -> String {
    vals.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Parses a comma-separated signed 64-bit integer list (`"2,4,6"` -> `vec![2, 4, 6]`).
///
/// # Arguments
///
/// * `raw` - Comma-separated `i64` slice string.
fn parse_i64_csv(raw: &str) -> Vec<i64> {
    if raw.is_empty() {
        return Vec::new();
    }
    raw.split(',')
        .filter_map(|tok| tok.trim().parse::<i64>().ok())
        .collect()
}

/// Parses a comma-separated unsigned axis index list (`"0,2"` -> `vec![0, 2]`).
///
/// # Arguments
///
/// * `raw` - Comma-separated `usize` slice string.
fn parse_usize_csv(raw: &str) -> Vec<usize> {
    if raw.is_empty() {
        return Vec::new();
    }
    raw.split(',')
        .filter_map(|tok| tok.trim().parse::<usize>().ok())
        .collect()
}

/// Maps wire strings back to static [`libtpu_types::types::PciDeviceAttachmentKind`] labels.
///
/// # Arguments
///
/// * `raw` - Decoded `PCIe` attachment label.
fn intern_pci_attachment_label(raw: &str) -> &'static str {
    match raw {
        "linux_vfio_pci" => "linux_vfio_pci",
        "linux_gasket_accel" => "linux_gasket_accel",
        _ => "offline_unattached",
    }
}

/// Maps wire strings back to static HIB security state labels.
///
/// # Arguments
///
/// * `raw` - Decoded HIB security state label.
fn intern_hib_security_label(raw: &str) -> &'static str {
    match raw {
        "authenticated_silicon" => "authenticated_silicon",
        "unverified" => "unverified",
        _ => "hypervisor_gated_guest_vm",
    }
}

/// Maps wire strings back to static requested execution mode labels.
///
/// # Arguments
///
/// * `raw` - Decoded requested execution mode label.
fn intern_requested_mode_label(raw: &str) -> &'static str {
    match raw {
        "hardware" => "hardware",
        _ => "LIBTPU_REQUIRE_REAL_HARDWARE=1",
    }
}

/// Maps wire strings back to static 6-proof anti-emulation proof names.
///
/// # Arguments
///
/// * `raw` - Decoded anti-emulation proof identifier.
fn intern_proof_name_label(raw: &str) -> &'static str {
    match raw {
        "mxu_sustained_tflops" => "mxu_sustained_tflops",
        "low_host_cpu_cores" => "low_host_cpu_cores",
        "physical_hbm_flat_vmrss" => "physical_hbm_flat_vmrss",
        "volatile_bar_csr_progression" => "volatile_bar_csr_progression",
        "fresh_input_numerical_parity" => "fresh_input_numerical_parity",
        _ => "zero_host_vm_and_gemm",
    }
}

/// Encodes a provenance-audit [`LibTpuError`] variant into [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `err` - Candidate [`LibTpuError`] reference.
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn to_provenance_audit_silicon_envelope(
    err: &LibTpuError,
) -> Option<crate::SiliconErrorEnvelopeProto> {
    let pjrt_code = err.error_code().as_raw();
    match err {
        LibTpuError::RealHardwareComputeUnavailable(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("RealHardwareComputeUnavailable"),
            pjrt_code,
            device_or_chip_id: d.device_id,
            subsystem: String::from(d.generation),
            context_label: String::from(d.pci_attachment),
            hlo_op_name: format!("{}|{}", d.hib_security_state, d.requested_mode),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        LibTpuError::DotGeneralDimensionContractMismatch(d) => {
            Some(crate::SiliconErrorEnvelopeProto {
                variant_tag: String::from("DotGeneralDimensionContractMismatch"),
                pjrt_code,
                subsystem: format!(
                    "{}|{}|{}",
                    join_csv(&d.lhs_dims),
                    join_csv(&d.rhs_dims),
                    join_csv(&d.out_dims)
                ),
                context_label: format!(
                    "{}|{}",
                    join_csv(&d.lhs_batch_dims),
                    join_csv(&d.rhs_batch_dims)
                ),
                hlo_op_name: format!(
                    "{}|{}",
                    join_csv(&d.lhs_contracting_dims),
                    join_csv(&d.rhs_contracting_dims)
                ),
                reason: d.reason.clone(),
                ..crate::SiliconErrorEnvelopeProto::default()
            })
        }
        LibTpuError::SiliconAntiEmulationGateFailed(d) => Some(crate::SiliconErrorEnvelopeProto {
            variant_tag: String::from("SiliconAntiEmulationGateFailed"),
            pjrt_code,
            device_or_chip_id: u32::from(d.proof_index),
            primary_addr: d.measured_tflops.to_bits(),
            secondary_addr: d.min_required_tflops.to_bits(),
            expected_or_mask: d.busy_host_cpu_cores.to_bits(),
            observed_or_csr: d.max_allowed_host_cpu_cores.to_bits(),
            subsystem: String::from(d.generation),
            context_label: String::from(d.proof_name),
            hlo_op_name: d.host_vm_invocations_delta.to_string(),
            reason: d.reason.clone(),
            ..crate::SiliconErrorEnvelopeProto::default()
        }),
        _ => super::v055_envelopes::to_v055_silicon_envelope(err),
    }
}

/// Reconstructs a provenance-audit [`LibTpuError`] variant from [`crate::SiliconErrorEnvelopeProto`].
///
/// # Arguments
///
/// * `env` - Decoded [`crate::SiliconErrorEnvelopeProto`].
#[cold]
#[inline(never)]
#[must_use]
pub(super) fn from_provenance_audit_silicon_envelope(
    env: &crate::SiliconErrorEnvelopeProto,
) -> Option<LibTpuError> {
    match env.variant_tag.as_str() {
        "RealHardwareComputeUnavailable" => {
            let gen_short =
                TpuGeneration::from_name(&env.subsystem).map_or("v6e", TpuGeneration::short_name);
            let (sec_raw, mode_raw) = env
                .hlo_op_name
                .split_once('|')
                .unwrap_or((env.hlo_op_name.as_str(), ""));
            Some(LibTpuError::real_hardware_compute_unavailable(
                env.device_or_chip_id,
                gen_short,
                intern_pci_attachment_label(&env.context_label),
                intern_hib_security_label(sec_raw),
                intern_requested_mode_label(mode_raw),
                env.reason.clone(),
            ))
        }
        "DotGeneralDimensionContractMismatch" => {
            let mut shapes = env.subsystem.split('|');
            let lhs_dims = parse_i64_csv(shapes.next().unwrap_or(""));
            let rhs_dims = parse_i64_csv(shapes.next().unwrap_or(""));
            let out_dims = parse_i64_csv(shapes.next().unwrap_or(""));
            let (lhs_batch_csv, rhs_batch_csv) = env
                .context_label
                .split_once('|')
                .unwrap_or((env.context_label.as_str(), ""));
            let (lhs_contract_csv, rhs_contract_csv) = env
                .hlo_op_name
                .split_once('|')
                .unwrap_or((env.hlo_op_name.as_str(), ""));
            Some(LibTpuError::dot_general_dimension_contract_mismatch(
                lhs_dims,
                rhs_dims,
                out_dims,
                parse_usize_csv(lhs_batch_csv),
                parse_usize_csv(rhs_batch_csv),
                parse_usize_csv(lhs_contract_csv),
                parse_usize_csv(rhs_contract_csv),
                env.reason.clone(),
            ))
        }
        "SiliconAntiEmulationGateFailed" => {
            let gen_short =
                TpuGeneration::from_name(&env.subsystem).map_or("v6e", TpuGeneration::short_name);
            let vm_delta = env.hlo_op_name.parse::<u64>().unwrap_or(0);
            Some(LibTpuError::silicon_anti_emulation_gate_failed(
                u8::try_from(env.device_or_chip_id).unwrap_or(u8::MAX),
                intern_proof_name_label(&env.context_label),
                gen_short,
                f64::from_bits(env.primary_addr),
                f64::from_bits(env.secondary_addr),
                f64::from_bits(env.expected_or_mask),
                f64::from_bits(env.observed_or_csr),
                vm_delta,
                env.reason.clone(),
            ))
        }
        _ => super::v055_envelopes::from_v055_silicon_envelope(env),
    }
}
