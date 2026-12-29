//! Outlined `#[cold]` constructors, diagnostic payloads, and `SiliconErrorEnvelopeProto`
//! wire encoders for provenance, `dot_general` contract, and anti-emulation gate [`LibTpuError`] variants.

use super::{
    DotGeneralDimensionContractDetail, ErrorPayload, LibTpuError,
    RealHardwareComputeUnavailableDetail, SiliconAntiEmulationGateDetail,
};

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

impl LibTpuError {
    /// Constructs a [`LibTpuError::RealHardwareComputeUnavailable`] error in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical or physical TPU device ordinal.
    /// * `generation` - Cloud TPU generation short name (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    /// * `pci_attachment` - Observed [`crate::types::PciDeviceAttachmentKind`] label.
    /// * `hib_security_state` - Observed HIB / clock-island security state label.
    /// * `requested_mode` - Strict hardware flag or driver mode (`"LIBTPU_REQUIRE_REAL_HARDWARE=1"`, `"hardware"`).
    /// * `reason` - Detailed failure diagnostic.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn real_hardware_compute_unavailable(
        device_id: u32,
        generation: &'static str,
        pci_attachment: &'static str,
        hib_security_state: &'static str,
        requested_mode: &'static str,
        reason: String,
    ) -> Self {
        Self::RealHardwareComputeUnavailable(Box::new(RealHardwareComputeUnavailableDetail {
            device_id,
            generation,
            pci_attachment,
            hib_security_state,
            requested_mode,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::DotGeneralDimensionContractMismatch`] error in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `lhs_dims` - Left-hand-side operand shape extents.
    /// * `rhs_dims` - Right-hand-side operand shape extents.
    /// * `out_dims` - Declared result tensor shape extents.
    /// * `lhs_batch_dims` - Left-hand-side batching dimension indices.
    /// * `rhs_batch_dims` - Right-hand-side batching dimension indices.
    /// * `lhs_contracting_dims` - Left-hand-side contracting dimension indices.
    /// * `rhs_contracting_dims` - Right-hand-side contracting dimension indices.
    /// * `reason` - Detailed dimension contract failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn dot_general_dimension_contract_mismatch(
        lhs_dims: Vec<i64>,
        rhs_dims: Vec<i64>,
        out_dims: Vec<i64>,
        lhs_batch_dims: Vec<usize>,
        rhs_batch_dims: Vec<usize>,
        lhs_contracting_dims: Vec<usize>,
        rhs_contracting_dims: Vec<usize>,
        reason: String,
    ) -> Self {
        Self::DotGeneralDimensionContractMismatch(Box::new(DotGeneralDimensionContractDetail {
            lhs_dims,
            rhs_dims,
            out_dims,
            lhs_batch_dims,
            rhs_batch_dims,
            lhs_contracting_dims,
            rhs_contracting_dims,
            reason,
        }))
    }

    /// Constructs a [`LibTpuError::SiliconAntiEmulationGateFailed`] error in an outlined cold frame.
    ///
    /// # Arguments
    ///
    /// * `proof_index` - 1-based proof index (`1..=6`).
    /// * `proof_name` - Symbolic anti-emulation proof identifier.
    /// * `generation` - Cloud TPU generation short name.
    /// * `measured_tflops` - Observed sustained TFLOP/s.
    /// * `min_required_tflops` - Minimum physical `MXU` TFLOP/s required.
    /// * `busy_host_cpu_cores` - Observed busy host CPU core count via `getrusage`.
    /// * `max_allowed_host_cpu_cores` - Maximum allowed busy host CPU core count.
    /// * `host_vm_invocations_delta` - Observed host VM + GEMM worker call delta.
    /// * `reason` - Detailed proof failure explanation.
    #[cold]
    #[inline(never)]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn silicon_anti_emulation_gate_failed(
        proof_index: u8,
        proof_name: &'static str,
        generation: &'static str,
        measured_tflops: f64,
        min_required_tflops: f64,
        busy_host_cpu_cores: f64,
        max_allowed_host_cpu_cores: f64,
        host_vm_invocations_delta: u64,
        reason: String,
    ) -> Self {
        Self::SiliconAntiEmulationGateFailed(Box::new(SiliconAntiEmulationGateDetail {
            proof_index,
            proof_name,
            generation,
            measured_tflops,
            min_required_tflops,
            busy_host_cpu_cores,
            max_allowed_host_cpu_cores,
            host_vm_invocations_delta,
            reason,
        }))
    }

    /// Appends structured `PJRT_Error_ForEachPayload` entries for provenance, `dot_general`, and anti-emulation variants.
    ///
    /// # Arguments
    ///
    /// * `out` - Destination [`ErrorPayload`] vector.
    #[cold]
    #[inline(never)]
    pub(super) fn append_provenance_audit_payload(&self, out: &mut Vec<ErrorPayload>) {
        let (key, body) = match self {
            Self::RealHardwareComputeUnavailable(d) => (
                "type.googleapis.com/xla.TpuRealHardwareUnavailablePayload",
                format!(
                    "device={},gen={},pci={},security={},mode={},reason={}",
                    d.device_id,
                    d.generation,
                    d.pci_attachment,
                    d.hib_security_state,
                    d.requested_mode,
                    d.reason
                ),
            ),
            Self::DotGeneralDimensionContractMismatch(d) => (
                "type.googleapis.com/tensorflow.tpu.CompilationResultProto",
                format!(
                    "lhs={:?},rhs={:?},out={:?},lb={:?},rb={:?},lc={:?},rc={:?},reason={}",
                    d.lhs_dims,
                    d.rhs_dims,
                    d.out_dims,
                    d.lhs_batch_dims,
                    d.rhs_batch_dims,
                    d.lhs_contracting_dims,
                    d.rhs_contracting_dims,
                    d.reason
                ),
            ),
            Self::SiliconAntiEmulationGateFailed(d) => (
                "type.googleapis.com/xla.TpuSiliconAntiEmulationPayload",
                format!(
                    "proof={}:{},gen={},tflops={:.3}/{:.3},cores={:.3}/{:.3},host_vm_delta={},reason={}",
                    d.proof_index,
                    d.proof_name,
                    d.generation,
                    d.measured_tflops,
                    d.min_required_tflops,
                    d.busy_host_cpu_cores,
                    d.max_allowed_host_cpu_cores,
                    d.host_vm_invocations_delta,
                    d.reason
                ),
            ),
            _ => return self.append_v055_payload(out),
        };
        out.push(ErrorPayload::new(String::from(key), body.into_bytes()));
    }

    /// Encodes provenance, `dot_general`, and anti-emulation [`LibTpuError`] variants into canonical `SiliconErrorEnvelopeProto` wire bytes.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub(super) fn encode_provenance_audit_envelope_wire_bytes(&self) -> Option<Vec<u8>> {
        let pjrt_code = self.error_code().as_raw();
        let variant_tag: &str;
        let mut device_or_chip_id: u32 = 0;
        let mut primary_addr: u64 = 0;
        let mut secondary_addr: u64 = 0;
        let mut expected_or_mask: u64 = 0;
        let mut observed_or_csr: u64 = 0;
        let subsystem: String;
        let context_label: String;
        let hlo_op_name: String;
        let reason: &str;

        match self {
            Self::RealHardwareComputeUnavailable(d) => {
                variant_tag = "RealHardwareComputeUnavailable";
                device_or_chip_id = d.device_id;
                subsystem = String::from(d.generation);
                context_label = String::from(d.pci_attachment);
                hlo_op_name = format!("{}|{}", d.hib_security_state, d.requested_mode);
                reason = &d.reason;
            }
            Self::DotGeneralDimensionContractMismatch(d) => {
                variant_tag = "DotGeneralDimensionContractMismatch";
                subsystem = format!(
                    "{}|{}|{}",
                    join_csv(&d.lhs_dims),
                    join_csv(&d.rhs_dims),
                    join_csv(&d.out_dims)
                );
                context_label = format!(
                    "{}|{}",
                    join_csv(&d.lhs_batch_dims),
                    join_csv(&d.rhs_batch_dims)
                );
                hlo_op_name = format!(
                    "{}|{}",
                    join_csv(&d.lhs_contracting_dims),
                    join_csv(&d.rhs_contracting_dims)
                );
                reason = &d.reason;
            }
            Self::SiliconAntiEmulationGateFailed(d) => {
                variant_tag = "SiliconAntiEmulationGateFailed";
                device_or_chip_id = u32::from(d.proof_index);
                primary_addr = d.measured_tflops.to_bits();
                secondary_addr = d.min_required_tflops.to_bits();
                expected_or_mask = d.busy_host_cpu_cores.to_bits();
                observed_or_csr = d.max_allowed_host_cpu_cores.to_bits();
                subsystem = String::from(d.generation);
                context_label = String::from(d.proof_name);
                hlo_op_name = d.host_vm_invocations_delta.to_string();
                reason = &d.reason;
            }
            _ => return self.encode_v055_envelope_wire_bytes(),
        }

        let mut buf = Vec::with_capacity(128);
        prost::encoding::string::encode(1, &String::from(variant_tag), &mut buf);
        prost::encoding::int32::encode(2, &pjrt_code, &mut buf);
        if device_or_chip_id != 0 {
            prost::encoding::uint32::encode(3, &device_or_chip_id, &mut buf);
        }
        if primary_addr != 0 {
            prost::encoding::uint64::encode(6, &primary_addr, &mut buf);
        }
        if secondary_addr != 0 {
            prost::encoding::uint64::encode(7, &secondary_addr, &mut buf);
        }
        if expected_or_mask != 0 {
            prost::encoding::uint64::encode(8, &expected_or_mask, &mut buf);
        }
        if observed_or_csr != 0 {
            prost::encoding::uint64::encode(9, &observed_or_csr, &mut buf);
        }
        prost::encoding::string::encode(10, &subsystem, &mut buf);
        prost::encoding::string::encode(11, &context_label, &mut buf);
        prost::encoding::string::encode(12, &hlo_op_name, &mut buf);
        if !reason.is_empty() {
            prost::encoding::string::encode(13, &String::from(reason), &mut buf);
        }
        Some(buf)
    }
}
