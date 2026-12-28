//! Boxed diagnostic payloads for strict physical-silicon availability, `dot_general`
//! dimension-contract verification, and the 6-proof anti-emulation live hardware gate.

use derive_more::{Display, Error};

/// Diagnostic payload for [`crate::error::LibTpuError::RealHardwareComputeUnavailable`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "Physical TPU TensorCore/MXU compute unavailable on device {device_id} ({generation}, pci_attachment={pci_attachment}, hib_security={hib_security_state}, requested_mode={requested_mode}): {reason}"
)]
pub struct RealHardwareComputeUnavailableDetail {
    /// Logical or physical TPU device ordinal (`0..N`).
    pub device_id: u32,
    /// Cloud TPU generation short identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Observed `PCIe` attachment kind (`"offline_unattached"`, `"linux_vfio_pci"`, `"linux_gasket_accel"`).
    pub pci_attachment: &'static str,
    /// Observed HIB / clock-island security state (`"authenticated_silicon"`, `"hypervisor_gated_guest_vm"`, `"unverified"`).
    pub hib_security_state: &'static str,
    /// Requested execution target mode (`"hardware"`, `"LIBTPU_REQUIRE_REAL_HARDWARE=1"`).
    pub requested_mode: &'static str,
    /// Detailed explanation of why physical ASIC `TensorCore` compute could not be dispatched.
    pub reason: String,
}

/// Diagnostic payload for [`crate::error::LibTpuError::DotGeneralDimensionContractMismatch`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display, Error)]
#[display(
    "dot_general dimension contract mismatch (lhs={lhs_dims:?}, rhs={rhs_dims:?}, out={out_dims:?}, lhs_batch={lhs_batch_dims:?}, rhs_batch={rhs_batch_dims:?}, lhs_contract={lhs_contracting_dims:?}, rhs_contract={rhs_contracting_dims:?}): {reason}"
)]
pub struct DotGeneralDimensionContractDetail {
    /// Left-hand-side operand shape extents.
    pub lhs_dims: Vec<i64>,
    /// Right-hand-side operand shape extents.
    pub rhs_dims: Vec<i64>,
    /// Declared result tensor shape extents.
    pub out_dims: Vec<i64>,
    /// Left-hand-side batching dimension indices.
    pub lhs_batch_dims: Vec<usize>,
    /// Right-hand-side batching dimension indices.
    pub rhs_batch_dims: Vec<usize>,
    /// Left-hand-side contracting dimension indices.
    pub lhs_contracting_dims: Vec<usize>,
    /// Right-hand-side contracting dimension indices.
    pub rhs_contracting_dims: Vec<usize>,
    /// Detailed shape or contracting/batching axis contract violation diagnostic.
    pub reason: String,
}

/// Diagnostic payload for [`crate::error::LibTpuError::SiliconAntiEmulationGateFailed`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, Display, Error)]
#[display(
    "Silicon anti-emulation gate failed at proof #{proof_index} '{proof_name}' on {generation} (measured_tflops={measured_tflops:.2}, min_tflops={min_required_tflops:.2}, busy_host_cores={busy_host_cpu_cores:.2}, max_host_cores={max_allowed_host_cpu_cores:.2}, host_vm_delta={host_vm_invocations_delta}): {reason}"
)]
pub struct SiliconAntiEmulationGateDetail {
    /// 1-based proof index (`1..=6`) within the live silicon verification suite.
    pub proof_index: u8,
    /// Symbolic proof identifier (`"zero_host_vm_and_gemm"`, `"mxu_sustained_tflops"`, `"low_host_cpu_cores"`, `"physical_hbm_flat_vmrss"`, `"volatile_bar_csr_progression"`, `"fresh_input_numerical_parity"`).
    pub proof_name: &'static str,
    /// Target Cloud TPU generation short name (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Sustained un-elided BF16 throughput measured in TFLOP/s.
    pub measured_tflops: f64,
    /// Minimum physical `MXU` TFLOP/s threshold required for `generation`.
    pub min_required_tflops: f64,
    /// Observed busy host CPU core count (`(Δru_utime + Δru_stime) / Δwall_time`).
    pub busy_host_cpu_cores: f64,
    /// Maximum allowed busy host CPU core count (`2.5`).
    pub max_allowed_host_cpu_cores: f64,
    /// Observed host-CPU VM + GEMM worker invocation count delta (`0` required).
    pub host_vm_invocations_delta: u64,
    /// Detailed anti-emulation proof failure diagnostic.
    pub reason: String,
}

impl PartialEq for SiliconAntiEmulationGateDetail {
    fn eq(&self, other: &Self) -> bool {
        (
            self.proof_index,
            self.proof_name,
            self.generation,
            self.measured_tflops.to_bits(),
            self.min_required_tflops.to_bits(),
            self.busy_host_cpu_cores.to_bits(),
            self.max_allowed_host_cpu_cores.to_bits(),
            self.host_vm_invocations_delta,
            self.reason.as_str(),
        ) == (
            other.proof_index,
            other.proof_name,
            other.generation,
            other.measured_tflops.to_bits(),
            other.min_required_tflops.to_bits(),
            other.busy_host_cpu_cores.to_bits(),
            other.max_allowed_host_cpu_cores.to_bits(),
            other.host_vm_invocations_delta,
            other.reason.as_str(),
        )
    }
}

impl Eq for SiliconAntiEmulationGateDetail {}
