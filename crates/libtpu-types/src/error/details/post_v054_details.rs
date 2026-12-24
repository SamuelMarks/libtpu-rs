//! Post-`v0.0.54` boxed diagnostic `*Detail` structs for bare-metal HIB graduation,
//! host SIMD tile permissions, bare-metal `PCIe` Gen4/Gen5 P2P switches, device-resident
//! whole-step LLM training, indexed `SparseCore` SG-DMA, multi-rack optical OCS pods,
//! physical `TPU7x` (`Ironwood`) silicon bring-up, multi-rack PTP/OCS `XSpace` merging,
//! and zero-copy donated host-pointer aliasing.

use derive_more::Display;

/// Boxed diagnostic payload for [`crate::error::LibTpuError::AuthenticatedHibMicrocodeGraduationError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Authenticated HIB microcode graduation error on device {device_id} ({generation}, state='{observed_security_state}', pxc_csr={pxc_clock_csr:#x}): {reason}"
)]
pub struct AuthenticatedHibMicrocodeGraduationDetail {
    /// Physical TPU chip ordinal.
    pub device_id: u32,
    /// Cloud TPU generation short name (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Observed HIB security state mnemonic (`"hypervisor_gated_guest_vm"`, `"unverified"`, etc.).
    pub observed_security_state: &'static str,
    /// Raw BAR0 `PXC_CSRS` systolic clock-island status word.
    pub pxc_clock_csr: u64,
    /// Detailed vendor-signed HIB microcode or `SCM_RIGHTS` VFIO lease validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::HostSimdPermissionActivationError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Host SIMD permission activation error for '{requested_isa}' (xcr0={xcr0_mask:#x}, arch_prctl={arch_prctl_code:#x}, errno={os_errno}): {reason}"
)]
pub struct HostSimdPermissionActivationDetail {
    /// Requested host SIMD ISA mnemonic (e.g. `"x86_amx_bf16"`).
    pub requested_isa: &'static str,
    /// Observed CPU `XCR0` extended state enable bitmask.
    pub xcr0_mask: u64,
    /// Linux `arch_prctl` request code (`0x1023` = `ARCH_REQ_XCOMP_PERM`).
    pub arch_prctl_code: i32,
    /// Raw OS `errno` returned by `arch_prctl` (`0` when unavailable).
    pub os_errno: i32,
    /// Detailed OS XSAVE / `XTILEDATA` permission activation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::BareMetalPcieSwitchP2pError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Bare-metal PCIe switch P2P error between peer '{peer_bdf}' and TPU '{tpu_bdf}' via bridge '{upstream_bridge_bdf}' (acs={acs_ctrl_bits:#06x}, Gen{link_gen} x{link_width}): {reason}"
)]
pub struct BareMetalPcieSwitchP2pDetail {
    /// Peer `NVMe` or RDMA NIC `PCIe` `Domain:Bus:Device.Function` identifier.
    pub peer_bdf: String,
    /// Target TPU ASIC `PCIe` `Domain:Bus:Device.Function` identifier.
    pub tpu_bdf: String,
    /// Common upstream `PCIe` root/switch bridge `Domain:Bus:Device.Function` identifier.
    pub upstream_bridge_bdf: String,
    /// Observed `PCIe` `0x000D` (`PCI_ACS_CTRL`) redirection/isolation control bits.
    pub acs_ctrl_bits: u16,
    /// Negotiated `PCIe` generation (`4` = Gen4, `5` = Gen5).
    pub link_gen: u8,
    /// Negotiated `PCIe` lane width (`16` = `x16`).
    pub link_width: u8,
    /// Detailed Linux `>= 6.2` bare-metal `PCIe` switch `dma-buf` / `ibv_reg_dmabuf_mr` diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::DeviceResidentWholeStepScheduleError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Device-resident whole-step schedule error for '{framework}' (hidden_dim={hidden_dim}, layers={num_layers}, required_hbm={required_hbm_bytes} B > available={available_hbm_bytes} B): {reason}"
)]
pub struct DeviceResidentWholeStepScheduleDetail {
    /// Originating ML framework mnemonic (`"jax"`, `"torchtpu"`, `"tensorflow"`).
    pub framework: &'static str,
    /// Transformer hidden dimension `H` (`4096`, `8192`, `16384`).
    pub hidden_dim: usize,
    /// Number of stacked Transformer layers in the fused whole-step program.
    pub num_layers: usize,
    /// Total physical HBM residency required for weights, optimizer states, and scratch buffers.
    pub required_hbm_bytes: u64,
    /// Available physical HBM capacity on the target device.
    pub available_hbm_bytes: u64,
    /// Detailed device-resident whole-step training schedule diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::IndexedSparseCoreSgDmaError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Indexed SparseCore SG-DMA error on device {device_id} (table={table_rows}x{embedding_dim}, active_rows={active_unique_rows}, max_sg={max_sg_entries}): {reason}"
)]
pub struct IndexedSparseCoreSgDmaDetail {
    /// Target physical TPU chip ordinal.
    pub device_id: u32,
    /// Total vocabulary row count of the physical-HBM embedding table.
    pub table_rows: u64,
    /// Embedding feature width (`cols`) per vocabulary row.
    pub embedding_dim: u32,
    /// Number of deduplicated dirty rows scheduled in the scatter-gather batch.
    pub active_unique_rows: u32,
    /// Maximum scatter-gather descriptor ring capacity per doorbell submission.
    pub max_sg_entries: u32,
    /// Detailed physical-HBM indexed `SparseCore` SG-DMA or `SC0..SC3` doorbell diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::HierarchicalMultiRackOcsRoutingError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hierarchical multi-rack OCS routing error on '{slice_sku}' ({rack_count} racks, {host_count} hosts, {chip_count} chips, ocs_epoch={ocs_circuit_epoch}): {reason}"
)]
pub struct HierarchicalMultiRackOcsRoutingDetail {
    /// Multi-rack pod slice SKU (e.g. `"v4-64"`, `"v5p-128"`, `"v6e-256"`).
    pub slice_sku: String,
    /// Number of participating physical TPU racks / `4x4x4` cubes.
    pub rack_count: u32,
    /// Number of participating TPU worker hosts.
    pub host_count: u32,
    /// Total number of participating TPU chips across the pod.
    pub chip_count: u32,
    /// Active Optical Circuit Switch (`OCS`) circuit configuration epoch.
    pub ocs_circuit_epoch: u64,
    /// Detailed 3-tier `ICI` + 3D twisted-torus optical OCS + `MegaScale` DCN routing diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PipelinedLargeCollectiveChunkError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Pipelined large collective chunk error in '{collective_op}' (payload={payload_bytes} B, chunk={chunk_bytes} B, stages={ring_stages}): {reason}"
)]
pub struct PipelinedLargeCollectiveChunkDetail {
    /// Collective operation mnemonic (`"all_reduce"`, `"reduce_scatter"`, `"all_gather"`, `"all_to_all"`).
    pub collective_op: &'static str,
    /// Total global collective tensor payload in bytes (`256 MiB`–`1 GiB+`).
    pub payload_bytes: u64,
    /// Configured double-buffered optical ring chunk size in bytes.
    pub chunk_bytes: u64,
    /// Number of bidirectional optical ring pipeline stages.
    pub ring_stages: u32,
    /// Detailed pipelined multi-chunk optical collective ring staging diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::IronwoodPhysicalSiliconBringUpError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Ironwood TPU7x physical silicon bring-up error on device {device_id} (pcie_id={pcie_device_id:#06x}, mx='{mx_format}', block={block_size}, csr={gfc_iwc_status_csr:#x}): {reason}"
)]
pub struct IronwoodPhysicalSiliconBringUpDetail {
    /// Physical `TPU7x` (`Ironwood`) chip ordinal.
    pub device_id: u32,
    /// Observed `PCIe` device identifier (`0x0076` expected for `Ironwood`).
    pub pcie_device_id: u16,
    /// OCP MX v1.0 block-scaled format (`"fp4_e2m1_e8m0"` or `"mxfp8_e4m3_e8m0"`).
    pub mx_format: &'static str,
    /// Shared `E8M0` exponent block width (`32` or `64`).
    pub block_size: u16,
    /// Observed `gfc` / `iwc` sequencer status CSR value.
    pub gfc_iwc_status_csr: u64,
    /// Detailed physical `TPU7x` (`Ironwood`) silicon bring-up or MX hardware VLIW diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::MultiRackPtpXSpaceMergeError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Multi-rack PTP/OCS XSpace merge error across {rack_count} racks / {host_count} hosts (observed_skew={observed_ptp_skew_ns} ns > budget={max_skew_budget_ns} ns): {reason}"
)]
pub struct MultiRackPtpXSpaceMergeDetail {
    /// Number of participating physical racks in the pod trace capture.
    pub rack_count: u32,
    /// Number of participating worker hosts in the pod trace capture.
    pub host_count: u32,
    /// Worst observed Linux `/dev/ptp*` PHC + Optical OCS beacon skew in nanoseconds.
    pub observed_ptp_skew_ns: u64,
    /// Maximum tolerated cross-rack `XSpace` clock alignment skew budget in nanoseconds.
    pub max_skew_budget_ns: u64,
    /// Detailed multi-rack `tensorflow.profiler.XSpace` timeline correlation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::ZeroCopyDonatedHostAliasError`]
/// keeping `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Zero-copy donated host alias error at ptr {host_ptr_addr:#x} (align={required_alignment} B, len={byte_len} B, semantics='{donation_semantics}'): {reason}"
)]
pub struct ZeroCopyDonatedHostAliasDetail {
    /// Raw host virtual pointer address supplied to `BufferFromHostBuffer` or `PrivateUse1`.
    pub host_ptr_addr: usize,
    /// Required byte alignment (`64` B for zero-copy mutable SIMD slabs).
    pub required_alignment: usize,
    /// Byte length of the aliased host tensor buffer.
    pub byte_len: usize,
    /// Active host buffer donation semantics label.
    pub donation_semantics: &'static str,
    /// Detailed alignment or use-after-donation zero-copy host aliasing diagnostic.
    pub reason: String,
}
