//! Boxed diagnostic `*Detail` payloads for ICI, MegaScale, OCS, PTP, PJRT, and ELF errors.

use derive_more::Display;

/// Boxed diagnostic payload for [`crate::error::LibTpuError::ExternalPjrtProxyLoadFailed`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "External PJRT proxy load failed for '{library_path}' (symbol '{symbol_name}'): {reason}"
)]
pub struct ExternalPjrtProxyLoadDetail {
    /// Filesystem path taken from `PJRT_TPU_LIBRARY_PATH`.
    pub library_path: String,
    /// Dynamic symbol queried during `dlopen` / `dlsym` resolution (e.g., `"GetPjrtApi"`).
    pub symbol_name: &'static str,
    /// Failure diagnostic (missing library, missing symbol, null return, or self-loop guard).
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::AbiVersionMismatch`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "ABI version mismatch in {component}: expected {expected_version}, observed {observed_version} ({reason})"
)]
pub struct AbiVersionMismatchDetail {
    /// ABI subsystem name (e.g., `"PJRT_Api"`, `"TpuRuntimeAbiVersion"`, `"TpuExecutableAbiVersion"`).
    pub component: &'static str,
    /// Expected version identifier (e.g., `"0.119"`, `"0.0.54"`).
    pub expected_version: String,
    /// Observed version identifier supplied by caller or serialized artifact.
    pub observed_version: String,
    /// Detailed compatibility failure explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::OpticalSerdesTrainingTimeout`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Optical ICI SerDes link training timed out after {timeout_ms} ms on chip {chip_id} port {port_id} (PCS CSR {pcs_status_csr:#018x}, uncorrectable FEC={fec_uncorrectable_count})"
)]
pub struct OpticalSerdesTrainingDetail {
    /// Physical global chip identifier.
    pub chip_id: u32,
    /// Physical ICI torus port index (`0..6`).
    pub port_id: u8,
    /// Last polled BAR0 PCS/PMA status CSR word.
    pub pcs_status_csr: u64,
    /// Observed uncorrectable FEC symbol error counter during link training.
    pub fec_uncorrectable_count: u32,
    /// Training deadline in milliseconds.
    pub timeout_ms: u64,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::IciHardwareRingCollectiveError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hardware ICI ring collective '{collective_kind}' failed at epoch {ring_epoch} (chip {local_chip_id} -> peer {peer_chip_id}, sflag={sync_flag_index}, dma_csr={dma_status_csr:#018x}): {reason}"
)]
pub struct IciHardwareRingCollectiveDetail {
    /// Hardware ICI collective kind (`"AllReduce"`, `"ReduceScatter"`, `"AllGather"`, `"AllToAll"`).
    pub collective_kind: &'static str,
    /// Monotonic ICI ring execution epoch identifier.
    pub ring_epoch: u64,
    /// Local participating TPU chip identifier.
    pub local_chip_id: u32,
    /// Target peer TPU chip identifier on the ICI ring.
    pub peer_chip_id: u32,
    /// Hardware `SyncFlag` register index used for remote ring completion.
    pub sync_flag_index: u32,
    /// Observed BAR0/BAR2 `AsyncDmaSlot` ring status CSR value.
    pub dma_status_csr: u64,
    /// Detailed hardware collective ring failure diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::SymbolExportManifestError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Dynamic symbol export manifest error in '{artifact_path}' (unexpected={unexpected_symbol_count}, missing={missing_required_symbol:?}): {reason}"
)]
pub struct SymbolExportManifestDetail {
    /// Filesystem path or identifier of the inspected shared library artifact.
    pub artifact_path: String,
    /// Count of unsanctioned leaked global symbols detected in `.dynsym` / export table.
    pub unexpected_symbol_count: usize,
    /// First missing required ABI-gated Google or C11 SDK symbol, if any.
    pub missing_required_symbol: Option<String>,
    /// Detailed dynamic linker export audit diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::OpticalRdmaPodCollectiveError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Optical RDMA pod collective error on slice {slice_id} host {host_id} port {port_index} (pcs={pcs_lock_flags:#06x}, vc=VC{vc_channel}, fallback={fallback_engaged}): {reason}"
)]
pub struct OpticalRdmaPodCollectiveDetail {
    /// Multi-host pod slice identifier.
    pub slice_id: u32,
    /// Participating worker host ordinal.
    pub host_id: u32,
    /// Physical optical ICI torus port index (`0..6`).
    pub port_index: u8,
    /// Observed BAR0 `OpticalPcsLockFlags` bitmask.
    pub pcs_lock_flags: u32,
    /// Active torus virtual channel (`0` or `1`).
    pub vc_channel: u8,
    /// Whether automatic multi-rail DCN fallback was engaged.
    pub fallback_engaged: bool,
    /// Detailed optical RDMA pod collective diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::OpticalOcsTopologyReconfigError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Optical OCS topology reconfiguration error on slice {slice_id} ({num_hosts} hosts, ocs={ocs_switch_id}, link={broken_link_coords:?}, pcs={serdes_pcs_flags:#06x}): {reason}"
)]
pub struct OpticalOcsTopologyReconfigDetail {
    /// Multi-host pod slice identifier.
    pub slice_id: u32,
    /// Number of participating hosts in the pod slice.
    pub num_hosts: u32,
    /// Optical Circuit Switch (`OCS`) unit identifier.
    pub ocs_switch_id: u16,
    /// 3D torus `(x, y, z)` coordinates of the degraded wrap link.
    pub broken_link_coords: [u16; 3],
    /// Observed BAR0 `SerDes` PCS lock status flags.
    pub serdes_pcs_flags: u32,
    /// Detailed OCS wrap-link rerouting or pod collective diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::SafetensorsCheckpointFormatError`] keeping `size_of::<LibTpuError>() <= 96` under
///
/// `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Safetensors checkpoint format error in '{file_path}' (header={header_len_bytes}B, tensor='{tensor_name}', expected={expected_bytes}B, actual={actual_bytes}B): {reason}"
)]
pub struct SafetensorsCheckpointFormatDetail {
    /// Path or identifier of the `.safetensors` / `Orbax` checkpoint file.
    pub file_path: String,
    /// Parsed 8-byte little-endian header length in bytes.
    pub header_len_bytes: u64,
    /// Target tensor key (`"<header>"` when failing before tensor selection).
    pub tensor_name: String,
    /// Expected tensor byte span length from shape and dtype.
    pub expected_bytes: u64,
    /// Actual byte span or remaining file payload length.
    pub actual_bytes: u64,
    /// Detailed Safetensors/Orbax header or shard alignment diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::MultiSlicePtpClockSyncError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Multi-slice PTP/OCS clock sync error on slice {slice_id} host {host_id} (offset={ptp_offset_ns}ns, budget={max_allowed_skew_ns}ns, ocs_epoch={ocs_epoch}): {reason}"
)]
pub struct MultiSlicePtpClockSyncDetail {
    /// Multi-host pod slice identifier.
    pub slice_id: u32,
    /// Worker host ordinal within the pod slice.
    pub host_id: u32,
    /// Measured IEEE-1588 PTP host-to-OCS clock offset in nanoseconds.
    pub ptp_offset_ns: i64,
    /// Maximum tolerated cross-host `XSpace` skew budget in nanoseconds.
    pub max_allowed_skew_ns: u64,
    /// Optical Circuit Switch (`OCS`) global sync beacon epoch.
    pub ocs_epoch: u64,
    /// Detailed cross-host PTP/OCS BAR0 `PMU` clock correlation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::OrbaxOcdbtCheckpointFormatError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Orbax OCDBT checkpoint format error in '{manifest_path}' array '{array_key}' chunk #{chunk_index} (expected={expected_bytes}B, actual={actual_bytes}B): {reason}"
)]
pub struct OrbaxOcdbtCheckpointFormatDetail {
    /// Path to the `Orbax` `manifest.ocdbt` or Zarr v3 directory.
    pub manifest_path: String,
    /// Logical Zarr v3 / `Orbax` parameter array key.
    pub array_key: String,
    /// Zero-based chunk ordinal within the sharded array grid.
    pub chunk_index: u32,
    /// Expected uncompressed byte span of the tensor chunk.
    pub expected_bytes: u64,
    /// Actual available byte span in the backing OCDBT data file.
    pub actual_bytes: u64,
    /// Detailed `Orbax` OCDBT / Zarr v3 zero-copy P2P validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::MultiHostPodCollectiveRendezvousError`] keeping `size_of::<LibTpuError>() <= 96` under
///
/// `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Multi-host pod collective rendezvous error on '{slice_sku}' host {host_id}/{host_count} ({chip_count} chips, op={collective_op}): {reason}"
)]
pub struct MultiHostPodCollectiveRendezvousDetail {
    /// Pod slice accelerator SKU (e.g. `"v4-16"`, `"v5p-64"`, `"v6e-256"`).
    pub slice_sku: String,
    /// Zero-based worker host rank within the pod slice.
    pub host_id: u32,
    /// Total participating hosts in the pod slice.
    pub host_count: u32,
    /// Total participating TPU chips across all hosts.
    pub chip_count: u32,
    /// Collective operation mnemonic (`"all_reduce"`, `"reduce_scatter"`, `"all_gather"`, `"all_to_all"`).
    pub collective_op: &'static str,
    /// Detailed optical OCS / `MegaScale` DCN multi-host rendezvous diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::MultiHostXSpaceMergeError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Multi-host XSpace merge error on slice {pod_slice_id} ({participating_hosts} hosts, worst_skew={worst_skew_ns}ns > budget={budget_skew_ns}ns): {reason}"
)]
pub struct MultiHostXSpaceMergeDetail {
    /// Multi-host pod slice identifier.
    pub pod_slice_id: u32,
    /// Number of host `XSpace` protobuf traces being merged.
    pub participating_hosts: u32,
    /// Worst observed inter-host PTP/OCS clock skew in nanoseconds.
    pub worst_skew_ns: u64,
    /// Configured maximum allowed `XSpace` alignment skew budget in nanoseconds.
    pub budget_skew_ns: u64,
    /// Detailed distributed `tensorflow.profiler.XSpace` timeline merge diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PhysicalIciFabricError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Physical ICI optical fabric error on chip {chip_id} port {port_id} (peer_chip={peer_chip_id}, pcs_csr={pcs_status_csr:#x}, fec_errors={uncorrectable_fec_errors}): {reason}"
)]
pub struct PhysicalIciFabricDetail {
    /// Local physical global chip ID (`GLOBAL_CHIP_ID`).
    pub chip_id: u32,
    /// Physical ICI torus port index (`0..6` for `+X, -X, +Y, -Y, +Z, -Z`).
    pub port_id: u32,
    /// Target remote physical chip ID.
    pub peer_chip_id: u32,
    /// Observed BAR0/GCSR optical `SerDes` PCS/PMA status register value.
    pub pcs_status_csr: u64,
    /// Observed uncorrectable CRC/FEC error counter.
    pub uncorrectable_fec_errors: u64,
    /// Detailed `SerDes` unlock, FEC/CRC fault, or remote `SyncFlag` RDMA timeout diagnostic.
    pub reason: String,
}
