//! Boxed diagnostic `*Detail` payloads for VFIO, Gasket, PCIe, BAR/CSR, HBM, and DMA errors.

use derive_more::Display;

/// Boxed diagnostic payload for [`crate::error::LibTpuError::FirmwareTraceReplayMismatch`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Firmware trace replay mismatch on device {device_id} ({generation}) at step {step_index} (MMIO {mmio_offset:#010x}): expected mask {expected_mask:#018x}, observed {observed_value:#018x} ({reason})"
)]
pub struct FirmwareTraceReplayMismatchDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Zero-based bring-up trace step index where verification diverged.
    pub step_index: u32,
    /// BAR0/BAR2 MMIO byte offset accessed at `step_index`.
    pub mmio_offset: u64,
    /// Expected status bitmask for the readiness predicate.
    pub expected_mask: u64,
    /// Actual 64-bit register value read from MMIO.
    pub observed_value: u64,
    /// Human-readable bring-up divergence explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::NumaWorkerTopologyError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "NUMA worker topology error on node {numa_node} (requested_workers={requested_workers}, cpulist='{cpulist_raw}'): {reason}"
)]
pub struct NumaWorkerTopologyDetail {
    /// Target Linux `sysfs` NUMA node identifier (`-1` when unspecified).
    pub numa_node: i32,
    /// Requested host worker thread count.
    pub requested_workers: usize,
    /// Raw `local_cpulist` / `cpulist` string inspected.
    pub cpulist_raw: String,
    /// Detailed topology parse or range diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PostFlrMicrocodeHandshakeFailed`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Post-FLR microcode handshake failed on device {device_id} ({generation}, flr={flr_state}, hib_fw={hib_fw_status_csr:#018x}, pxc_gate={pxc_clock_gate_csr:#018x}, digest={expected_digest_hex}): {reason}"
)]
pub struct PostFlrMicrocodeHandshakeDetail {
    /// Logical or physical TPU device ordinal.
    pub device_id: u32,
    /// Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Observed post-open / VFIO FLR reset classification string.
    pub flr_state: &'static str,
    /// Observed BAR0 HIB management-controller firmware status CSR word.
    pub hib_fw_status_csr: u64,
    /// Observed BAR0/BAR2 `PXC_CSRS` clock-island gate status CSR word.
    pub pxc_clock_gate_csr: u64,
    /// Expected lowercase hexadecimal `Blake3` microcode digest.
    pub expected_digest_hex: String,
    /// Human-readable post-FLR microcode handshake failure explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::HugepageH2dStagingError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hugepage H2D staging failed on device {device_id} ({requested_bytes} B across {channel_count} channels, align={alignment_bytes}, errno={os_errno:?}): {reason}"
)]
pub struct HugepageH2dStagingDetail {
    /// Target logical TPU device ordinal.
    pub device_id: u32,
    /// Total H2D transfer byte size requested.
    pub requested_bytes: usize,
    /// Number of parallel H2D worker channels configured.
    pub channel_count: u16,
    /// Required hugepage / DMA byte alignment.
    pub alignment_bytes: usize,
    /// Optional underlying OS `errno` value from `mmap` / `madvise` / `ioctl`.
    pub os_errno: Option<i32>,
    /// Detailed staging or IOMMU pinning failure explanation.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::VfioBar2P2pPinningError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "VFIO/Gasket BAR2 P2P pinning failed on device {device_id} (iommu_group={iommu_group}, numa={numa_node}, iova={bar2_iova:#018x}, bytes={length_bytes}, errno={os_errno:?}): {reason}"
)]
pub struct VfioBar2P2pPinningDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Linux IOMMU group identifier (`0` on `Gasket` `/dev/accel*` devices).
    pub iommu_group: u32,
    /// Target host NUMA socket node (`-1` when uniform).
    pub numa_node: i32,
    /// Target BAR2 / IOVA base address requested for DMA mapping.
    pub bar2_iova: u64,
    /// Byte length of the hugepage BAR2 aperture window.
    pub length_bytes: usize,
    /// Optional OS error code (`errno`) returned by `VFIO_IOMMU_MAP_DMA` or `GASKET_IOCTL_MAP_BUFFER`.
    pub os_errno: Option<i32>,
    /// Detailed BAR2 hugepage pinning failure diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::MicrocodeFirmwareDiscoveryError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Post-FLR microcode firmware discovery failed on device {device_id} ({generation}, hib_csr={hib_status_csr:#018x}, paths={searched_paths:?}): {reason}"
)]
pub struct MicrocodeFirmwareDiscoveryDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// Host firmware search paths or mailbox slots inspected.
    pub searched_paths: Vec<String>,
    /// Observed BAR0 HIB firmware status CSR value.
    pub hib_status_csr: u64,
    /// Detailed firmware discovery or authentication diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::HardwarePmuTelemetryError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hardware PMU telemetry error on device {device_id} domain '{pmu_domain}' (CSR {csr_offset:#010x}): {reason}"
)]
pub struct HardwarePmuTelemetryDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Hardware `PMU` counter domain name (`"mxu"`, `"hbm"`, `"vmem"`, `"sparsecore"`, `"ici"`).
    pub pmu_domain: &'static str,
    /// BAR0 CSR byte offset queried during `PMU` sampling.
    pub csr_offset: u64,
    /// Detailed `PMU` sampling or `XSpace` serialization diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::AuthenticatedHibFirmwareError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Authenticated HIB firmware attach failed on device {device_id} ({generation}, slot={firmware_slot}, auth_csr={hib_auth_status_csr:#018x}, pxc={pxc_clock_mask:#018x}): {reason}"
)]
pub struct AuthenticatedHibFirmwareDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Short TPU generation identifier (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: &'static str,
    /// BAR0 HIB management-controller firmware slot ordinal (`0..8`).
    pub firmware_slot: u8,
    /// Expected or observed 32-byte `Blake3` digest of the signed HIB certificate header.
    pub certificate_blake3: [u8; 32],
    /// Observed BAR0 `HIB_AUTH_STATUS` CSR word.
    pub hib_auth_status_csr: u64,
    /// Observed BAR0 `PXC_CSRS` systolic clock-island mask.
    pub pxc_clock_mask: u64,
    /// Detailed signed HIB authentication or clock-ungating diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::AmxTileConfigurationError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Intel AMX tile configuration error (xfeature={xfeature_mask:#010x}, palette={palette_id}, tmm{tile_reg}={rows}x{bytes_per_row}B, errno={os_errno:?}): {reason}"
)]
pub struct AmxTileConfigurationDetail {
    /// Requested `XFEATURE` bitmask (`XTILECFG | XTILEDATA`).
    pub xfeature_mask: u64,
    /// `LDTILECFG` palette identifier (`1` for standard AMX palette).
    pub palette_id: u8,
    /// Offending `tmm0..tmm7` tile register index.
    pub tile_reg: u8,
    /// Configured tile row count (`1..=16`).
    pub rows: u8,
    /// Configured byte stride per tile row (`1..=64`).
    pub bytes_per_row: u16,
    /// Optional OS `errno` returned by `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`.
    pub os_errno: Option<i32>,
    /// Detailed AMX permission or palette validation diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::P2pDmaBufTransferError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "P2P dma-buf transfer error on device {device_id} (fd={dmabuf_fd}, bar2_off={bar2_offset:#018x}, bytes={transfer_bytes}, p2p={p2p_distance_class}, errno={os_errno:?}): {reason}"
)]
pub struct P2pDmaBufTransferDetail {
    /// Target logical TPU device ordinal.
    pub device_id: u32,
    /// Exported or imported Linux `dma-buf` file descriptor (`-1` when unallocated).
    pub dmabuf_fd: i32,
    /// Target pinned BAR2 byte offset within the HBM aperture.
    pub bar2_offset: u64,
    /// Requested peer-to-peer transfer size in bytes.
    pub transfer_bytes: usize,
    /// Classified `PCIe` root-port / ACS peer-to-peer topology distance class.
    pub p2p_distance_class: &'static str,
    /// Optional OS `errno` from `VFIO_DEVICE_FEATURE_DMA_BUF`, `GASKET_IOCTL_MAP_DMABUF`, or `io_uring`.
    pub os_errno: Option<i32>,
    /// Detailed peer-to-peer DMA failure diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PmuSiliconRingCalibrationError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "PMU silicon ring calibration error on device {device_id} domain '{pmu_domain}' (CSR {ring_csr_offset:#010x}, pll={pll_frequency_khz}kHz, watermark={watermark_slots}): {reason}"
)]
pub struct PmuSiliconRingCalibrationDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Hardware `PMU` counter domain name.
    pub pmu_domain: &'static str,
    /// BAR0 PMU ring CSR byte offset.
    pub ring_csr_offset: u64,
    /// Sampled PLL frequency in kilohertz (`0` when invalid/unlocked).
    pub pll_frequency_khz: u32,
    /// Observed PMU ring watermark slot occupancy.
    pub watermark_slots: u32,
    /// Detailed PLL divider or ring watermark calibration diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::HibCommandRingInterruptError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "HIB command ring interrupt error on device {device_id} core {core_id} (head={ring_head}, tail={ring_tail}, eventfd={eventfd_raw}, devsta={pcie_devsta_bits:#06x}): {reason}"
)]
pub struct HibCommandRingInterruptDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Physical `TensorCore` ordinal (`0` or `1`).
    pub core_id: u8,
    /// Observed BAR0 HIB command-ring head pointer.
    pub ring_head: u32,
    /// Observed BAR0 HIB command-ring tail pointer.
    pub ring_tail: u32,
    /// Raw Linux `eventfd` completion descriptor (`-1` when unbound).
    pub eventfd_raw: i32,
    /// Sampled `PCIe` Device Status (`DEVSTA`) register bits.
    pub pcie_devsta_bits: u16,
    /// Detailed MSI-X / BAR0 command-ring completion diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PcieAcsP2pTopologyError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "PCIe ACS P2P topology error between '{source_bdf}' and TPU '{target_tpu_bdf}' (switch={switch_bdf:?}, acs_ctrl={acs_ctrl_reg:#06x}, iommu_group={iommu_group}): {reason}"
)]
pub struct PcieAcsP2pTopologyDetail {
    /// Source `NVMe` or RDMA NIC `PCIe` BDF address.
    pub source_bdf: String,
    /// Target Cloud TPU `PCIe` BDF address.
    pub target_tpu_bdf: String,
    /// Common upstream `PCIe` switch BDF address, if any.
    pub switch_bdf: Option<String>,
    /// Sampled `PCI_EXT_CAP_ID_ACS` (`0x000D`) control register bits.
    pub acs_ctrl_reg: u16,
    /// Target `VFIO` IOMMU group identifier.
    pub iommu_group: u32,
    /// Detailed ACS capability or `NVMe` CMB P2PDMA diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PreUngatedSiliconLeaseError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Pre-ungated silicon lease error on device {device_id} (vfio_fd={vfio_container_fd}, socket='{lease_socket_path}', hib_state={observed_hib_state}): {reason}"
)]
pub struct PreUngatedSiliconLeaseDetail {
    /// Logical TPU device ordinal.
    pub device_id: u32,
    /// Inherited `VFIO` container or `/dev/accel*` lease file descriptor (`-1` if missing).
    pub vfio_container_fd: i32,
    /// Unix-domain `SCM_RIGHTS` lease socket path.
    pub lease_socket_path: String,
    /// Observed BAR0 HIB silicon security posture mnemonic.
    pub observed_hib_state: &'static str,
    /// Detailed pre-ungated silicon lease handoff or `PXC_CSRS` clock-island diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::RdmaNicDmaBufRegistrationError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "RDMA NIC dma-buf registration error on NIC '{nic_device_name}' -> TPU {tpu_bdf} (fd={dmabuf_fd}, bar2={bar2_offset:#x}, len={length_bytes}): {reason}"
)]
pub struct RdmaNicDmaBufRegistrationDetail {
    /// `libibverbs` RDMA NIC device name (e.g. `"mlx5_0"` or `"gvnic_0"`).
    pub nic_device_name: String,
    /// Target TPU `PCIe` `domain:bus:device.function` address.
    pub tpu_bdf: String,
    /// Exported BAR2 `dma-buf` file descriptor.
    pub dmabuf_fd: i32,
    /// Byte offset inside the pinned BAR2 HBM aperture.
    pub bar2_offset: u64,
    /// Requested memory-region registration byte length.
    pub length_bytes: u64,
    /// Detailed `ibv_reg_dmabuf_mr` peer memory-region registration diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::VfioContainerAttachError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "VFIO container/group attach failed on device {device_id} (group={iommu_group}, bdf='{pci_bdf}', step='{handshake_step}', errno={os_errno:?}): {reason}"
)]
pub struct VfioContainerAttachDetail {
    /// Logical or physical TPU chip ordinal.
    pub device_id: u32,
    /// Linux `/dev/vfio/<group>` IOMMU group identifier (`-1` when container open failed).
    pub iommu_group: i32,
    /// `PCIe` Domain:Bus:Device.Function address string (e.g. `"0000:00:04.0"`).
    pub pci_bdf: String,
    /// Failing VFIO step (`"open_container"`, `"VFIO_SET_IOMMU"`, `"iommufd"`, `"VFIO_GROUP_GET_DEVICE_FD"`).
    pub handshake_step: String,
    /// Optional Linux `errno` reported by `open` or `ioctl`.
    pub os_errno: Option<i32>,
    /// Detailed VFIO container/group attachment failure diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::VfioRegionMapError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "VFIO region map error on device {device_id} region {region_index} (offset={region_offset:#x}, size={region_size:#x}, errno={os_errno:?}): {reason}"
)]
pub struct VfioRegionMapDetail {
    /// Logical or physical TPU chip ordinal.
    pub device_id: u32,
    /// `VFIO_PCI_*_REGION_INDEX` (`0` = BAR0, `2` = BAR2, `4` = BAR4, `7` = PCI config).
    pub region_index: u32,
    /// Physical region byte offset cookie returned by `VFIO_DEVICE_GET_REGION_INFO`.
    pub region_offset: u64,
    /// Region byte length requested for `mmap` or config write.
    pub region_size: u64,
    /// Optional Linux `errno` reported by `ioctl` or `mmap`.
    pub os_errno: Option<i32>,
    /// Detailed `VFIO_DEVICE_GET_REGION_INFO`, `PCI_COMMAND_MASTER`, or BAR `mmap` diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PhysicalHibBringUpError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Physical HIB/PLL/GCSR bring-up error on device {device_id} ({generation}, stage='{bringup_stage}', csr={csr_offset:#x}, expected={expected_mask:#x}, observed={observed_csr:#x}): {reason}"
)]
pub struct PhysicalHibBringUpDetail {
    /// Physical TPU chip ordinal.
    pub device_id: u32,
    /// Cloud TPU generation mnemonic (`"v4"`, `"v5e"`, `"v5p"`, `"v6e"`, `"v7x"`).
    pub generation: String,
    /// Failing bring-up stage (`"hib_mailbox"`, `"pll_lock"`, `"clock_island_ungate"`, `"gcsr_reset"`).
    pub bringup_stage: String,
    /// Physical BAR0/BAR2/GCSR byte offset polled or programmed.
    pub csr_offset: u64,
    /// Expected ready/lock bitmask.
    pub expected_mask: u64,
    /// Observed hardware CSR value at failure or timeout.
    pub observed_csr: u64,
    /// Detailed HIB/PLL/clock-island/GCSR bring-up diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::PhysicalHbmDmaEngineError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Physical HBM DMA engine error on device {device_id} queue {queue_index} ({direction}, iova={host_iova:#x}, hbm={physical_hbm_addr:#x}, status={dma_status_csr:#x}): {reason}"
)]
pub struct PhysicalHbmDmaEngineDetail {
    /// Physical TPU chip ordinal.
    pub device_id: u32,
    /// Hardware HIB / `TensorCore` DMA queue index.
    pub queue_index: u32,
    /// Transfer direction mnemonic (`"H2D"`, `"D2H"`, `"D2D"`).
    pub direction: String,
    /// Pinned host IOMMU IOVA address.
    pub host_iova: u64,
    /// Target physical on-package HBM byte address.
    pub physical_hbm_addr: u64,
    /// Observed hardware DMA status or fault CSR value.
    pub dma_status_csr: u64,
    /// Detailed DMA ring timeout, IOVA page-fault, or descriptor alignment diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::HardwareAsicTrapError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Hardware ASIC trap on device {device_id} core '{core_label}' at PC {faulting_pc:#x} (op='{hlo_op_name}', error_csr={error_data_csr:#x}): {reason}"
)]
pub struct HardwareAsicTrapDetail {
    /// Physical TPU chip ordinal.
    pub device_id: u32,
    /// Faulting sequencer core label (`"TC0"`, `"TC1"`, `"SC0"`, `"HBM_ECC"`).
    pub core_label: String,
    /// Faulting hardware `PC` GCSR value.
    pub faulting_pc: u64,
    /// Raw `SCALAR_PROGRAM_ERROR_DATA`, `VECTOR_PROGRAM_ERROR_DATA`, `SYNC_FLAG_OVERFLOW`, or ECC CSR word.
    pub error_data_csr: u64,
    /// Originating HLO/`StableHLO` instruction name resolved via `CompilerMetadata` source map.
    pub hlo_op_name: String,
    /// Detailed runtime silicon trap or coroner core-dump latch diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::EmulatedHbmQuotaExceededError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Emulated HBM quota exceeded on device {device_id} ({generation}, requested={requested_bytes} B, allocated={allocated_bytes} B, limit={emulated_hbm_limit_bytes} B): {reason}"
)]
pub struct EmulatedHbmQuotaExceededDetail {
    /// Emulated TPU chip ordinal.
    pub device_id: u32,
    /// Cloud TPU generation mnemonic (`"v2"`..`"v7x"`).
    pub generation: &'static str,
    /// Requested allocation size in bytes.
    pub requested_bytes: u64,
    /// Currently allocated emulated HBM bytes on the device before this request.
    pub allocated_bytes: u64,
    /// Active emulated HBM quota ceiling in bytes.
    pub emulated_hbm_limit_bytes: u64,
    /// Detailed pre-quota HBM capacity overflow diagnostic.
    pub reason: String,
}

/// Boxed diagnostic payload for [`crate::error::LibTpuError::VirtualMeshThreadBudgetError`] keeping
/// `size_of::<LibTpuError>() <= 96` under `variant_size_differences = "deny"`.
#[derive(Debug, Clone, PartialEq, Eq, Display)]
#[display(
    "Virtual mesh thread budget error (virtual_chips={virtual_chips}, requested_threads_per_chip={requested_threads_per_chip}, host_physical_cores={host_physical_cores}): {reason}"
)]
pub struct VirtualMeshThreadBudgetDetail {
    /// Number of active virtual SPMD TPU chips on the host.
    pub virtual_chips: u32,
    /// Requested worker threads per virtual TPU chip (`--xla_tpu_virtual_chip_threads`).
    pub requested_threads_per_chip: u32,
    /// Detected physical CPU core count on the host.
    pub host_physical_cores: u32,
    /// Detailed virtual SPMD sub-team thread budgeting diagnostic.
    pub reason: String,
}
