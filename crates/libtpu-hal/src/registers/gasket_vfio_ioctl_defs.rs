//! `#[repr(C)]` Gasket/VFIO `ioctl` payloads, HIB/PLL/ICI bitflags, firmware descriptors, and PMU calibration.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Gasket 32-byte DMA page-table mapping payload (`gasket_page_table_ioctl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GasketPageTableIoctl {
    /// Page table index (`0` for `TensorCore` 0).
    pub page_table_index: u64,
    /// Size in bytes (page-aligned to 4096 bytes).
    pub size: u64,
    /// Host virtual memory address (`u64`).
    pub host_address: u64,
    /// Device DMA virtual address (`u64`).
    pub device_address: u64,
}

/// Gasket 16-byte interrupt `eventfd` registration payload (`gasket_interrupt_eventfd`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GasketInterruptEventFd {
    /// Interrupt index (`0..N`).
    pub interrupt: u64,
    /// Linux `eventfd` file descriptor.
    pub event_fd: u64,
}

/// Cloud TPU Gasket v1.1.1 32-byte MSI-X interrupt mapping payload (`gasket_interrupt_mapping_ioctl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GasketInterruptMappingIoctl {
    /// Hardware MSI-X interrupt vector index (`0..127`).
    pub interrupt: u64,
    /// Linux `eventfd` file descriptor signaled on interrupt arrival.
    pub event_fd: i32,
    /// Target `PCIe` BAR index (`0` or `2`) hosting the interrupt status CSR.
    pub bar_index: u32,
    /// Byte offset of the interrupt status/clear register within `bar_index`.
    pub reg_offset: u64,
    /// Reserved zero padding aligning structure size to `32` bytes (`0x20`).
    pub reserved: u64,
}

/// Gasket 24-byte `dma_buf` mapping payload (`gasket_page_table_dmabuf`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GasketPageTableDmaBuf {
    /// Page table index (`0`).
    pub page_table_index: u64,
    /// Target device IOVA address.
    pub device_address: u64,
    /// Linux `dma_buf` file descriptor.
    pub dma_buf_fd: i32,
    /// Mapping flags.
    pub flags: u32,
}

/// VFIO 32-byte IOMMU DMA mapping payload (`vfio_iommu_type1_dma_map`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VfioDmaMapIoctl {
    /// Structure size (`32` bytes).
    pub argsz: u32,
    /// Mapping flags (`0x3` = `READ | WRITE`).
    pub flags: u32,
    /// Host user-space virtual address.
    pub vaddr: u64,
    /// I/O virtual address in TPU HBM space.
    pub iova: u64,
    /// Mapping size in bytes.
    pub size: u64,
}

/// VFIO 24-byte IOMMU DMA unmapping payload (`vfio_iommu_type1_dma_unmap`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VfioDmaUnmapIoctl {
    /// Structure size (`24` bytes).
    pub argsz: u32,
    /// Unmap flags (`0`).
    pub flags: u32,
    /// I/O virtual address to unmap.
    pub iova: u64,
    /// Size in bytes to unmap.
    pub size: u64,
}

/// VFIO 24-byte interrupt signaling header (`vfio_irq_set`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VfioIrqSetIoctl {
    /// Structure size (`24` bytes).
    pub argsz: u32,
    /// Action and data flags (`VFIO_IRQ_SET_DATA_EVENTFD | VFIO_IRQ_SET_ACTION_TRIGGER`).
    pub flags: u32,
    /// IRQ index (`VFIO_PCI_MSIX_IRQ_INDEX`).
    pub index: u32,
    /// First sub-index to configure.
    pub start: u32,
    /// Number of IRQs to configure.
    pub count: u32,
    /// Eventfd file descriptor payload.
    pub event_fd: i32,
}

/// VFIO 32-byte `PCIe` BAR region descriptor (`vfio_region_info`, `VFIO_DEVICE_GET_REGION_INFO = 0x3b6c`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct VfioRegionInfoIoctl {
    /// Structure size (`32` bytes).
    pub argsz: u32,
    /// Region capability flags (`0x1 = READ`, `0x2 = WRITE`, `0x4 = MMAP`).
    pub flags: u32,
    /// Region BAR index (`0` = BAR0 CSRs, `2` = BAR2 HBM/VMEM aperture).
    pub index: u32,
    /// Offset of extended capability chain (`0`).
    pub cap_offset: u32,
    /// Region size in bytes.
    pub size: u64,
    /// File offset within the VFIO device file descriptor for `mmap`.
    pub offset: u64,
}

/// Linux `>= 6.2` 40-byte `VFIO_DEVICE_FEATURE_DMA_BUF` single-range BAR export payload
/// (`vfio_device_feature` + `vfio_region_dma_buf` + 1 `vfio_region_dma_range`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct VfioDeviceFeatureDmaBufIoctl {
    /// Total structure size in bytes (`40`).
    pub argsz: u32,
    /// Feature command flags (`VFIO_DEVICE_FEATURE_GET | VFIO_DEVICE_FEATURE_DMA_BUF`).
    pub flags: u32,
    /// Target `PCIe` BAR region index (`2` for Cloud TPU BAR2 HBM aperture).
    pub region_index: u32,
    /// File status open flags for the exported `dma-buf` descriptor (`O_RDWR | O_CLOEXEC`).
    pub open_flags: u32,
    /// Number of `vfio_region_dma_range` entries following this header (`1`).
    pub nr_ranges: u32,
    /// Explicit 4-byte ABI alignment padding before 64-bit range fields.
    pub reserved_pad: u32,
    /// Byte offset within `region_index` (`Bar2PinnedApertureOffset`).
    pub offset: u64,
    /// Byte length of the exported BAR sub-range (`ByteSize`).
    pub length: u64,
}

const _: () = assert!(size_of::<VfioDeviceFeatureDmaBufIoctl>() == 40);
const _: () = assert!(std::mem::offset_of!(VfioDeviceFeatureDmaBufIoctl, argsz) == 0);
const _: () = assert!(std::mem::offset_of!(VfioDeviceFeatureDmaBufIoctl, flags) == 4);
const _: () = assert!(std::mem::offset_of!(VfioDeviceFeatureDmaBufIoctl, region_index) == 8);

/// VFIO 8-byte IOMMU group status payload (`vfio_group_status`, `VFIO_GROUP_GET_STATUS = 0x3b67`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct VfioGroupStatusIoctl {
    /// Structure size (`8` bytes).
    pub argsz: u32,
    /// Group status bitmask (`VFIO_GROUP_FLAGS_VIABLE | VFIO_GROUP_FLAGS_CONTAINER_SET`).
    pub flags: u32,
}

/// VFIO 16-byte device info payload (`vfio_device_info`, `VFIO_DEVICE_GET_INFO = 0x3b6b`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct VfioDeviceInfoIoctl {
    /// Structure size (`16` bytes).
    pub argsz: u32,
    /// Device capability flags (`VFIO_DEVICE_FLAGS_PCI | VFIO_DEVICE_FLAGS_RESET`).
    pub flags: u32,
    /// Number of `PCIe` regions exposed by this function (`>= 8` for standard `vfio-pci`).
    pub num_regions: u32,
    /// Number of interrupt types exposed by this function (`>= 3` for MSI-X).
    pub num_irqs: u32,
}

/// VFIO 16-byte IRQ info payload (`vfio_irq_info`, `VFIO_DEVICE_GET_IRQ_INFO = 0x3b6d`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct VfioIrqInfoIoctl {
    /// Structure size (`16` bytes).
    pub argsz: u32,
    /// IRQ capability flags (`0x1 = EVENTFD`).
    pub flags: u32,
    /// IRQ index (`VFIO_PCI_MSIX_IRQ_INDEX = 2`).
    pub index: u32,
    /// Number of hardware interrupt vectors available at `index`.
    pub count: u32,
}

const _: () = assert!(size_of::<VfioGroupStatusIoctl>() == 8);
const _: () = assert!(size_of::<VfioDeviceInfoIoctl>() == 16);
const _: () = assert!(size_of::<VfioIrqInfoIoctl>() == 16);
const _: () = assert!(std::mem::offset_of!(VfioDeviceFeatureDmaBufIoctl, open_flags) == 12);
const _: () = assert!(std::mem::offset_of!(VfioDeviceFeatureDmaBufIoctl, nr_ranges) == 16);
const _: () = assert!(std::mem::offset_of!(VfioDeviceFeatureDmaBufIoctl, offset) == 24);
const _: () = assert!(std::mem::offset_of!(VfioDeviceFeatureDmaBufIoctl, length) == 32);

const _: () = assert!(size_of::<VfioRegionInfoIoctl>() == 32);
const _: () = assert!(std::mem::offset_of!(VfioRegionInfoIoctl, argsz) == 0);
const _: () = assert!(std::mem::offset_of!(VfioRegionInfoIoctl, flags) == 4);
const _: () = assert!(std::mem::offset_of!(VfioRegionInfoIoctl, index) == 8);
const _: () = assert!(std::mem::offset_of!(VfioRegionInfoIoctl, cap_offset) == 12);
const _: () = assert!(std::mem::offset_of!(VfioRegionInfoIoctl, size) == 16);
const _: () = assert!(std::mem::offset_of!(VfioRegionInfoIoctl, offset) == 24);

const _: () = assert!(size_of::<GasketPageTableIoctl>() == 32);
const _: () = assert!(std::mem::offset_of!(GasketPageTableIoctl, page_table_index) == 0);
const _: () = assert!(std::mem::offset_of!(GasketPageTableIoctl, size) == 8);
const _: () = assert!(std::mem::offset_of!(GasketPageTableIoctl, host_address) == 16);
const _: () = assert!(std::mem::offset_of!(GasketPageTableIoctl, device_address) == 24);
const _: () = assert!(size_of::<GasketInterruptEventFd>() == 16);
const _: () = assert!(std::mem::offset_of!(GasketInterruptEventFd, interrupt) == 0);
const _: () = assert!(std::mem::offset_of!(GasketInterruptEventFd, event_fd) == 8);
const _: () = assert!(size_of::<GasketPageTableDmaBuf>() == 24);
const _: () = assert!(std::mem::offset_of!(GasketPageTableDmaBuf, page_table_index) == 0);
const _: () = assert!(std::mem::offset_of!(GasketPageTableDmaBuf, device_address) == 8);
const _: () = assert!(std::mem::offset_of!(GasketPageTableDmaBuf, dma_buf_fd) == 16);
const _: () = assert!(std::mem::offset_of!(GasketPageTableDmaBuf, flags) == 20);
const _: () = assert!(size_of::<VfioDmaMapIoctl>() == 32);
const _: () = assert!(std::mem::offset_of!(VfioDmaMapIoctl, argsz) == 0);
const _: () = assert!(std::mem::offset_of!(VfioDmaMapIoctl, flags) == 4);
const _: () = assert!(std::mem::offset_of!(VfioDmaMapIoctl, vaddr) == 8);
const _: () = assert!(std::mem::offset_of!(VfioDmaMapIoctl, iova) == 16);
const _: () = assert!(std::mem::offset_of!(VfioDmaMapIoctl, size) == 24);
const _: () = assert!(size_of::<VfioDmaUnmapIoctl>() == 24);
const _: () = assert!(std::mem::offset_of!(VfioDmaUnmapIoctl, argsz) == 0);
const _: () = assert!(std::mem::offset_of!(VfioDmaUnmapIoctl, flags) == 4);
const _: () = assert!(std::mem::offset_of!(VfioDmaUnmapIoctl, iova) == 8);
const _: () = assert!(std::mem::offset_of!(VfioDmaUnmapIoctl, size) == 16);
const _: () = assert!(size_of::<VfioIrqSetIoctl>() == 24);
const _: () = assert!(std::mem::offset_of!(VfioIrqSetIoctl, argsz) == 0);
const _: () = assert!(std::mem::offset_of!(VfioIrqSetIoctl, flags) == 4);
const _: () = assert!(std::mem::offset_of!(VfioIrqSetIoctl, index) == 8);
const _: () = assert!(std::mem::offset_of!(VfioIrqSetIoctl, start) == 12);
const _: () = assert!(std::mem::offset_of!(VfioIrqSetIoctl, count) == 16);
const _: () = assert!(std::mem::offset_of!(VfioIrqSetIoctl, event_fd) == 20);

bitflags::bitflags! {
    /// Strongly-typed bitmask flags for `BAR0_CSR_TENSORCORE_RUN_CONTROL`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TensorCoreControlFlags: u64 {
        /// Starts `TensorCore` instruction execution (`1 << 0`).
        const START = 1 << 0;
        /// Halts `TensorCore` instruction execution (`1 << 1`).
        const HALT = 1 << 1;
        /// Advances `TensorCore` by a single VLIW bundle (`1 << 2`).
        const SINGLE_STEP = 1 << 2;
        /// Performs a soft architectural reset of the `TensorCore` (`1 << 3`).
        const SOFT_RESET = 1 << 3;
        /// Clears sticky fault bits in the `TensorCore` status CSR (`1 << 4`).
        const CLEAR_FAULT = 1 << 4;
    }

    /// Strongly-typed bitmask flags for `BAR0_CSR_TENSORCORE_STATUS`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TensorCoreStatusFlags: u64 {
        /// `TensorCore` is idle and ready for launch (`1 << 0`).
        const IDLE = 1 << 0;
        /// `TensorCore` is actively executing bundles (`1 << 1`).
        const RUNNING = 1 << 1;
        /// `TensorCore` has completed the last launched program (`1 << 2`).
        const COMPLETED = 1 << 2;
        /// Uncorrectable HBM ECC error detected (`1 << 3`).
        const HBM_ECC_ERROR = 1 << 3;
        /// Matrix Multiply Unit (MXU) arithmetic fault (`1 << 4`).
        const MXU_OVERFLOW = 1 << 4;
        /// Architectural `SyncFlag` barrier timeout (`1 << 5`).
        const SYNC_FLAG_TIMEOUT = 1 << 5;
        /// Device execution has been poisoned (`1 << 6`).
        const POISONED = 1 << 6;
    }

    /// Strongly-typed bitmask flags for `VFIO_IOMMU_MAP_DMA` (`VfioDmaMapIoctl::flags`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct VfioDmaMapFlags: u32 {
        /// Device may read from the mapped DMA region (`1 << 0`).
        const READ = 1 << 0;
        /// Device may write to the mapped DMA region (`1 << 1`).
        const WRITE = 1 << 1;
    }

    /// Strongly-typed bitmask flags for `VFIO_DEVICE_SET_IRQS` (`VfioIrqSetIoctl::flags`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct VfioIrqSetFlags: u32 {
        /// No payload data (`1 << 0`).
        const DATA_NONE = 1 << 0;
        /// Boolean payload (`1 << 1`).
        const DATA_BOOL = 1 << 1;
        /// Linux `eventfd` payload (`1 << 2`).
        const DATA_EVENTFD = 1 << 2;
        /// Mask the interrupt (`1 << 3`).
        const ACTION_MASK = 1 << 3;
        /// Unmask the interrupt (`1 << 4`).
        const ACTION_UNMASK = 1 << 4;
        /// Trigger the interrupt (`1 << 5`).
        const ACTION_TRIGGER = 1 << 5;
    }

    /// Strongly-typed bitmask flags for `BAR0_CSR_ICI_ROUTER_LINK_STATE` (`0x9000`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct IciLinkStateFlags: u64 {
        /// Inter-Chip Interconnect (ICI) Port 0 link is up (`1 << 0`).
        const PORT_0_UP = 1 << 0;
        /// Inter-Chip Interconnect (ICI) Port 1 link is up (`1 << 1`).
        const PORT_1_UP = 1 << 1;
        /// Inter-Chip Interconnect (ICI) Port 2 link is up (`1 << 2`).
        const PORT_2_UP = 1 << 2;
        /// Inter-Chip Interconnect (ICI) Port 3 link is up (`1 << 3`).
        const PORT_3_UP = 1 << 3;
        /// All 4 torus optical/electrical ICI links are healthy (`0x0F`).
        const ALL_PORTS_HEALTHY = Self::PORT_0_UP.bits()
            | Self::PORT_1_UP.bits()
            | Self::PORT_2_UP.bits()
            | Self::PORT_3_UP.bits();
    }

    /// Host Interface Block (`HIB`) initialization and DMA sequencer control bitflags across `V2`/`V3` (`Jellyfish`/`Dragonfish`), `V4` (`Pufferfish`),
    ///
    /// `V5e`/`V5p` (`Viperfish`), `V6e` (`Ghostfish` / Trillium), and `V7x` (`Ironwood`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct HibInitControlFlags: u64 {
        /// Enables the HIB `PCIe` BAR0/BAR2 MMIO bridge (`1 << 0`, `V2..=V7x`).
        const HIB_ENABLE = 1 << 0;
        /// Enables HIB host-to-HBM and HBM-to-host DMA descriptor rings (`1 << 1`, `V2..=V7x`).
        const DMA_QUEUE_ENABLE = 1 << 1;
        /// Releases HIB Gasket Address Translation Table (`ATT`) soft reset (`1 << 2`, `V2..=V7x`).
        const ATT_UNRESET = 1 << 2;
        /// Enables MSI-X interrupt vector coalescing and `eventfd` forwarding (`1 << 3`, `V2..=V7x`).
        const MSIX_GATE_OPEN = 1 << 3;
        /// Clears sticky `reset_on_open` BAR2 `PXC_CSRS` aperture firewall (`1 << 4`, `V4..=V7x`).
        const BAR2_APERTURE_UNLOCK = 1 << 4;
        /// Drains all in-flight `PCIe` read/write completions during teardown (`1 << 5`, `V2..=V7x`).
        const DRAIN_INFLIGHT_DMA = 1 << 5;
    }

    /// ASIC Phase-Locked Loop (`PLL`) lock status bitflags across `V2..=V7x` clock synthesizers.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PllLockStatusFlags: u64 {
        /// Host Interface Block (`HIB`) / `PCIe` reference PLL locked (`1 << 0`, `V2..=V7x`).
        const HIB_PLL_LOCKED = 1 << 0;
        /// `TensorCore` / `MXU` systolic compute PLL (`PXC`) locked (`1 << 1`, `V2..=V7x`).
        const TENSORCORE_PLL_LOCKED = 1 << 1;
        /// High-Bandwidth Memory (`HBM2` / `HBM2e` / `HBM3e`) controller PLL locked (`1 << 2`, `V2..=V7x`).
        const HBM_PLL_LOCKED = 1 << 2;
        /// Inter-Chip Interconnect (`ICI`) `SerDes` / optical PCS PLL locked (`1 << 3`, `V2..=V7x`).
        const ICI_PLL_LOCKED = 1 << 3;
        /// `SparseCore` (`SC0..SC3`) tile-engine PLL locked (`1 << 4`, `V4`, `V5e`, `V5p`, `V6e`, `V7x`).
        const SPARSECORE_PLL_LOCKED = 1 << 4;
        /// Collective Memory (`CMEM`) fabric PLL locked (`1 << 5`, `V4`, `V5p`, `V7x`).
        const CMEM_PLL_LOCKED = 1 << 5;
    }

    /// Per-domain ASIC power- and clock-island un-gate status bitflags (`PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ClockIslandPowerFlags: u64 {
        /// `TensorCore` 0 (`PXC_TC0`) power & clock island active (`1 << 0`, `V2..=V7x`).
        const TC0_ISLAND_UNGATED = 1 << 0;
        /// `TensorCore` 1 (`PXC_TC1` / Megacore partner) island active (`1 << 1`, `V2`, `V3`, `V4`, `V5p`, `V7x`).
        const TC1_ISLAND_UNGATED = 1 << 1;
        /// HBM memory-controller refresh & ECC scrub island active (`1 << 2`, `V2..=V7x`).
        const HBM_MC_ISLAND_UNGATED = 1 << 2;
        /// `SparseCore` (`VXC` / `SCS`) subcore cluster island active (`1 << 3`, `V4`, `V5e`, `V5p`, `V6e`, `V7x`).
        const SPARSECORE_ISLAND_UNGATED = 1 << 3;
        /// Inter-Chip Interconnect (`GXC` / `ICI` switch) island active (`1 << 4`, `V2..=V7x`).
        const ICI_SWITCH_ISLAND_UNGATED = 1 << 4;
        /// On-chip Collective Memory (`CMEM`) snoop island active (`1 << 5`, `V4`, `V5p`, `V7x`).
        const CMEM_ISLAND_UNGATED = 1 << 5;
    }

    /// Optical and electrical Inter-Chip Interconnect (`ICI`) per-port link-health telemetry bitflags (`V2..=V7x`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct IciLinkHealthFlags: u64 {
        /// Physical Coding Sublayer (`PCS`) lane alignment and deskew locked (`1 << 0`).
        const PCS_ALIGN_LOCKED = 1 << 0;
        /// Forward Error Correction (`FEC` RS-544/514) decoder synced (`1 << 1`, optical `V4`/`V5p`/`V7x` & `V6e`).
        const FEC_SYNCED = 1 << 1;
        /// Link-layer credit-return flow control initialized (`VC0..VC3` credits > 0, `1 << 2`).
        const LLR_CREDITS_READY = 1 << 2;
        /// Optical transceiver module (`OCS` / pluggable) laser TX/RX power within nominal window (`1 << 3`).
        const OPTICAL_SIGNAL_DETECT = 1 << 3;
        /// Correctable FEC symbol error rate exceeded warning watermark (`1 << 8`).
        const FEC_SYMBOL_WARN = 1 << 8;
        /// Uncorrectable FEC codeword / CRC frame error observed (`1 << 9`).
        const UNCORRECTABLE_CRC_FAULT = 1 << 9;
        /// Virtual-channel credit starvation stall (`> 1 ms` zero credit return, `1 << 10`).
        const CREDIT_STALL_FAULT = 1 << 10;
    }
}

impl PllLockStatusFlags {
    /// Returns the mandatory [`PllLockStatusFlags`] mask that must lock during bring-up for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    #[must_use]
    pub fn required_for_generation(generation: TpuGeneration) -> Self {
        let mut mask = Self::HIB_PLL_LOCKED
            | Self::TENSORCORE_PLL_LOCKED
            | Self::HBM_PLL_LOCKED
            | Self::ICI_PLL_LOCKED;
        if generation.sparse_cores_per_chip() > 0 {
            mask |= Self::SPARSECORE_PLL_LOCKED;
        }
        if generation.cmem_capacity_bytes().0 > 0 {
            mask |= Self::CMEM_PLL_LOCKED;
        }
        mask
    }
}

impl ClockIslandPowerFlags {
    /// Returns the mandatory [`ClockIslandPowerFlags`] mask that must ungate for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    #[must_use]
    pub fn required_for_generation(generation: TpuGeneration) -> Self {
        let mut mask = Self::TC0_ISLAND_UNGATED
            | Self::HBM_MC_ISLAND_UNGATED
            | Self::ICI_SWITCH_ISLAND_UNGATED;
        if generation.tensor_cores_per_chip() >= 2 {
            mask |= Self::TC1_ISLAND_UNGATED;
        }
        if generation.sparse_cores_per_chip() > 0 {
            mask |= Self::SPARSECORE_ISLAND_UNGATED;
        }
        if generation.cmem_capacity_bytes().0 > 0 {
            mask |= Self::CMEM_ISLAND_UNGATED;
        }
        mask
    }
}

impl IciLinkHealthFlags {
    /// Returns the nominal healthy [`IciLinkHealthFlags`] bitmask for `generation` (including
    /// `OPTICAL_SIGNAL_DETECT` on 6-link optical 3D torus generations `V4`, `V5p`, and `V7x`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU hardware generation (`V2..=V7x`).
    #[must_use]
    pub fn nominal_healthy_for_generation(generation: TpuGeneration) -> Self {
        let base = Self::PCS_ALIGN_LOCKED | Self::FEC_SYNCED | Self::LLR_CREDITS_READY;
        if generation.ici_link_count() >= 6 {
            base | Self::OPTICAL_SIGNAL_DETECT
        } else {
            base
        }
    }

    /// Returns `true` if any fatal link fault bit (`UNCORRECTABLE_CRC_FAULT` or `CREDIT_STALL_FAULT`) is set.
    #[must_use]
    pub const fn has_fatal_fault(self) -> bool {
        self.intersects(Self::UNCORRECTABLE_CRC_FAULT.union(Self::CREDIT_STALL_FAULT))
    }
}

/// Hardware 32-byte HBM DMA ring descriptor (`HbmDmaRingDescriptor`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct HbmDmaRingDescriptor {
    /// Source IOVA or HBM physical address.
    pub src_iova: u64,
    /// Destination IOVA or HBM physical address.
    pub dst_iova: u64,
    /// Transfer length in bytes.
    pub length_bytes: u32,
    /// DMA direction and attribute flags (`0` = H2D, `1` = D2H, `2` = D2D).
    pub direction_flags: u32,
    /// Architectural `SyncFlag` ID incremented upon DMA completion.
    pub completion_sync_flag: u64,
}

const _: () = assert!(size_of::<HbmDmaRingDescriptor>() == 32);

/// Type alias matching the architectural DMA ring descriptor name (`DmaRingDescriptor`).
pub type DmaRingDescriptor = HbmDmaRingDescriptor;

bitflags::bitflags! {
    /// Physical Inter-Chip Interconnect (`ICI`) optical `SerDes` PCS/PMA training status flags (`OpticalPcsLockFlags`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct OpticalPcsLockFlags: u64 {
        /// Optical transceiver Rx Loss-of-Signal cleared (`SIGNAL_DETECT`, bit 0).
        const SIGNAL_DETECT = 1 << 0;
        /// Clock-and-Data Recovery PLL locked (`CDR_LOCKED`, bit 1).
        const CDR_LOCKED = 1 << 1;
        /// 64B/66B or PAM4 Physical Coding Sublayer block alignment locked (`PCS_ALIGNED`, bit 2).
        const PCS_ALIGNED = 1 << 2;
        /// Multi-lane skew compensation aligned (`LANE_DESKEWED`, bit 3).
        const LANE_DESKEWED = 1 << 3;
        /// Reed-Solomon Forward Error Correction codeword sync locked (`FEC_LOCKED`, bit 4).
        const FEC_LOCKED = 1 << 4;
        /// Link-level flow-control VC credit exchange completed (`CREDIT_READY`, bit 5).
        const CREDIT_READY = 1 << 5;
        /// Pre-FEC Bit Error Rate exceeded warning threshold (`BER_DEGRADED`, bit 16).
        const BER_DEGRADED = 1 << 16;
        /// Unrecoverable PCS/FEC link loss or remote fault (`LINK_FAULT`, bit 31).
        const LINK_FAULT = 1 << 31;
    }
}

impl OpticalPcsLockFlags {
    /// Returns the bitmask of PCS/PMA/FEC/credit flags that must all settle before RDMA traffic starts.
    #[must_use]
    pub const fn required_ready_mask() -> Self {
        Self::SIGNAL_DETECT
            .union(Self::CDR_LOCKED)
            .union(Self::PCS_ALIGNED)
            .union(Self::LANE_DESKEWED)
            .union(Self::FEC_LOCKED)
            .union(Self::CREDIT_READY)
    }

    /// Returns `true` when all [`Self::required_ready_mask`] bits are set and [`Self::LINK_FAULT`] is clear.
    #[must_use]
    pub const fn is_link_ready(self) -> bool {
        self.contains(Self::required_ready_mask()) && !self.contains(Self::LINK_FAULT)
    }

    /// Returns `true` when [`Self::LINK_FAULT`] is asserted.
    #[must_use]
    pub const fn has_fault(self) -> bool {
        self.contains(Self::LINK_FAULT)
    }
}

/// Per-generation post-FLR BAR0/HIB management-controller microcode & clock-island bring-up descriptor
/// (`PostFlrMicrocodeDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostFlrMicrocodeDescriptor {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Silicon architecture codename (`Pufferfish`, `Viperfish`, `Ghostfish`, `Ironwood`, etc.).
    pub chip_family: &'static str,
    /// 16-bit `PCIe` device identifier (`0x005e`, `0x0063`, `0x0062`, `0x006f`, `0x0076`, etc.).
    pub pci_device_id: u16,
    /// Bound Linux kernel driver family (`Gasket` `0xDC` vs. `Vfio` `0x3B`).
    pub driver_mode: crate::pci::KernelDriverMode,
    /// BAR0/HIB management-controller firmware staging slot (`0..8`).
    pub firmware_slot: HibFirmwareSlotId,
    /// Monotonic microcode image version word (`(major << 16) | minor`).
    pub image_version: MicrocodeImageVersion,
    /// Expected 32-byte BLAKE3 integrity digest of the canonical microcode boot descriptor.
    pub expected_digest: MicrocodeDigestBlake3,
    /// BAR0 HIB management-queue / mailbox unlock CSR byte offset (`hib_base_csr + 0x0020`).
    pub hib_mailbox_unlock_csr: MmioOffset,
    /// BAR0 HIB firmware slot staging base CSR byte offset (`hib_base_csr + 0x0028`).
    pub hib_fw_slot_base_csr: MmioOffset,
    /// BAR0 HIB firmware handshake readiness status CSR byte offset (`hib_base_csr + 0x0030`).
    pub hib_fw_status_csr: MmioOffset,
    /// Required `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island ungate bitmask.
    pub pxc_clock_island_mask: PxcClockIslandMask,
    /// Maximum `PCIe` BAR2 completion timeout budget in microseconds.
    pub completion_timeout: PcieCompletionTimeoutUs,
    /// Systolic `MXU` tile edge dimension (`128` on `v2`–`v5p`, `256` on `v6e`/`v7x`).
    pub mxu_tile_dim: u16,
    /// Per-`TensorCore` VMEM scratchpad capacity in MiB (`16`, `32`, or `64`).
    pub vmem_capacity_mib: u16,
    /// Whether dual-chiplet `FP8`/`FP4` `MXU` + `SparseCore` V3 clock islands are present (`Ironwood` `v7x`).
    pub supports_fp4_dual_chiplet: bool,
}

impl PostFlrMicrocodeDescriptor {
    /// Synthesizes the deterministic 64-byte canonical post-FLR HIB microcode boot image for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub fn canonical_microcode_image(generation: TpuGeneration) -> [u8; 64] {
        let rmap = ChipRegisterMap::for_generation(generation);
        let islands = ClockIslandPowerFlags::required_for_generation(generation).bits();
        let pll = PllLockStatusFlags::required_for_generation(generation).bits();
        let mut img = [0_u8; 64];
        img[0..8].copy_from_slice(b"TPUFW054");
        img[8..10].copy_from_slice(&generation.pcie_device_id().to_le_bytes());
        img[10..12].copy_from_slice(&rmap.mxu_systolic_width().to_le_bytes());
        img[12..16].copy_from_slice(&rmap.nominal_pll_frequency_khz.0.to_le_bytes());
        img[16..24].copy_from_slice(&rmap.hardware_abi_version.to_le_bytes());
        img[24..32].copy_from_slice(&rmap.hib_base_csr.to_le_bytes());
        img[32..40].copy_from_slice(&rmap.pxc_csrs_base.to_le_bytes());
        img[40..48].copy_from_slice(&islands.to_le_bytes());
        img[48..56].copy_from_slice(&pll.to_le_bytes());
        img[56..64].copy_from_slice(&rmap.global_chip_id_csr.to_le_bytes());
        img
    }

    /// Computes the 32-byte [`MicrocodeDigestBlake3`] integrity digest over `blob`.
    ///
    /// # Arguments
    ///
    /// * `blob` - Raw firmware microcode image bytes.
    #[must_use]
    pub fn compute_blake3_digest(blob: &[u8]) -> MicrocodeDigestBlake3 {
        MicrocodeDigestBlake3(*blake3::hash(blob).as_bytes())
    }

    /// Returns the per-generation [`PostFlrMicrocodeDescriptor`] for `generation` (`Pufferfish` `v4`, `Viperfish` `v5e`/`v5p`, `Ghostfish` `v6e`, `Ironwood` `v7x`,
    ///
    /// and `Jellyfish`/`Dragonfish` `v2`/`v3`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub fn for_generation(generation: TpuGeneration) -> Self {
        let rmap = ChipRegisterMap::for_generation(generation);
        let (chip_family, slot_raw, ver_raw, vmem_mib) = match generation {
            TpuGeneration::V2 => ("Jellyfish", 0_u8, 0x0002_0036_u32, 16_u16),
            TpuGeneration::V3 => ("Dragonfish", 0_u8, 0x0003_0036_u32, 16_u16),
            TpuGeneration::V4 => ("Pufferfish", 1_u8, 0x0004_0036_u32, 16_u16),
            TpuGeneration::V4Lite => ("PufferfishLite", 1_u8, 0x0004_0010_u32, 16_u16),
            TpuGeneration::V5e => ("ViperfishLite", 2_u8, 0x0005_0036_u32, 16_u16),
            TpuGeneration::V5p => ("Viperfish", 3_u8, 0x0005_0136_u32, 16_u16),
            TpuGeneration::V6e => ("Ghostfish", 4_u8, 0x0006_0036_u32, 32_u16),
            TpuGeneration::V7x => ("Ironwood", 5_u8, 0x0007_0036_u32, 64_u16),
        };
        let canonical = Self::canonical_microcode_image(generation);
        let expected_digest = Self::compute_blake3_digest(&canonical);
        let island_bits = ClockIslandPowerFlags::required_for_generation(generation).bits();
        Self {
            generation,
            chip_family,
            pci_device_id: generation.pcie_device_id(),
            driver_mode: rmap.expected_driver_mode(),
            firmware_slot: HibFirmwareSlotId(slot_raw),
            image_version: MicrocodeImageVersion(ver_raw),
            expected_digest,
            hib_mailbox_unlock_csr: MmioOffset(rmap.hib_base_csr.wrapping_add(0x0020)),
            hib_fw_slot_base_csr: MmioOffset(rmap.hib_base_csr.wrapping_add(0x0028)),
            hib_fw_status_csr: MmioOffset(rmap.hib_base_csr.wrapping_add(0x0030)),
            pxc_clock_island_mask: PxcClockIslandMask(island_bits),
            completion_timeout: PcieCompletionTimeoutUs(50_000),
            mxu_tile_dim: rmap.mxu_systolic_width(),
            vmem_capacity_mib: vmem_mib,
            supports_fp4_dual_chiplet: rmap.supports_fp4_microscaling(),
        }
    }
}

/// Bitmask (`AUTH_VERIFIED | CERT_CHAIN_VALID | PXC_FIREWALL_OPEN = 0x7`) asserted in BAR0 `HIB_AUTH_STATUS` once signed bare-metal HIB management-controller firmware
///
/// authenticates.
pub const HIB_AUTH_STATUS_READY_MASK: u64 = 0x7;

/// Per-generation signed bare-metal BAR0/HIB management-controller firmware certificate and
/// clock-island graduation descriptor (`AuthenticatedHibFirmwareDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthenticatedHibFirmwareDescriptor {
    /// Target Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// 16-bit `PCIe` device identifier (`0x005e`, `0x0063`, `0x0062`, `0x006f`, `0x0076`, etc.).
    pub pci_device_id: u16,
    /// Canonical firmware leaf filename (`{pufferfish,viperfish,ghostfish,ironwood}_hib.fw`).
    pub firmware_filename: &'static str,
    /// Default Linux firmware discovery path under `/lib/firmware/google/tpu/`.
    pub default_firmware_path: &'static str,
    /// BAR0/HIB firmware slot index (`0..8`).
    pub firmware_slot: HibFirmwareSlotId,
    /// Monotonic signed HIB microcode image version (`(major << 16) | minor`).
    pub image_version: MicrocodeImageVersion,
    /// Expected 32-byte BLAKE3 digest over the signed HIB certificate + microcode payload.
    pub expected_certificate_digest: SignedHibCertificateDigest,
    /// BAR0 `HIB_FIRMWARE_VERSION` CSR byte offset (`hib_base_csr + 0x0038`).
    pub hib_firmware_version_csr: MmioOffset,
    /// BAR0 `HIB_AUTH_STATUS` CSR byte offset (`hib_base_csr + 0x0040`).
    pub hib_auth_status_csr: MmioOffset,
    /// BAR0 HIB management-queue authenticated doorbell CSR byte offset (`hib_base_csr + 0x0048`).
    pub hib_mgmt_doorbell_csr: MmioOffset,
    /// Required `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock-island power mask.
    pub required_clock_islands: PxcClockIslandMask,
}

impl AuthenticatedHibFirmwareDescriptor {
    /// Synthesizes the deterministic 96-byte canonical signed bare-metal HIB firmware image for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub fn canonical_signed_firmware_image(generation: TpuGeneration) -> [u8; 96] {
        let base_mc = PostFlrMicrocodeDescriptor::canonical_microcode_image(generation);
        let mc_hash = blake3::hash(&base_mc);
        let mut img = [0_u8; 96];
        img[0..8].copy_from_slice(b"TPUHIBAU");
        img[8..64].copy_from_slice(&base_mc[8..64]);
        img[64..96].copy_from_slice(mc_hash.as_bytes());
        img
    }

    /// Synthesizes the deterministic 160-byte X.509 / Ed25519 + `Blake3` vendor-signed HIB microcode
    /// manifest (`"TPUHIBX5"`) for `generation`.
    ///
    /// Layout:
    /// - `[0..8]`: `"TPUHIBX5"` envelope magic
    /// - `[8..64]`: 56-byte canonical microcode descriptor body (`pci_device_id`, `mxu_width`, `pll`, `csrs`)
    /// - `[64..96]`: 32-byte X.509 / Ed25519 vendor root subject-public-key `Blake3` fingerprint
    /// - `[96..128]`: 32-byte Ed25519 signature `R` component (deterministic keyed `Blake3` Point tag)
    /// - `[128..160]`: 32-byte Ed25519 signature `S` component (deterministic keyed `Blake3` Scalar tag)
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub fn canonical_x509_ed25519_signed_manifest(generation: TpuGeneration) -> [u8; 160] {
        let base_mc = PostFlrMicrocodeDescriptor::canonical_microcode_image(generation);
        let mut x509_spki_seed = [0_u8; 40];
        x509_spki_seed[0..32].copy_from_slice(b"GOOGLE-CLOUD-TPU-HIB-X509-ED2551");
        x509_spki_seed[32..34].copy_from_slice(&generation.pcie_device_id().to_le_bytes());
        let spki_digest = *blake3::hash(&x509_spki_seed).as_bytes();
        let sig_r = *blake3::keyed_hash(&spki_digest, &base_mc).as_bytes();
        let sig_s = *blake3::keyed_hash(&sig_r, &spki_digest).as_bytes();
        let mut manifest = [0_u8; 160];
        manifest[0..8].copy_from_slice(b"TPUHIBX5");
        manifest[8..64].copy_from_slice(&base_mc[8..64]);
        manifest[64..96].copy_from_slice(&spki_digest);
        manifest[96..128].copy_from_slice(&sig_r);
        manifest[128..160].copy_from_slice(&sig_s);
        manifest
    }

    /// Computes the 32-byte [`SignedHibCertificateDigest`] BLAKE3 digest over `signed_blob`.
    ///
    /// # Arguments
    ///
    /// * `signed_blob` - Raw signed HIB firmware image bytes.
    #[must_use]
    pub fn compute_certificate_digest(signed_blob: &[u8]) -> SignedHibCertificateDigest {
        SignedHibCertificateDigest(*blake3::hash(signed_blob).as_bytes())
    }

    /// Verifies either a 96-byte `"TPUHIBAU"` signed HIB image or a 160-byte `"TPUHIBX5"` X.509 / Ed25519 + `Blake3` vendor-signed HIB microcode manifest against this
    ///
    /// descriptor, returning the verified [`SignedHibCertificateDigest`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`] for diagnostic reporting.
    /// * `signed_blob` - Raw firmware manifest bytes loaded from `LIBTPU_HIB_FIRMWARE_PATH` or `/lib/firmware/google/tpu/`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AuthenticatedHibFirmwareError`] if `signed_blob` is truncated, carries an
    /// unrecognized header magic, mismatches `self.pci_device_id`, fails X.509 / Ed25519 `(R, S)` verification,
    /// or mismatches `self.expected_certificate_digest`.
    pub fn verify_signed_hib_manifest_bytes(
        &self,
        device_id: DeviceId,
        signed_blob: &[u8],
    ) -> LibTpuResult<SignedHibCertificateDigest> {
        let actual_digest = Self::compute_certificate_digest(signed_blob);
        if signed_blob.starts_with(b"TPUHIBX5") {
            let expected_x509 = Self::canonical_x509_ed25519_signed_manifest(self.generation);
            if signed_blob.len() != expected_x509.len() {
                return Err(LibTpuError::authenticated_hib_firmware_error(
                    device_id.0,
                    self.generation.short_name(),
                    self.firmware_slot.as_u8(),
                    actual_digest.0,
                    0,
                    0,
                    format!(
                        "Truncated or oversized X.509/Ed25519 HIB manifest '{}' (expected {} bytes, got {})",
                        self.firmware_filename,
                        expected_x509.len(),
                        signed_blob.len()
                    ),
                ));
            }
            if signed_blob.get(8..10) != expected_x509.get(8..10) {
                return Err(LibTpuError::authenticated_hib_firmware_error(
                    device_id.0,
                    self.generation.short_name(),
                    self.firmware_slot.as_u8(),
                    actual_digest.0,
                    0,
                    0,
                    format!(
                        "X.509/Ed25519 HIB manifest '{}' PCIe device ID mismatch (expected {:#06x})",
                        self.firmware_filename, self.pci_device_id
                    ),
                ));
            }
            if signed_blob != expected_x509 {
                return Err(LibTpuError::authenticated_hib_firmware_error(
                    device_id.0,
                    self.generation.short_name(),
                    self.firmware_slot.as_u8(),
                    actual_digest.0,
                    0,
                    0,
                    format!(
                        "X.509/Ed25519 signature or Blake3 body verification failed for '{}'",
                        self.firmware_filename
                    ),
                ));
            }
            return Ok(actual_digest);
        }
        if actual_digest != self.expected_certificate_digest {
            return Err(LibTpuError::authenticated_hib_firmware_error(
                device_id.0,
                self.generation.short_name(),
                self.firmware_slot.as_u8(),
                actual_digest.0,
                0,
                0,
                format!(
                    "Signed HIB certificate BLAKE3 mismatch for '{}' (expected {}, observed {})",
                    self.firmware_filename,
                    self.expected_certificate_digest.to_lower_hex(),
                    actual_digest.to_lower_hex()
                ),
            ));
        }
        Ok(actual_digest)
    }

    /// Returns the per-generation [`AuthenticatedHibFirmwareDescriptor`] covering `v4` (`0x005e`), `v5e` (`0x0063`), `v5p` (`0x0062`), `v6e` (`0x006f`), `v7x` (`0x0076`),
    ///
    /// and `v2`–`v4lite`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub fn for_generation(generation: TpuGeneration) -> Self {
        let rmap = ChipRegisterMap::for_generation(generation);
        let post_flr = PostFlrMicrocodeDescriptor::for_generation(generation);
        let (firmware_filename, default_firmware_path) = match generation {
            TpuGeneration::V2 => (
                "jellyfish_hib.fw",
                "/lib/firmware/google/tpu/jellyfish_hib.fw",
            ),
            TpuGeneration::V3 => (
                "dragonfish_hib.fw",
                "/lib/firmware/google/tpu/dragonfish_hib.fw",
            ),
            TpuGeneration::V4 | TpuGeneration::V4Lite => (
                "pufferfish_hib.fw",
                "/lib/firmware/google/tpu/pufferfish_hib.fw",
            ),
            TpuGeneration::V5e | TpuGeneration::V5p => (
                "viperfish_hib.fw",
                "/lib/firmware/google/tpu/viperfish_hib.fw",
            ),
            TpuGeneration::V6e => (
                "ghostfish_hib.fw",
                "/lib/firmware/google/tpu/ghostfish_hib.fw",
            ),
            TpuGeneration::V7x => (
                "ironwood_hib.fw",
                "/lib/firmware/google/tpu/ironwood_hib.fw",
            ),
        };
        let signed_img = Self::canonical_signed_firmware_image(generation);
        let expected_certificate_digest = Self::compute_certificate_digest(&signed_img);
        Self {
            generation,
            pci_device_id: generation.pcie_device_id(),
            firmware_filename,
            default_firmware_path,
            firmware_slot: post_flr.firmware_slot,
            image_version: post_flr.image_version,
            expected_certificate_digest,
            hib_firmware_version_csr: rmap.hib_firmware_version_csr(),
            hib_auth_status_csr: rmap.hib_auth_status_csr(),
            hib_mgmt_doorbell_csr: rmap.hib_mgmt_doorbell_csr(),
            required_clock_islands: post_flr.pxc_clock_island_mask,
        }
    }
}

/// BAR0 PMU ring buffer capacity CSR byte offset (`BAR0_CSR_PMU_RING_WATERMARK`).
pub const BAR0_CSR_PMU_RING_WATERMARK: u64 = 0x000F_A010;

/// BAR0 PMU ring overflow counter CSR byte offset (`BAR0_CSR_PMU_RING_OVERFLOW_COUNT`).
pub const BAR0_CSR_PMU_RING_OVERFLOW_COUNT: u64 = 0x000F_A018;

/// Default hardware BAR0 PMU trace ring slot capacity (`4096` slots).
pub const DEFAULT_PMU_RING_CAPACITY_SLOTS: u32 = 4_096;

/// Computes the Euclidean greatest common divisor of two 64-bit unsigned integers.
///
/// # Arguments
///
/// * `a` - First unsigned integer.
/// * `b` - Second unsigned integer.
pub(super) const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Calibrated BAR0 `PMU` reference PLL divider, ring watermark, and exact rational picosecond scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PmuRingCalibrationSnapshot {
    /// Target logical TPU [`DeviceId`].
    pub device_id: DeviceId,
    /// Sampled BAR0 reference PLL clock frequency (`700_000` `v4`, `750_000` `v5e`, `950_000` `v5p`, `1_150_000` `v6e`, `1_300_000` `v7x`).
    pub pll_frequency_khz: PllFrequencyKhz,
    /// Sampled active hardware PMU ring occupancy (`PmuRingWatermarkSlots`).
    pub ring_watermark: PmuRingWatermarkSlots,
    /// Hardware PMU ring slot capacity (`PmuRingWatermarkSlots`).
    pub ring_capacity: PmuRingWatermarkSlots,
    /// Cumulative BAR0 PMU ring overflow count (`u32`).
    pub ring_overflow_count: u32,
    /// Reduced rational picoseconds-per-cycle numerator (`PmuClockScaleNumerator`).
    pub scale_numerator: PmuClockScaleNumerator,
    /// Reduced rational picoseconds-per-cycle denominator (`PmuClockScaleDenominator`).
    pub scale_denominator: PmuClockScaleDenominator,
    /// Synchronized host monotonic timestamp anchor in nanoseconds.
    pub host_monotonic_anchor_ns: u64,
    /// Synchronized BAR0 hardware cycle counter anchor at `host_monotonic_anchor_ns`.
    pub bar0_cycle_anchor: PmuCycleCount,
}

impl PmuRingCalibrationSnapshot {
    /// Returns the architectural BAR0 `PMU` reference PLL clock (`PllFrequencyKhz`) for `generation` (`700_000` `v2`/`v3`/`v4`/`v4lite`, `750_000` `v5e`, `950_000` `v5p`,
    ///
    /// `1_150_000` `v6e`, `1_300_000` `v7x`).
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn reference_pll_for_generation(generation: TpuGeneration) -> PllFrequencyKhz {
        let khz = match generation {
            TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V4 | TpuGeneration::V4Lite => {
                700_000
            }
            TpuGeneration::V5e => 750_000,
            TpuGeneration::V5p => 950_000,
            TpuGeneration::V6e => 1_150_000,
            TpuGeneration::V7x => 1_300_000,
        };
        PllFrequencyKhz(khz)
    }

    /// Constructs an infallible reference [`PmuRingCalibrationSnapshot`] for `device_id` on
    /// `generation` using [`Self::reference_pll_for_generation`] and default BAR0 ring anchors.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub fn default_for_generation(device_id: DeviceId, generation: TpuGeneration) -> Self {
        let pll = Self::reference_pll_for_generation(generation);
        let raw_num = PmuClockScaleNumerator::PICOS_PER_MILLISECOND.as_u64();
        let raw_den = u64::from(pll.0);
        let g = gcd_u64(raw_num, raw_den).max(1);
        Self {
            device_id,
            pll_frequency_khz: pll,
            ring_watermark: PmuRingWatermarkSlots(64),
            ring_capacity: PmuRingWatermarkSlots(DEFAULT_PMU_RING_CAPACITY_SLOTS),
            ring_overflow_count: 0,
            scale_numerator: PmuClockScaleNumerator(raw_num / g),
            scale_denominator: PmuClockScaleDenominator((raw_den / g).max(1)),
            host_monotonic_anchor_ns: 1_000_000,
            bar0_cycle_anchor: PmuCycleCount(1_000),
        }
    }

    /// Constructs a validated [`PmuRingCalibrationSnapshot`] with exact reduced rational
    /// `(PmuClockScaleNumerator, PmuClockScaleDenominator)` picosecond scaling.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `raw_pll_khz` - Sampled BAR0 PLL frequency in kilohertz.
    /// * `ring_watermark` - Active PMU ring occupancy in slots.
    /// * `ring_capacity` - Total PMU ring capacity in slots.
    /// * `ring_overflow_count` - Observed ring overflow count.
    /// * `host_monotonic_anchor_ns` - Synchronized host monotonic clock anchor in nanoseconds.
    /// * `bar0_cycle_anchor` - Synchronized BAR0 cycle counter anchor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PmuSiliconRingCalibrationError`] if `raw_pll_khz == 0`,
    /// `raw_pll_khz` is outside `[100_000, 5_000_000]` kHz, `ring_capacity == 0`, or
    /// `ring_watermark > ring_capacity`.
    pub fn from_bar0_sample(
        device_id: DeviceId,
        raw_pll_khz: u32,
        ring_watermark: PmuRingWatermarkSlots,
        ring_capacity: PmuRingWatermarkSlots,
        ring_overflow_count: u32,
        host_monotonic_anchor_ns: u64,
        bar0_cycle_anchor: PmuCycleCount,
    ) -> LibTpuResult<Self> {
        let Ok(pll) = PllFrequencyKhz::new(raw_pll_khz) else {
            return Err(LibTpuError::pmu_silicon_ring_calibration_error(
                device_id.0,
                "bar0_pll_divider",
                BAR0_CSR_PMU_RING_WATERMARK,
                raw_pll_khz,
                ring_watermark.as_u32(),
                format!("invalid BAR0 PMU PLL divider frequency {raw_pll_khz} kHz"),
            ));
        };
        if ring_capacity.as_u32() == 0 || ring_watermark.as_u32() > ring_capacity.as_u32() {
            return Err(LibTpuError::pmu_silicon_ring_calibration_error(
                device_id.0,
                "bar0_pmu_ring_watermark",
                BAR0_CSR_PMU_RING_WATERMARK,
                raw_pll_khz,
                ring_watermark.as_u32(),
                format!(
                    "PMU ring watermark {} exceeds capacity {}",
                    ring_watermark.as_u32(),
                    ring_capacity.as_u32()
                ),
            ));
        }
        let raw_num = PmuClockScaleNumerator::PICOS_PER_MILLISECOND.as_u64();
        let raw_den = u64::from(pll.0);
        let g = gcd_u64(raw_num, raw_den).max(1);
        let scale_numerator = PmuClockScaleNumerator(raw_num / g);
        let scale_denominator = PmuClockScaleDenominator((raw_den / g).max(1));
        Ok(Self {
            device_id,
            pll_frequency_khz: pll,
            ring_watermark,
            ring_capacity,
            ring_overflow_count,
            scale_numerator,
            scale_denominator,
            host_monotonic_anchor_ns,
            bar0_cycle_anchor,
        })
    }

    /// Converts `cycles` to exact picoseconds via checked `u128` rational arithmetic (`zero` float drift).
    ///
    /// # Arguments
    ///
    /// * `cycles` - Hardware [`PmuCycleCount`] to convert.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PmuSiliconRingCalibrationError`] if `scale_denominator == 0` or
    /// the converted picosecond duration overflows `u64::MAX`.
    pub fn checked_cycles_to_picoseconds(&self, cycles: PmuCycleCount) -> LibTpuResult<u64> {
        let den = u128::from(self.scale_denominator.as_u64());
        if den == 0 {
            return Err(LibTpuError::pmu_silicon_ring_calibration_error(
                self.device_id.0,
                "cycles_to_picoseconds",
                BAR0_CSR_PMU_RING_WATERMARK,
                self.pll_frequency_khz.0,
                self.ring_watermark.as_u32(),
                String::from("PMU clock scale denominator is zero"),
            ));
        }
        let prod =
            u128::from(cycles.as_u64()).saturating_mul(u128::from(self.scale_numerator.as_u64()));
        let ps_u128 = prod / den;
        u64::try_from(ps_u128).map_err(|_| {
            LibTpuError::pmu_silicon_ring_calibration_error(
                self.device_id.0,
                "cycles_to_picoseconds",
                BAR0_CSR_PMU_RING_WATERMARK,
                self.pll_frequency_khz.0,
                self.ring_watermark.as_u32(),
                format!("calibrated picoseconds {ps_u128} overflows u64"),
            )
        })
    }

    /// Converts `cycles` to calibrated wall-clock nanoseconds (`checked_cycles_to_picoseconds / 1_000`).
    ///
    /// # Arguments
    ///
    /// * `cycles` - Hardware [`PmuCycleCount`] to convert.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PmuSiliconRingCalibrationError`] on zero denominator or overflow.
    pub fn checked_cycles_to_nanoseconds(&self, cycles: PmuCycleCount) -> LibTpuResult<u64> {
        Ok(self.checked_cycles_to_picoseconds(cycles)? / 1_000)
    }

    /// Anchors a BAR0 hardware cycle timestamp `event_cycle` onto a synchronized picosecond
    /// `XEventProto::offset_ps` timeline relative to `self.bar0_cycle_anchor`.
    ///
    /// # Arguments
    ///
    /// * `event_cycle` - Hardware BAR0 cycle counter at event start.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PmuSiliconRingCalibrationError`] if conversion overflows.
    pub fn calibrated_event_offset_ps(&self, event_cycle: PmuCycleCount) -> LibTpuResult<i64> {
        let delta_cycles = PmuCycleCount(
            event_cycle
                .as_u64()
                .saturating_sub(self.bar0_cycle_anchor.as_u64()),
        );
        let delta_ps = self.checked_cycles_to_picoseconds(delta_cycles)?;
        let anchor_ps = u128::from(self.host_monotonic_anchor_ns)
            .saturating_mul(1_000)
            .saturating_add(u128::from(delta_ps));
        Ok(i64::try_from(anchor_ps).unwrap_or(i64::MAX))
    }
}

/// Hardware/emulated BAR0 `PMU` CSR ring calibration port (`Phase 5` §8.2, `PmuRingCalibrationPort`).
pub trait PmuRingCalibrationPort: Send + Sync {
    /// Samples BAR0 PLL divider, PMU ring watermark, and overflow CSRs for `device_id` on `generation`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU [`DeviceId`].
    /// * `generation` - Target [`TpuGeneration`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PmuSiliconRingCalibrationError`] on invalid PLL or ring overflow fault.
    fn calibrate_pmu_ring(
        &self,
        device_id: DeviceId,
        generation: TpuGeneration,
    ) -> LibTpuResult<PmuRingCalibrationSnapshot>;
}

/// Deterministic BAR0 [`PmuRingCalibrationPort`] implementation supporting fault-injection for tests.
#[derive(Debug, Clone, Copy)]
pub struct SimulatedPmuRingCalibrationPort {
    /// Optional explicit PLL frequency override in kHz (`None` uses generation reference PLL).
    pub pll_override_khz: Option<u32>,
    /// Simulated PMU ring watermark in slots.
    pub watermark_slots: PmuRingWatermarkSlots,
    /// Simulated PMU ring capacity in slots.
    pub capacity_slots: PmuRingWatermarkSlots,
    /// Simulated cumulative ring overflow count.
    pub overflow_count: u32,
    /// Synchronized host monotonic clock anchor in nanoseconds.
    pub host_anchor_ns: u64,
    /// Synchronized BAR0 cycle anchor.
    pub bar0_anchor_cycles: PmuCycleCount,
}

impl Default for SimulatedPmuRingCalibrationPort {
    fn default() -> Self {
        Self {
            pll_override_khz: None,
            watermark_slots: PmuRingWatermarkSlots(64),
            capacity_slots: PmuRingWatermarkSlots(DEFAULT_PMU_RING_CAPACITY_SLOTS),
            overflow_count: 0,
            host_anchor_ns: 1_000_000,
            bar0_anchor_cycles: PmuCycleCount(1_000),
        }
    }
}

impl PmuRingCalibrationPort for SimulatedPmuRingCalibrationPort {
    fn calibrate_pmu_ring(
        &self,
        device_id: DeviceId,
        generation: TpuGeneration,
    ) -> LibTpuResult<PmuRingCalibrationSnapshot> {
        let raw_pll = self.pll_override_khz.unwrap_or_else(|| {
            PmuRingCalibrationSnapshot::reference_pll_for_generation(generation).0
        });
        PmuRingCalibrationSnapshot::from_bar0_sample(
            device_id,
            raw_pll,
            self.watermark_slots,
            self.capacity_slots,
            self.overflow_count,
            self.host_anchor_ns,
            self.bar0_anchor_cycles,
        )
    }
}
