//! Gasket/VFIO `ioctl` numbers, CSR bitfield specs, and the 8-generation `GENERATED_CSR_CATALOG`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exact Gasket ioctl command for resetting the accelerator (`_IOW(0xdc, 0x00, 8)`).
pub const GASKET_IOCTL_RESET: u64 = 0x4008_dc00;

/// Exact Gasket ioctl command for binding an interrupt `eventfd` (`_IOW(0xdc, 0x01, 16)`).
pub const GASKET_IOCTL_SET_EVENTFD: u64 = 0x4010_dc01;

/// Exact Gasket ioctl command for clearing an interrupt `eventfd` (`_IOW(0xdc, 0x02, 8)`).
pub const GASKET_IOCTL_CLEAR_EVENTFD: u64 = 0x4008_dc02;

/// Exact Gasket ioctl command for querying the number of page tables (`_IOR(0xdc, 0x04, 8)`).
pub const GASKET_IOCTL_NUMBER_PAGE_TABLES: u64 = 0x8008_dc04;

/// Exact Gasket ioctl command for querying page table size (`_IOWR(0xdc, 0x05, 32)`).
pub const GASKET_IOCTL_PAGE_TABLE_SIZE: u64 = 0xc020_dc05;

/// Exact Gasket ioctl command for querying simple page table size (`_IOWR(0xdc, 0x06, 32)`).
pub const GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE: u64 = 0xc020_dc06;

/// Exact Gasket ioctl command for partitioning page tables (`_IOW(0xdc, 0x07, 32)`).
pub const GASKET_IOCTL_PARTITION_PAGE_TABLE: u64 = 0x4020_dc07;

/// Exact Gasket ioctl command for mapping host DMA buffers (`_IOW(0xdc, 0x08, 32)`).
pub const GASKET_IOCTL_MAP_BUFFER: u64 = 0x4020_dc08;

/// Exact Gasket ioctl command for unmapping host DMA buffers (`_IOW(0xdc, 0x09, 32)`).
pub const GASKET_IOCTL_UNMAP_BUFFER: u64 = 0x4020_dc09;

/// Exact Gasket ioctl command for clearing interrupt counts (`_IO(0xdc, 0x0a)`).
pub const GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS: u64 = 0x0000_dc0a;

/// Exact Cloud TPU Gasket v1.1.1 ioctl command for binding an MSI-X interrupt `eventfd` + BAR CSR (`_IOW(0xdc, 0x0b, 32)`).
pub const GASKET_IOCTL_REGISTER_INTERRUPT: u64 = 0x4020_dc0b;

/// Exact Cloud TPU Gasket v1.1.1 ioctl command for unbinding an MSI-X interrupt vector (`_IOW(0xdc, 0x0c, 8)`).
pub const GASKET_IOCTL_UNREGISTER_INTERRUPT: u64 = 0x4008_dc0c;

/// Exact Gasket ioctl command for mapping a `dma_buf` fd (`_IOW(0xdc, 0x0d, 24)`).
pub const GASKET_IOCTL_MAP_DMABUF: u64 = 0x4018_dc0d;

/// Exact VFIO ioctl command for querying the VFIO API version (`0x3b64`).
pub const VFIO_GET_API_VERSION: u64 = 0x0000_3b64;

/// Exact VFIO ioctl command for checking IOMMU extension support (`0x3b65`).
pub const VFIO_CHECK_EXTENSION: u64 = 0x0000_3b65;

/// Exact VFIO ioctl command for setting the container IOMMU mode (`0x3b66`).
pub const VFIO_SET_IOMMU: u64 = 0x0000_3b66;

/// Exact VFIO ioctl command for querying IOMMU group status (`0x3b67`).
pub const VFIO_GROUP_GET_STATUS: u64 = 0x0000_3b67;

/// Exact VFIO ioctl command for binding a group to a VFIO container (`0x3b68`).
pub const VFIO_GROUP_SET_CONTAINER: u64 = 0x0000_3b68;

/// Exact VFIO ioctl command for detaching a group from a VFIO container (`0x3b69`).
pub const VFIO_GROUP_UNSET_CONTAINER: u64 = 0x0000_3b69;

/// Exact VFIO ioctl command for opening a device fd from a group (`0x3b6a`).
pub const VFIO_GROUP_GET_DEVICE_FD: u64 = 0x0000_3b6a;

/// Linux `VFIO_TYPE1_IOMMU` extension identifier (`1`).
pub const VFIO_TYPE1_IOMMU: usize = 1;

/// Linux `VFIO_TYPE1v2_IOMMU` extension identifier (`3`).
#[allow(non_upper_case_globals)]
pub const VFIO_TYPE1v2_IOMMU: usize = 3;

/// `VFIO_GROUP_GET_STATUS` flag indicating all devices in the IOMMU group are bound to VFIO (`1 << 0`).
pub const VFIO_GROUP_FLAGS_VIABLE: u32 = 1_u32 << 0;

/// `VFIO_GROUP_GET_STATUS` flag indicating the group is attached to a VFIO container (`1 << 1`).
pub const VFIO_GROUP_FLAGS_CONTAINER_SET: u32 = 1_u32 << 1;

/// `VFIO_DEVICE_GET_INFO` flag indicating `VFIO_DEVICE_RESET` is supported (`1 << 0`).
pub const VFIO_DEVICE_FLAGS_RESET: u32 = 1_u32 << 0;

/// `VFIO_DEVICE_GET_INFO` flag indicating a `PCIe` endpoint (`1 << 1`).
pub const VFIO_DEVICE_FLAGS_PCI: u32 = 1_u32 << 1;

/// `VFIO_DEVICE_GET_REGION_INFO` flag indicating region supports `pread` (`1 << 0`).
pub const VFIO_REGION_INFO_FLAG_READ: u32 = 1_u32 << 0;

/// `VFIO_DEVICE_GET_REGION_INFO` flag indicating region supports `pwrite` (`1 << 1`).
pub const VFIO_REGION_INFO_FLAG_WRITE: u32 = 1_u32 << 1;

/// `VFIO_DEVICE_GET_REGION_INFO` flag indicating region supports `mmap` (`1 << 2`).
pub const VFIO_REGION_INFO_FLAG_MMAP: u32 = 1_u32 << 2;

/// `VFIO_PCI_MSIX_IRQ_INDEX` interrupt index (`2`).
pub const VFIO_PCI_MSIX_IRQ_INDEX: u32 = 2;

/// `VFIO_DEVICE_SET_IRQS` flag passing no data payload (`1 << 0`).
pub const VFIO_IRQ_SET_DATA_NONE: u32 = 1_u32 << 0;

/// `VFIO_DEVICE_SET_IRQS` flag passing an `eventfd` array (`1 << 2`).
pub const VFIO_IRQ_SET_DATA_EVENTFD: u32 = 1_u32 << 2;

/// `VFIO_DEVICE_SET_IRQS` flag configuring interrupt trigger action (`1 << 5`).
pub const VFIO_IRQ_SET_ACTION_TRIGGER: u32 = 1_u32 << 5;

/// Standard `PCIe` Configuration Space byte offset of the 16-bit `PCI_COMMAND` register (`0x04`).
pub const PCI_CONFIG_COMMAND_OFFSET: u64 = 0x04;

/// Exact VFIO ioctl command for querying device region/IRQ counts (`0x3b6b`).
pub const VFIO_DEVICE_GET_INFO: u64 = 0x0000_3b6b;

/// Exact VFIO ioctl command for querying a `PCIe` BAR region descriptor (`0x3b6c`).
pub const VFIO_DEVICE_GET_REGION_INFO: u64 = 0x0000_3b6c;

/// Exact VFIO ioctl command for querying interrupt vector metadata (`0x3b6d`).
pub const VFIO_DEVICE_GET_IRQ_INFO: u64 = 0x0000_3b6d;

/// Exact VFIO ioctl command for configuring MSI-X interrupt signaling (`0x3b6e`).
pub const VFIO_DEVICE_SET_IRQS_IOCTL: u64 = 0x0000_3b6e;

/// Alias for [`VFIO_DEVICE_SET_IRQS_IOCTL`] (`0x3b6e`).
pub const VFIO_DEVICE_SET_IRQS: u64 = VFIO_DEVICE_SET_IRQS_IOCTL;

/// Exact VFIO ioctl command for resetting a `PCIe` function (`0x3b6f`).
pub const VFIO_DEVICE_RESET: u64 = 0x0000_3b6f;

/// Exact VFIO ioctl command for mapping DMA pages (`0x3b71`).
pub const VFIO_IOMMU_MAP_DMA_IOCTL: u64 = 0x0000_3b71;

/// Alias for [`VFIO_IOMMU_MAP_DMA_IOCTL`] (`0x3b71`).
pub const VFIO_IOMMU_MAP_DMA: u64 = VFIO_IOMMU_MAP_DMA_IOCTL;

/// Exact VFIO ioctl command for unmapping DMA pages (`0x3b72`).
pub const VFIO_IOMMU_UNMAP_DMA_IOCTL: u64 = 0x0000_3b72;

/// Alias for [`VFIO_IOMMU_UNMAP_DMA_IOCTL`] (`0x3b72`).
pub const VFIO_IOMMU_UNMAP_DMA: u64 = VFIO_IOMMU_UNMAP_DMA_IOCTL;

/// Exact Linux `>= 6.2` VFIO ioctl command for querying/exporting device features (`_IO(0x3b, 117) = 0x3b75`).
pub const VFIO_DEVICE_FEATURE_IOCTL: u64 = 0x0000_3b75;

/// `VFIO_DEVICE_FEATURE` flag requesting feature retrieval/export (`VFIO_DEVICE_FEATURE_GET = 1 << 16`).
pub const VFIO_DEVICE_FEATURE_GET: u32 = 1_u32 << 16;

/// `VFIO_DEVICE_FEATURE` flag requesting feature mutation (`VFIO_DEVICE_FEATURE_SET = 1 << 17`).
pub const VFIO_DEVICE_FEATURE_SET: u32 = 1_u32 << 17;

/// `VFIO_DEVICE_FEATURE` flag probing feature availability (`VFIO_DEVICE_FEATURE_PROBE = 1 << 18`).
pub const VFIO_DEVICE_FEATURE_PROBE: u32 = 1_u32 << 18;

/// `VFIO_DEVICE_FEATURE` code exporting a `PCIe` BAR sub-range as a zero-copy `dma-buf` FD (`VFIO_DEVICE_FEATURE_DMA_BUF = 10`).
pub const VFIO_DEVICE_FEATURE_DMA_BUF: u32 = 0x000A;

/// `PCIe` Extended Capability ID for Access Control Services (`PCI_EXT_CAP_ID_ACS = 0x000D`).
pub const PCI_EXT_CAP_ID_ACS: u16 = 0x000D;

/// `PCIe` ACS Control register bit forcing P2P Request Redirect (`PCI_ACS_CTRL_REQ_REDIRECT = 1 << 2`).
pub const PCI_ACS_CTRL_REQ_REDIRECT: u16 = 1_u16 << 2;

/// `PCIe` ACS Control register bit forcing P2P Upstream Forwarding (`PCI_ACS_CTRL_UPSTREAM_FWD = 1 << 3`).
pub const PCI_ACS_CTRL_UPSTREAM_FWD: u16 = 1_u16 << 3;

/// Hardware CSR access permission classification from `asic_sw.tools.RegisterTranslatorData`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CsrAccessPermission {
    /// Read-Only hardware status/telemetry register (`RO`).
    ReadOnly,
    /// Read-Write hardware control/configuration register (`RW`).
    ReadWrite,
    /// Write-Only hardware doorbell/command register (`WO`).
    WriteOnly,
    /// Write-1-to-Clear sticky interrupt or fault register (`W1C`).
    WriteOneToClear,
}

impl CsrAccessPermission {
    /// Parses a symbolic access permission code (`"RO"`, `"RW"`, `"WO"`, `"W1C"`) into a [`CsrAccessPermission`].
    ///
    /// # Arguments
    ///
    /// * `code` - Access string from `csr_register_map.json`.
    #[must_use]
    pub fn from_str_code(code: &str) -> Self {
        match code {
            "RO" => Self::ReadOnly,
            "WO" => Self::WriteOnly,
            "W1C" => Self::WriteOneToClear,
            _ => Self::ReadWrite,
        }
    }
}

/// Architectural CSR bitfield specification (`CsrBitfieldSpec`) within a 64-bit `DeepSea` CSR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsrBitfieldSpec {
    /// Symbolic bitfield name (e.g., `"RUN_STATUS"`, `"PC"`, `"VWAIT_STATE"`).
    pub name: &'static str,
    /// Least-significant bit index (`0..63`).
    pub lsb: u8,
    /// Most-significant bit index (`lsb..63`).
    pub msb: u8,
    /// Hardware access permission for this bitfield.
    pub access: CsrAccessPermission,
}

impl CsrBitfieldSpec {
    /// Extracts this bitfield's unsigned value from a 64-bit register `reg_value`.
    ///
    /// # Arguments
    ///
    /// * `reg_value` - Raw 64-bit CSR value.
    #[must_use]
    pub const fn unpack(self, reg_value: u64) -> u64 {
        let width = self.msb.saturating_sub(self.lsb).saturating_add(1);
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1_u64 << width).wrapping_sub(1)
        };
        (reg_value >> self.lsb) & mask
    }

    /// Inserts `field_value` into `reg_value` at `[lsb..=msb]` and returns the updated 64-bit word.
    ///
    /// # Arguments
    ///
    /// * `reg_value` - Existing 64-bit CSR value.
    /// * `field_value` - Bitfield value to pack into `[lsb..=msb]`.
    #[must_use]
    pub const fn pack(self, reg_value: u64, field_value: u64) -> u64 {
        let width = self.msb.saturating_sub(self.lsb).saturating_add(1);
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1_u64 << width).wrapping_sub(1)
        };
        let shifted_mask = mask << self.lsb;
        (reg_value & !shifted_mask) | ((field_value & mask) << self.lsb)
    }
}

pub use libtpu_proto::{EMBEDDED_CSR_REGISTER_MAP_BROTLI, embedded_csr_register_map_json};

/// Parsed entry from the global `csr_register_map.json` catalog (`CsrCatalogEntry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsrCatalogEntry {
    /// Cloud TPU hardware generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Full hierarchical register name from `*_pf_csrs.br` or `.lrodata` (e.g., `"pxc_tc_0_tcs_core_state.PC"`).
    pub full_path: &'static str,
    /// `PCIe` BAR aperture index (`0` = BAR0 VF/Gasket aperture, `2` = BAR2 `DeepSea` CSR aperture).
    pub bar_index: u8,
    /// Physical BAR MMIO byte offset (`CsrAddress`).
    pub byte_offset: u64,
    /// Register width in bits (`32` or `64`).
    pub width_bits: u32,
    /// Hardware power-on reset value (`u64`).
    pub reset_value: u64,
    /// Hardware access permission (`RO`, `RW`, `WO`, `W1C`).
    pub access: CsrAccessPermission,
}

impl CsrCatalogEntry {
    /// Converts this [`CsrCatalogEntry`] into a [`CsrRegisterDescriptor`] with architectural bitfields
    /// selected from the register's leaf name and access mode.
    #[must_use]
    pub fn to_descriptor(self) -> CsrRegisterDescriptor {
        let bitfields = ChipRegisterMap::bitfields_for_register_path(self.full_path, self.access);
        CsrRegisterDescriptor {
            full_path: self.full_path,
            byte_offset: self.byte_offset,
            access: self.access,
            reset_value: self.reset_value,
            bitfields,
        }
    }
}

libtpu_proto::define_generated_csr_catalog!();

/// Returns the pre-compiled static slice of [`CsrCatalogEntry`] records with interned register names covering all 8 Cloud TPU generations (`V2`, `V3`, `V4`, `V4Lite`,
///
/// `V5e`, `V5p`, `V6e`, `V7x`).
#[must_use]
pub const fn global_csr_register_catalog() -> &'static [CsrCatalogEntry] {
    GENERATED_CSR_CATALOG
}

/// Complete `asic_sw.tools.RegisterTranslatorData` register node descriptor (`CsrRegisterDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsrRegisterDescriptor {
    /// Hierarchical path in `RegisterTranslatorData` (e.g., `"tc_0.tcs_core_state.RUN_STATUS"`).
    pub full_path: &'static str,
    /// Physical BAR0 MMIO byte offset (`CsrAddress`).
    pub byte_offset: u64,
    /// Register access permission (`RO`, `RW`, `WO`, `W1C`).
    pub access: CsrAccessPermission,
    /// Reset default value (`0` for status registers).
    pub reset_value: u64,
    /// Architectural bitfields packed inside this 64-bit register.
    pub bitfields: &'static [CsrBitfieldSpec],
}

impl CsrRegisterDescriptor {
    /// Applies a 64-bit software write `write_val` to `current_val` respecting `self.access`
    /// (`ReadOnly`, `ReadWrite`, `WriteOnly`, `WriteOneToClear`).
    ///
    /// # Arguments
    ///
    /// * `current_val` - Current 64-bit CSR value before the write.
    /// * `write_val` - 64-bit value written by the host driver.
    #[must_use]
    pub const fn apply_write_value(&self, current_val: u64, write_val: u64) -> u64 {
        match self.access {
            CsrAccessPermission::ReadOnly => current_val,
            CsrAccessPermission::ReadWrite | CsrAccessPermission::WriteOnly => write_val,
            CsrAccessPermission::WriteOneToClear => current_val & !write_val,
        }
    }

    /// Unpacks the bitfield named `bitfield_name` from `reg_value`, if present.
    ///
    /// # Arguments
    ///
    /// * `reg_value` - Raw 64-bit CSR value.
    /// * `bitfield_name` - Symbolic bitfield name (`"STATE"`, `"FAULT_CODE"`, `"VALUE"`).
    #[must_use]
    pub fn unpack_bitfield(&self, reg_value: u64, bitfield_name: &str) -> Option<u64> {
        self.bitfields
            .iter()
            .find(|bf| bf.name == bitfield_name)
            .map(|bf| bf.unpack(reg_value))
    }

    /// Packs `field_value` into the bitfield named `bitfield_name` within `reg_value`, if present.
    ///
    /// # Arguments
    ///
    /// * `reg_value` - Existing 64-bit CSR value.
    /// * `bitfield_name` - Symbolic bitfield name (`"STATE"`, `"FAULT_CODE"`, `"VALUE"`).
    /// * `field_value` - New bitfield value to pack.
    #[must_use]
    pub fn pack_bitfield(
        &self,
        reg_value: u64,
        bitfield_name: &str,
        field_value: u64,
    ) -> Option<u64> {
        self.bitfields
            .iter()
            .find(|bf| bf.name == bitfield_name)
            .map(|bf| bf.pack(reg_value, field_value))
    }
}
