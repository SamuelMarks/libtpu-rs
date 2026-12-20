//! Strongly-typed memory addresses, byte sizes, alignments, and `PCIe` / kernel driver primitives.
//!
//! Provides type-safe representations for HBM, VMEM, SMEM, CMEM, IMEM, SPMEM, IOVA, and BAR MMIO
//! addresses, byte/granule/alignment sizes, `PCIe` Bus:Device.Function slots, and Linux VFIO/Gasket
//! file descriptors and `ioctl` commands.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Add, Display, From, Into, Sub};

/// Macro implementing checked addition and subtraction returning [`LibTpuResult`] for unsigned/signed newtypes.
macro_rules! impl_checked_newtype_arith {
    ($($ty:ident),+ $(,)?) => {
        $(
            impl $ty {
                /// Checked addition returning [`LibTpuError::NumericOverflow`] on overflow.
                ///
                /// # Arguments
                ///
                /// * `rhs` - Right-hand operand to add.
                ///
                /// # Errors
                ///
                /// Returns [`LibTpuError::NumericOverflow`] if `self.0 + rhs.0` overflows.
                pub const fn checked_add(self, rhs: Self) -> LibTpuResult<Self> {
                    match self.0.checked_add(rhs.0) {
                        Some(v) => Ok(Self(v)),
                        None => Err(LibTpuError::NumericOverflow {
                            context: stringify!($ty),
                        }),
                    }
                }

                /// Checked subtraction returning [`LibTpuError::NumericOverflow`] on underflow.
                ///
                /// # Arguments
                ///
                /// * `rhs` - Right-hand operand to subtract.
                ///
                /// # Errors
                ///
                /// Returns [`LibTpuError::NumericOverflow`] if `self.0 - rhs.0` underflows.
                pub const fn checked_sub(self, rhs: Self) -> LibTpuResult<Self> {
                    match self.0.checked_sub(rhs.0) {
                        Some(v) => Ok(Self(v)),
                        None => Err(LibTpuError::NumericOverflow {
                            context: stringify!($ty),
                        }),
                    }
                }
            }
        )+
    };
}

/// On-device HBM or VMEM virtual memory address (`DeviceAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct DeviceAddress(pub u64);

/// Host virtual memory address (`HostVirtualAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct HostVirtualAddress(pub u64);

/// IOMMU I/O Virtual Address used in VFIO/Gasket page tables (`IovaAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct IovaAddress(pub u64);

/// On-chip Vector Memory (VMEM) byte offset (`VmemAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct VmemAddress(pub u32);

impl VmemAddress {
    /// Aligns `offset` upward to a 256-byte TPU VMEM granule boundary and validates that it fits within `capacity`.
    ///
    /// # Arguments
    ///
    /// * `offset` - Requested VMEM byte offset.
    /// * `capacity` - Total VMEM capacity in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OutOfDeviceMemory`] if the aligned offset exceeds `capacity`.
    pub const fn new_aligned(offset: u64, capacity: u64) -> LibTpuResult<Self> {
        let aligned = (offset.saturating_add(255)) & !255;
        if aligned > capacity {
            #[allow(clippy::cast_possible_truncation)]
            return Err(LibTpuError::OutOfDeviceMemory {
                requested: aligned as usize,
                available: capacity as usize,
                memory_kind: "vmem",
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        Ok(Self(aligned as u32))
    }
}

/// On-chip Scalar Memory (SMEM) byte offset (`SmemAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct SmemAddress(pub u32);

/// On-chip Collective Memory (CMEM) byte offset (`CmemAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct CmemAddress(pub u32);

/// On-chip Instruction Memory (IMEM) byte offset (`ImemAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct ImemAddress(pub u32);

/// On-chip `SparseCore` Scratchpad Memory (SPMEM) byte offset (`SpmemAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct SpmemAddress(pub u32);

/// On-chip Vector Memory (VMEM) 32-bit word offset (`VmOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct VmOffset(pub u32);

/// On-chip Scalar Memory (SMEM) 32-bit word offset (`SmOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct SmOffset(pub u32);

/// `TensorCore` VLIW instruction bundle Program Counter (`BundlePc`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct BundlePc(pub u32);

/// Zero-based index of a 64-byte VLIW bundle in Instruction Memory (`ImemBundleIndex`).
pub type ImemBundleIndex = BundlePc;

/// Type alias for [`BundlePc`] representing a 64-byte bundle program counter index (`ImemBundlePc`).
pub type ImemBundlePc = BundlePc;

/// 64-bit Vector Memory (`VMEM`) byte offset (`VmemByteOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct VmemByteOffset(pub u64);

impl VmemByteOffset {
    /// Aligns `offset` upward to a 256-byte TPU VMEM granule boundary and validates that it fits within `capacity`.
    ///
    /// # Arguments
    ///
    /// * `offset` - Requested VMEM byte offset.
    /// * `capacity` - Total VMEM capacity in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OutOfDeviceMemory`] if the aligned offset exceeds `capacity`.
    pub const fn new_aligned(offset: u64, capacity: u64) -> LibTpuResult<Self> {
        let aligned = (offset.saturating_add(255)) & !255;
        if aligned > capacity {
            #[allow(clippy::cast_possible_truncation)]
            return Err(LibTpuError::OutOfDeviceMemory {
                requested: aligned as usize,
                available: capacity as usize,
                memory_kind: "vmem",
            });
        }
        Ok(Self(aligned))
    }
}

/// 64-bit Scalar Memory (`SMEM`) byte offset (`SmemByteOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct SmemByteOffset(pub u64);

/// 64-bit Collective Memory (`CMEM`) byte offset (`CmemByteOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct CmemByteOffset(pub u64);

/// Type alias for [`DeviceAddress`] representing an HBM byte offset (`HbmByteOffset`).
pub type HbmByteOffset = DeviceAddress;

/// 8-bit or 16-bit sublane execution mask (`SublaneMask`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#04x}")]
pub struct SublaneMask(pub u8);

/// Scalar or vector element bit width (`BitWidth`, e.g., `2`, `4`, `8`, `16`, `32`, `64`, `128`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}b")]
pub struct BitWidth(pub u16);

/// Hardware matrix/vector sublane count (`SublaneCount`, typically `8` or `16`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct SublaneCount(pub u16);

/// Hardware matrix/vector lane count (`LaneCount`, typically `128` or `256`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct LaneCount(pub u16);

/// Physical or BAR-relative Control and Status Register byte offset (`CsrAddress`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct CsrAddress(pub u64);

/// `PCIe` Base Address Register (BAR) MMIO byte offset (`MmioOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#x}")]
pub struct MmioOffset(pub u64);

/// Type alias for [`DeviceAddress`] representing an HBM byte offset (`HbmOffset`).
pub type HbmOffset = DeviceAddress;

/// Type alias for [`DeviceAddress`] representing an on-device HBM virtual address (`HbmAddress`).
pub type HbmAddress = DeviceAddress;

/// Type alias for [`IovaAddress`] representing an IOMMU IOVA address (`IovaAddr`).
pub type IovaAddr = IovaAddress;

/// Type alias for [`VmemAddress`] representing a VMEM byte offset (`VmemOffset`).
pub type VmemOffset = VmemAddress;

/// Type alias for [`SmemAddress`] representing an SMEM byte offset (`SmemOffset`).
pub type SmemOffset = SmemAddress;

/// Type alias for [`CmemAddress`] representing a CMEM byte offset (`CmemOffset`).
pub type CmemOffset = CmemAddress;

/// Type alias for [`SpmemAddress`] representing a `SparseCore` scratchpad memory offset (`SpMemAddress`).
pub type SpMemAddress = SpmemAddress;

/// Type alias for [`BundlePc`] representing an Instruction Memory program counter (`ImemPc`).
pub type ImemPc = BundlePc;

/// Type alias for [`MmioOffset`] representing a `PCIe` BAR byte offset (`BarOffset`).
pub type BarOffset = MmioOffset;

/// Size in bytes (`ByteSize`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct ByteSize(pub usize);

/// DMA transfer granule size in bytes (`GranuleSize`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct GranuleSize(pub usize);

/// Memory alignment boundary in bytes (`AlignmentBytes`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct AlignmentBytes(pub usize);

/// Type alias for [`AlignmentBytes`] (`Alignment`).
pub type Alignment = AlignmentBytes;

/// Size of a tensor dimension (`DimensionSize`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct DimensionSize(pub i64);

/// Zero-based tensor dimension axis index (`DimensionIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct DimensionIndex(pub usize);

/// Validates C ABI structure byte size (`StructSize`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct StructSize(pub usize);

/// `PCIe` Bus:Device.Function address (`BdfAddress`, e.g., `0000:00:04.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display)]
#[display("{domain:04x}:{bus:02x}:{device:02x}.{function}")]
pub struct BdfAddress {
    /// 16-bit PCI domain number (`0x0000`..`0xffff`).
    pub domain: u16,
    /// 8-bit PCI bus number (`0x00`..`0xff`).
    pub bus: u8,
    /// 5-bit PCI device slot number (`0x00`..`0x1f`).
    pub device: u8,
    /// 3-bit PCI function number (`0`..`7`).
    pub function: u8,
}

impl BdfAddress {
    /// Constructs a new [`BdfAddress`] from domain, bus, device, and function numbers.
    ///
    /// # Arguments
    ///
    /// * `domain` - 16-bit PCI domain number.
    /// * `bus` - 8-bit PCI bus number.
    /// * `device` - 5-bit PCI device slot number.
    /// * `function` - 3-bit PCI function number.
    #[must_use]
    pub const fn new(domain: u16, bus: u8, device: u8, function: u8) -> Self {
        Self {
            domain,
            bus,
            device,
            function,
        }
    }

    /// Parses a `sysfs` BDF string such as `"0000:00:04.0"` (or Windows-safe `"0000-00-04.0"`)
    /// into a [`BdfAddress`].
    ///
    /// # Arguments
    ///
    /// * `raw` - BDF slot string in `DDDD:BB:DD.F` or `DDDD-BB-DD.F` format.
    #[must_use]
    pub fn parse_bdf(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let (domain_str, rest) = trimmed.split_once([':', '-'])?;
        let (bus_str, dev_fn_str) = rest.split_once([':', '-'])?;
        let (dev_str, fn_str) = dev_fn_str.split_once('.')?;
        let domain = u16::from_str_radix(domain_str, 16).ok()?;
        let bus = u8::from_str_radix(bus_str, 16).ok()?;
        let device = u8::from_str_radix(dev_str, 16).ok()?;
        let function = u8::from_str_radix(fn_str, 16).ok()?;
        Some(Self::new(domain, bus, device, function))
    }
}

/// Type alias for [`BdfAddress`] (`PciBdfSlot`).
pub type PciBdfSlot = BdfAddress;

/// Type alias for [`BdfAddress`] (`PciBdfAddress`).
pub type PciBdfAddress = BdfAddress;

/// Packed 32-bit `PCIe` `(domain:16 | bus:8 | device:5 | function:3)` identifier (`PcieDomainBusDevFn`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into, Add, Sub)]
pub struct PcieDomainBusDevFn(pub u32);

impl PcieDomainBusDevFn {
    /// Packs `domain`, `bus`, `device` (`0..=31`), and `function` (`0..=7`) into a 32-bit [`PcieDomainBusDevFn`].
    ///
    /// # Arguments
    ///
    /// * `domain` - 16-bit PCI domain number.
    /// * `bus` - 8-bit PCI bus number.
    /// * `device` - 5-bit PCI device slot (`0..=31`).
    /// * `function` - 3-bit PCI function (`0..=7`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `device > 31` or `function > 7`.
    pub const fn new_checked(domain: u16, bus: u8, device: u8, function: u8) -> LibTpuResult<Self> {
        if device > 31 || function > 7 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "PcieDomainBusDevFn",
                reason: String::new(),
            });
        }
        let packed = ((domain as u32) << 16)
            | ((bus as u32) << 8)
            | (((device & 0x1F) as u32) << 3)
            | ((function & 0x07) as u32);
        Ok(Self(packed))
    }

    /// Parses a `sysfs` `"DDDD:BB:DD.F"` string into a [`PcieDomainBusDevFn`].
    ///
    /// # Arguments
    ///
    /// * `raw` - `sysfs` BDF address string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `raw` is malformed or out of range.
    pub fn parse_bdf(raw: &str) -> LibTpuResult<Self> {
        let bdf = BdfAddress::parse_bdf(raw).ok_or_else(|| LibTpuError::InvalidArgument {
            parameter: "PcieDomainBusDevFn",
            reason: format!("Invalid PCIe BDF '{raw}'"),
        })?;
        Self::new_checked(bdf.domain, bdf.bus, bdf.device, bdf.function)
    }

    /// Returns the 16-bit PCI domain number.
    #[must_use]
    pub const fn domain(self) -> u16 {
        (self.0 >> 16) as u16
    }

    /// Returns the 8-bit PCI bus number.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn bus(self) -> u8 {
        ((self.0 >> 8) & 0xFF) as u8
    }

    /// Returns the 5-bit PCI device slot (`0..=31`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn device(self) -> u8 {
        ((self.0 >> 3) & 0x1F) as u8
    }

    /// Returns the 3-bit PCI function (`0..=7`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub const fn function(self) -> u8 {
        (self.0 & 0x07) as u8
    }
}

impl std::fmt::Display for PcieDomainBusDevFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{}",
            self.domain(),
            self.bus(),
            self.device(),
            self.function()
        )
    }
}

/// `PCIe` configuration space Revision ID (`PciRevisionId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#04x}")]
pub struct PciRevisionId(pub u8);

/// `PCIe` Base Address Register index (`BarIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct BarIndex(pub u32);

/// Hardware Gasket IOMMU page table index (`PageTableIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct PageTableIndex(pub u32);

/// Hardware MSI-X interrupt vector index (`InterruptVector`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct InterruptVector(pub u32);

/// POSIX file descriptor for `/dev/accel*` or `/dev/vfio/*` (`FileDescriptor`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct FileDescriptor(pub i32);

/// Linux `eventfd` interrupt notification descriptor (`EventFdHandle`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct EventFdHandle(pub i32);

/// Linux `dma_buf` file descriptor for zero-copy HBM/PCIe peer-to-peer DMA (`DmaBufFd`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct DmaBufFd(pub i32);

impl DmaBufFd {
    /// Validates a non-negative Linux `dma-buf` file descriptor.
    ///
    /// # Arguments
    ///
    /// * `fd` - Candidate raw POSIX file descriptor (`>= 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `fd < 0`.
    pub fn new_valid(fd: i32) -> LibTpuResult<Self> {
        if fd < 0 {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                0,
                fd,
                0,
                0,
                "InvalidDmaBufFd",
                Some(9),
                format!("dma-buf file descriptor must be >= 0 (got {fd})"),
            ));
        }
        Ok(Self(fd))
    }

    /// Returns the underlying raw POSIX `dma-buf` file descriptor.
    #[must_use]
    pub const fn as_raw_fd(self) -> i32 {
        self.0
    }
}

/// Kernel `ioctl` request command code (`IoctlCommand`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#x}")]
pub struct IoctlCommand(pub u64);

/// `PCIe` Vendor ID (`PciVendorId`, `0x1ae0` for Google LLC).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#06x}")]
pub struct PciVendorId(pub u16);

/// Type alias for [`PciVendorId`] (`PcieVendorId`).
pub type PcieVendorId = PciVendorId;

/// `PCIe` Device ID (`PciDeviceId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#06x}")]
pub struct PciDeviceId(pub u16);

/// Type alias for [`PciDeviceId`] (`PcieDeviceId`).
pub type PcieDeviceId = PciDeviceId;

/// Linux VFIO IOMMU group identifier (`IommuGroupId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}")]
pub struct IommuGroupId(pub u32);

/// Validated filesystem path from `PJRT_TPU_LIBRARY_PATH` (`0.0.54` `DlopenExternalPjrtApi`)
/// with self-recursive loop-guard comparison (`ExternalPjrtLibraryPath`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExternalPjrtLibraryPath(std::path::PathBuf);

impl std::fmt::Display for ExternalPjrtLibraryPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.display())
    }
}

impl ExternalPjrtLibraryPath {
    /// Constructs a validated [`ExternalPjrtLibraryPath`] when `raw` is non-empty after trimming.
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw `PJRT_TPU_LIBRARY_PATH` environment variable value.
    #[must_use]
    pub fn from_env_value(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(Self(std::path::PathBuf::from(trimmed)))
        }
    }

    /// Returns the underlying filesystem [`std::path::Path`].
    #[must_use]
    pub fn as_path(&self) -> &std::path::Path {
        &self.0
    }

    /// Pure identity predicate comparing optional `(device_id, inode)` tuples and canonical/raw paths.
    ///
    /// # Arguments
    ///
    /// * `ext_id` - Optional `(st_dev, st_ino)` identity of the external PJRT shared library.
    /// * `self_id` - Optional `(st_dev, st_ino)` identity of `libtpu-rs` itself.
    /// * `ext_canon` - Normalized or canonicalized external library path.
    /// * `self_canon` - Normalized or canonicalized `libtpu-rs` library path.
    #[must_use]
    pub fn same_file_identity(
        ext_id: Option<(u64, u64)>,
        self_id: Option<(u64, u64)>,
        ext_canon: &std::path::Path,
        self_canon: &std::path::Path,
    ) -> bool {
        if let (Some(a), Some(b)) = (ext_id, self_id) {
            return a == b;
        }
        ext_canon == self_canon
    }

    /// Checks whether this external PJRT path resolves to the exact same file on disk as `self_library_path`,
    /// preventing recursive `dlopen` loops when `PJRT_TPU_LIBRARY_PATH` points back to `libtpu-rs`.
    ///
    /// # Arguments
    ///
    /// * `self_library_path` - Filesystem path of the currently executing `libtpu-rs` shared object.
    #[must_use]
    pub fn points_to_same_file(&self, self_library_path: &std::path::Path) -> bool {
        let ext_canon = std::fs::canonicalize(&self.0).unwrap_or_else(|_| self.0.clone());
        let self_canon = std::fs::canonicalize(self_library_path)
            .unwrap_or_else(|_| self_library_path.to_path_buf());
        #[cfg(unix)]
        let (ext_id, self_id) = {
            use std::os::unix::fs::MetadataExt as _;
            let a = std::fs::metadata(&ext_canon)
                .ok()
                .map(|m| (m.dev(), m.ino()));
            let b = std::fs::metadata(&self_canon)
                .ok()
                .map(|m| (m.dev(), m.ino()));
            (a, b)
        };
        #[cfg(not(unix))]
        let (ext_id, self_id): (Option<(u64, u64)>, Option<(u64, u64)>) = (None, None);
        Self::same_file_identity(ext_id, self_id, &ext_canon, &self_canon)
    }
}

/// Minimum parallel H2D staging stripe size in bytes (`4 KiB` base page).
pub const MIN_STAGING_STRIPE_BYTES: usize = 4 * 1024;

/// Host virtual-memory page granularity classification for hugepage H2D staging (`HugepageSizeKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Display)]
pub enum HugepageSizeKind {
    /// Standard `4 KiB` base OS virtual-memory page (`Standard4KiB`).
    #[default]
    #[display("4KiB")]
    Standard4KiB = 0,
    /// Transparent `2 MiB` hugepage (`madvise(MADV_HUGEPAGE)`) (`Transparent2MiB`).
    #[display("thp_2MiB")]
    Transparent2MiB = 1,
    /// Explicit `MAP_HUGETLB` `2 MiB` hugepage (`Explicit2MiB`).
    #[display("hugetlb_2MiB")]
    Explicit2MiB = 2,
    /// Explicit `MAP_HUGETLB` `1 GiB` hugepage (`Explicit1GiB`).
    #[display("hugetlb_1GiB")]
    Explicit1GiB = 3,
}

impl HugepageSizeKind {
    /// Converts a raw 8-bit discriminant into [`HugepageSizeKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw hugepage discriminant (`0..=3`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Standard4KiB,
            1 => Self::Transparent2MiB,
            2 => Self::Explicit2MiB,
            _ => Self::Explicit1GiB,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`HugepageSizeKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Returns the physical page byte size corresponding to `self`.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Standard4KiB => 4 * 1024,
            Self::Transparent2MiB | Self::Explicit2MiB => 2 * 1024 * 1024,
            Self::Explicit1GiB => 1024 * 1024 * 1024,
        }
    }
}

/// Strongly-typed `4 KiB`-aligned parallel H2D transfer stripe length in bytes (`StagingStripeBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0}B")]
pub struct StagingStripeBytes(pub usize);

impl StagingStripeBytes {
    /// Constructs a validated `4 KiB`-aligned [`StagingStripeBytes`] `>= MIN_STAGING_STRIPE_BYTES`.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Per-channel H2D stripe chunk byte size (`>= 4096`, multiple of `4096`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bytes < MIN_STAGING_STRIPE_BYTES` or not `4096`-byte aligned.
    pub fn new(bytes: usize) -> LibTpuResult<Self> {
        if bytes < MIN_STAGING_STRIPE_BYTES || (bytes % MIN_STAGING_STRIPE_BYTES) != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "staging_stripe_bytes",
                reason: format!(
                    "H2D staging stripe {bytes} B must be a positive multiple of {MIN_STAGING_STRIPE_BYTES}"
                ),
            });
        }
        Ok(Self(bytes))
    }

    /// Returns the stripe byte size as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

/// Host-to-device (`PJRT_Client_BufferFromHostBuffer`) pinning and staging execution mode (`HostBufferPinMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum HostBufferPinMode {
    /// Caller buffer borrowed directly without host-to-host duplication (`ZeroCopyBorrowed`).
    #[display("zero_copy_borrowed")]
    ZeroCopyBorrowed = 0,
    /// Multi-channel `2 MiB` hugepage-backed parallel striped staging (`ParallelHugepagePinned`).
    #[default]
    #[display("parallel_hugepage_pinned")]
    ParallelHugepagePinned = 1,
    /// Small/medium bounce-slab copy into inline or pooled storage (`BounceSlabStaged`).
    #[display("bounce_slab_staged")]
    BounceSlabStaged = 2,
}

impl HostBufferPinMode {
    /// Converts a raw 8-bit discriminant into [`HostBufferPinMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw pin-mode discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::ZeroCopyBorrowed,
            1 => Self::ParallelHugepagePinned,
            _ => Self::BounceSlabStaged,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`HostBufferPinMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// `2 MiB` hugepage alignment boundary used for pinned BAR2 DMA windows (`BAR2_HUGEPAGE_ALIGNMENT_BYTES`).
pub const BAR2_HUGEPAGE_ALIGNMENT_BYTES: u64 = 2 * 1024 * 1024;

/// Physical or IOMMU-mapped `BAR2` hugepage-pinned aperture byte offset (`Bar2PinnedApertureOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0:#014x}")]
pub struct Bar2PinnedApertureOffset(pub u64);

impl Bar2PinnedApertureOffset {
    /// Returns `true` if this BAR2 aperture offset is aligned to a `2 MiB` hugepage boundary.
    #[must_use]
    pub const fn is_hugepage_aligned(self) -> bool {
        (self.0 & (BAR2_HUGEPAGE_ALIGNMENT_BYTES - 1)) == 0
    }

    /// Returns the raw 64-bit byte offset inside the BAR2 aperture.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

bitflags::bitflags! {
    /// Strongly-typed `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` protection and P2P flags (`VfioDmaMapFlags`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct VfioDmaMapFlags: u32 {
        /// Device read access to pinned host/BAR2 memory (`VFIO_DMA_MAP_FLAG_READ = 1 << 0`).
        const READ = 1 << 0;
        /// Device write access to pinned host/BAR2 memory (`VFIO_DMA_MAP_FLAG_WRITE = 1 << 1`).
        const WRITE = 1 << 1;
        /// Peer-to-peer PCIe BAR2 aperture mapping (`1 << 2`).
        const P2P_BAR_PEER = 1 << 2;
        /// Bidirectional read/write DMA permission (`READ | WRITE`).
        const READ_WRITE = Self::READ.bits() | Self::WRITE.bits();
    }
}

/// 64-node host NUMA socket affinity bitmask for `mbind` / `MPOL_BIND` (`NumaNodeMask`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#018x}")]
pub struct NumaNodeMask(pub u64);

impl NumaNodeMask {
    /// Constructs a [`NumaNodeMask`] targeting `numa_node` (`0..64`), or `0` (any node) when `< 0` or `>= 64`.
    ///
    /// # Arguments
    ///
    /// * `numa_node` - Signed Linux `sysfs` NUMA node index (`-1` when uniform).
    #[must_use]
    pub const fn from_node_id(numa_node: i32) -> Self {
        if numa_node < 0 || numa_node >= 64 {
            Self(0)
        } else {
            Self(1_u64 << numa_node.unsigned_abs())
        }
    }

    /// Returns `true` if `node` (`0..64`) is enabled in this NUMA bitmask.
    ///
    /// # Arguments
    ///
    /// * `node` - Zero-based NUMA socket index (`0..64`).
    #[must_use]
    pub const fn contains_node(self, node: u8) -> bool {
        if node >= 64 {
            false
        } else {
            (self.0 & (1_u64 << (node as u32))) != 0
        }
    }

    /// Returns the raw 64-bit Linux `nodemask` word.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Host NUMA memory-placement policy for hugepage H2D staging arenas (`NumaMemoryPolicyKind`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Display)]
pub enum NumaMemoryPolicyKind {
    /// Kernel first-touch local socket allocation (`MPOL_LOCAL` / `DefaultLocal`).
    #[default]
    #[display("default_local")]
    DefaultLocal = 0,
    /// Strict `MPOL_BIND` to the TPU `PCIe` root-complex NUMA socket (`StrictBindChipNode`).
    #[display("strict_bind_chip_node")]
    StrictBindChipNode = 1,
    /// Interleaved `MPOL_INTERLEAVE` across dual-socket HBM3 host groups (`InterleaveSocketGroup`).
    #[display("interleave_socket_group")]
    InterleaveSocketGroup = 2,
}

impl NumaMemoryPolicyKind {
    /// Converts a raw 8-bit policy discriminant into [`NumaMemoryPolicyKind`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw NUMA policy discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::DefaultLocal,
            1 => Self::StrictBindChipNode,
            _ => Self::InterleaveSocketGroup,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`NumaMemoryPolicyKind`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

impl_checked_newtype_arith!(
    DeviceAddress,
    HostVirtualAddress,
    IovaAddress,
    Bar2PinnedApertureOffset,
    VmemAddress,
    VmemByteOffset,
    SmemAddress,
    SmemByteOffset,
    CmemAddress,
    CmemByteOffset,
    ImemAddress,
    SpmemAddress,
    BundlePc,
    SublaneCount,
    LaneCount,
    CsrAddress,
    MmioOffset,
    ByteSize,
    BarIndex,
    PcieDomainBusDevFn,
);

/// Minimum `O_DIRECT` / `NVMe` logical block alignment (`4096` bytes).
pub const NVME_DIRECT_BLOCK_ALIGN_BYTES: u64 = 4096;

/// `4 KiB`-aligned `NVMe` block byte offset for `io_uring` `O_DIRECT` BAR2 P2P checkpoint reads (`NvmeDirectBlockOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("nvme_off_{_0:#014x}")]
pub struct NvmeDirectBlockOffset(pub u64);

impl NvmeDirectBlockOffset {
    /// Validates a `4 KiB`-block-aligned `NVMe` `O_DIRECT` file offset.
    ///
    /// # Arguments
    ///
    /// * `offset_bytes` - Candidate byte offset inside a Safetensors / Orbax checkpoint file.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DmaAlignmentError`] if `offset_bytes` is not a multiple of `4096`.
    pub const fn new_block_aligned(offset_bytes: u64) -> LibTpuResult<Self> {
        if (offset_bytes & (NVME_DIRECT_BLOCK_ALIGN_BYTES - 1)) != 0 {
            return Err(LibTpuError::DmaAlignmentError {
                address: offset_bytes,
                required_alignment: 4096,
            });
        }
        Ok(Self(offset_bytes))
    }

    /// Returns the raw 64-bit byte offset.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Registered fixed-buffer ring slot index for Linux `io_uring` (`IORING_REGISTER_BUFFERS`, `IoUringFixedBufferSlot`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("uring_buf_{_0}")]
pub struct IoUringFixedBufferSlot(pub u16);

impl IoUringFixedBufferSlot {
    /// Returns the raw 16-bit `io_uring` fixed buffer slot index.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }
}

bitflags::bitflags! {
    /// Linux `dma-buf` peer-to-peer BAR2 export/import attachment capability flags (`DmaBufPeerAttachmentFlags`).
    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct DmaBufPeerAttachmentFlags: u32 {
        /// Exported from a `VFIO_DEVICE_FEATURE_DMA_BUF` or `GASKET_IOCTL_MAP_DMABUF` BAR2 HBM slice.
        const BAR2_EXPORT = 1_u32 << 0;
        /// Eligible for direct NVMe `io_uring` `O_DIRECT` peer-to-BAR2 block read transfers.
        const NVME_P2P_READ = 1_u32 << 1;
        /// Registered as an RDMA NIC `ibv_reg_dmabuf_mr` peer memory region.
        const RDMA_NIC_MR = 1_u32 << 2;
        /// Backed by an IOMMU hardware-coherent PCIe root-complex mapping.
        const IOMMU_COHERENT = 1_u32 << 3;
    }
}

/// `PCIe` root-port and Access Control Services (`ACS`) peer-to-peer distance classification (`PcieP2pDistanceClass`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum PcieP2pDistanceClass {
    /// Source NVMe/NIC and target TPU share a `PCIe` switch with ACS P2P redirect cleared (`0`, direct line-rate P2P).
    #[display("SamePciSwitchAcsCleared")]
    SamePciSwitchAcsCleared = 0,
    /// Source and target share a NUMA socket `PCIe` root complex (`1`, root-complex P2P DMA).
    #[display("SameRootComplexPeer")]
    SameRootComplexPeer = 1,
    /// Cross-socket UPI / ACS-blocked topology requiring NUMA-pinned `HugepageStagingPool` bounce (`2`).
    #[default]
    #[display("CrossSocketHostBounceRequired")]
    CrossSocketHostBounceRequired = 2,
}

impl PcieP2pDistanceClass {
    /// Decodes a raw 8-bit topology distance code into [`PcieP2pDistanceClass`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw distance discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::SamePciSwitchAcsCleared,
            1 => Self::SameRootComplexPeer,
            _ => Self::CrossSocketHostBounceRequired,
        }
    }

    /// Returns the raw 8-bit discriminant.
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }

    /// Returns `true` when zero-CPU-copy direct BAR2 `dma-buf` peer-to-peer DMA is topologically permitted.
    #[must_use]
    pub const fn supports_direct_bar2_p2p(self) -> bool {
        !matches!(self, Self::CrossSocketHostBounceRequired)
    }
}

bitflags::bitflags! {
    /// `PCIe` Extended Capability `0x000D` (`PCI_EXT_CAP_ID_ACS`) Access Control Services control bits (`PcieAcsCapabilityFlags`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PcieAcsCapabilityFlags: u16 {
        /// ACS Source Validation (`V`, bit 0).
        const SOURCE_VALIDATION = 1 << 0;
        /// ACS Translation Blocking (`B`, bit 1).
        const TRANSLATION_BLOCKING = 1 << 1;
        /// ACS P2P Request Redirect (`R`, bit 2).
        const P2P_REQUEST_REDIRECT = 1 << 2;
        /// ACS P2P Completion Redirect (`C`, bit 3).
        const P2P_COMPLETION_REDIRECT = 1 << 3;
        /// ACS Upstream Forwarding (`U`, bit 4).
        const UPSTREAM_FORWARDING = 1 << 4;
        /// ACS P2P Egress Control (`E`, bit 5).
        const P2P_EGRESS_CONTROL = 1 << 5;
        /// ACS Direct Translated P2P (`T`, bit 6).
        const DIRECT_TRANSLATED_P2P = 1 << 6;
    }
}

impl PcieAcsCapabilityFlags {
    /// Returns `true` when this bridge's ACS control register permits direct peer-to-BAR2 switch routing
    /// (either redirect/blocking bits are cleared, or `DIRECT_TRANSLATED_P2P` is enabled).
    #[must_use]
    pub const fn permits_direct_switch_p2p(self) -> bool {
        let blocking_mask = Self::TRANSLATION_BLOCKING.bits()
            | Self::P2P_REQUEST_REDIRECT.bits()
            | Self::P2P_COMPLETION_REDIRECT.bits()
            | Self::UPSTREAM_FORWARDING.bits()
            | Self::P2P_EGRESS_CONTROL.bits();
        (self.bits() & blocking_mask) == 0
            || (self.bits() & Self::DIRECT_TRANSLATED_P2P.bits()) != 0
    }
}

/// Byte offset inside an `nvme-pci` Controller Memory Buffer (`CMB`) BAR for P2PDMA (`NvmeCmbBarOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("nvme_cmb+{_0:#x}")]
pub struct NvmeCmbBarOffset(pub u64);

impl NvmeCmbBarOffset {
    /// Returns the raw 64-bit `NVMe` CMB BAR byte offset.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Validated power-of-two Linux `io_uring` submission queue depth (`1..=4096`) (`IoUringQueueDepth`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("uring_qd_{_0}")]
pub struct IoUringQueueDepth(pub u16);

impl IoUringQueueDepth {
    /// Validates a power-of-two `io_uring` submission queue depth in `1..=4096`.
    ///
    /// # Arguments
    ///
    /// * `depth` - Requested submission ring slot count.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `depth == 0`, `!depth.is_power_of_two()`, or `depth > 4096`.
    pub fn new(depth: u16) -> LibTpuResult<Self> {
        if depth == 0 || !depth.is_power_of_two() || depth > 4096 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "io_uring_queue_depth",
                reason: format!("IoUringQueueDepth {depth} must be a power of two in 1..=4096"),
            });
        }
        Ok(Self(depth))
    }

    /// Returns the validated queue depth as `u16`.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self.0
    }
}

/// Linux `io_uring` kernel completion/submission polling mode (`IoUringPollMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum IoUringPollMode {
    /// Standard interrupt-driven `io_uring_enter` completions (`0`).
    #[default]
    #[display("interrupt_driven")]
    InterruptDriven = 0,
    /// Kernel submission-queue polling thread (`IORING_SETUP_SQPOLL`, `1`).
    #[display("kernel_sqpoll")]
    KernelSqPoll = 1,
    /// `NVMe` hardware completion-queue polling (`IORING_SETUP_IOPOLL`, `2`).
    #[display("nvme_iopoll")]
    NvmeIoPoll = 2,
}

impl IoUringPollMode {
    /// Decodes a raw 8-bit discriminant into [`IoUringPollMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw polling mode discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::KernelSqPoll,
            2 => Self::NvmeIoPoll,
            _ => Self::InterruptDriven,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`IoUringPollMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// 8-byte little-endian JSON header byte length prefix of a `.safetensors` checkpoint (`SafetensorsHeaderByteLen`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("safetensors_hdr_{_0}B")]
pub struct SafetensorsHeaderByteLen(pub u64);

impl SafetensorsHeaderByteLen {
    /// Maximum sanity-bounded `.safetensors` JSON header size (`64 MiB`).
    pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

    /// Validates a parsed `.safetensors` JSON header byte length (`1..=64 MiB`).
    ///
    /// # Arguments
    ///
    /// * `file_path` - Path of the `.safetensors` file for diagnostics.
    /// * `len` - Raw 64-bit little-endian header length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] if `len == 0` or `len > MAX_HEADER_BYTES`.
    pub fn new_checked(file_path: &str, len: u64) -> LibTpuResult<Self> {
        if len == 0 || len > Self::MAX_HEADER_BYTES {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                file_path.to_owned(),
                len,
                String::from("<header>"),
                Self::MAX_HEADER_BYTES,
                len,
                format!("Safetensors header length {len} must be in 1..=67108864"),
            ));
        }
        Ok(Self(len))
    }

    /// Returns the raw header byte length as `u64`.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Validated `[start, end)` relative payload byte span inside a `.safetensors` / `Orbax` shard (`CheckpointTensorByteSpan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("[{start}..{end})")]
pub struct CheckpointTensorByteSpan {
    /// Relative start offset (in bytes) from the end of the `.safetensors` JSON header.
    pub start: u64,
    /// Exclusive relative end offset (in bytes) from the end of the `.safetensors` JSON header.
    pub end: u64,
}

impl CheckpointTensorByteSpan {
    /// Validates a `[start, end)` checkpoint tensor byte span against `payload_bytes`.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Checkpoint path for error diagnostics.
    /// * `header_len` - Validated [`SafetensorsHeaderByteLen`].
    /// * `tensor_name` - Tensor identifier inside the JSON header.
    /// * `start` - Start byte offset relative to the data section.
    /// * `end` - Exclusive end byte offset relative to the data section.
    /// * `payload_bytes` - Total data-section byte length following the JSON header.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] if `start > end` or `end > payload_bytes`.
    pub fn new_checked(
        file_path: &str,
        header_len: SafetensorsHeaderByteLen,
        tensor_name: &str,
        start: u64,
        end: u64,
        payload_bytes: u64,
    ) -> LibTpuResult<Self> {
        if start > end || end > payload_bytes {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                file_path.to_owned(),
                header_len.0,
                tensor_name.to_owned(),
                end.saturating_sub(start),
                payload_bytes,
                format!("invalid data_offsets [{start}, {end}) for payload of {payload_bytes}B"),
            ));
        }
        Ok(Self { start, end })
    }

    /// Returns the byte length (`end - start`) of this tensor span.
    #[must_use]
    pub const fn byte_len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }
}

/// Multi-chip tensor placement policy when streaming a checkpoint tensor into BAR2 HBM (`CheckpointShardPlacementSpec`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum CheckpointShardPlacementSpec {
    /// Replicate the full tensor identically across all target chips (`0`).
    #[default]
    #[display("replicated_all_chips")]
    ReplicatedAllChips = 0,
    /// Partition contiguous outer rows (`axis = 0`) across `num_chips` (`1`).
    #[display("row_sharded_axis0")]
    RowShardedAxis0 = 1,
    /// Partition columns (`axis = 1`) across `num_chips` (`2`).
    #[display("column_sharded_axis1")]
    ColumnShardedAxis1 = 2,
}

impl CheckpointShardPlacementSpec {
    /// Decodes a raw 8-bit discriminant into [`CheckpointShardPlacementSpec`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw placement discriminant (`0..=2`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            1 => Self::RowShardedAxis0,
            2 => Self::ColumnShardedAxis1,
            _ => Self::ReplicatedAllChips,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`CheckpointShardPlacementSpec`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// `libibverbs` local protection-domain memory-region key (`IbverbsLkey`) returned by `ibv_reg_dmabuf_mr`.
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into,
)]
#[display("ibv_lkey_{_0:#010x}")]
pub struct IbverbsLkey(pub u32);

impl IbverbsLkey {
    /// Returns the raw 32-bit `ibverbs` `lkey`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

/// `libibverbs` remote RDMA memory-region key (`IbverbsRkey`) returned by `ibv_reg_dmabuf_mr`.
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into,
)]
#[display("ibv_rkey_{_0:#010x}")]
pub struct IbverbsRkey(pub u32);

impl IbverbsRkey {
    /// Returns the raw 32-bit `ibverbs` `rkey`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }
}

bitflags::bitflags! {
    /// `libibverbs` `ibv_access_flags` bitset passed to `ibv_reg_dmabuf_mr` (`RdmaDmaBufAccessFlags`).
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    pub struct RdmaDmaBufAccessFlags: u32 {
        /// `IBV_ACCESS_LOCAL_WRITE` (`1 << 0`).
        const LOCAL_WRITE = 1 << 0;
        /// `IBV_ACCESS_REMOTE_WRITE` (`1 << 1`).
        const REMOTE_WRITE = 1 << 1;
        /// `IBV_ACCESS_REMOTE_READ` (`1 << 2`).
        const REMOTE_READ = 1 << 2;
        /// `IBV_ACCESS_RELAXED_ORDERING` (`1 << 20`) for `PCIe` Gen4/Gen5 P2P completions.
        const RELAXED_ORDERING = 1 << 20;
    }
}

/// Host-to-BAR2 write-combining burst strategy for un-compressible checkpoint streaming (`Bar2WriteCombineMode`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Display)]
pub enum Bar2WriteCombineMode {
    /// Standard cache-temporal memory stores (`0`).
    #[display("temporal_cached")]
    TemporalCached = 0,
    /// 64-byte cache-line-aligned non-temporal SIMD streaming stores (`_mm512_stream_si512` / `stnp`) (`1`).
    #[default]
    #[display("non_temporal_simd_stream_64b")]
    NonTemporalSimdStream64B = 1,
}

impl Bar2WriteCombineMode {
    /// Decodes a raw 8-bit discriminant into [`Bar2WriteCombineMode`].
    ///
    /// # Arguments
    ///
    /// * `raw` - Raw mode discriminant (`0..=1`).
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::TemporalCached,
            _ => Self::NonTemporalSimdStream64B,
        }
    }

    /// Returns the raw 8-bit discriminant of this [`Bar2WriteCombineMode`].
    #[must_use]
    pub const fn as_raw(self) -> u8 {
        self as u8
    }
}

/// Byte offset of the root B-tree node inside an `Orbax` `manifest.ocdbt` file (`OcdbtBtreeRootOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("ocdbt_root+{_0:#x}")]
pub struct OcdbtBtreeRootOffset(pub u64);

impl OcdbtBtreeRootOffset {
    /// Returns the raw 64-bit byte offset of the OCDBT root node.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Validated `[offset, offset + length)` byte extent of an uncompressed `Orbax` OCDBT array chunk (`OcdbtChunkByteSpan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("ocdbt_chunk[{offset}..+{length})")]
pub struct OcdbtChunkByteSpan {
    /// Byte offset inside the backing OCDBT data file.
    pub offset: u64,
    /// Uncompressed chunk payload length in bytes.
    pub length: u64,
}

impl OcdbtChunkByteSpan {
    /// Validates that `[offset, offset + length)` fits inside `backing_file_len` without overflow.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` checkpoint directory or manifest.
    /// * `array_key` - Logical `Orbax` / Zarr v3 array key.
    /// * `chunk_index` - Zero-based chunk ordinal.
    /// * `offset` - Start byte offset inside the data file.
    /// * `length` - Chunk payload byte length.
    /// * `backing_file_len` - Total byte size of the backing OCDBT data file.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] on zero length, integer overflow, or out-of-bounds span.
    pub fn new_checked(
        manifest_path: &str,
        array_key: &str,
        chunk_index: u32,
        offset: u64,
        length: u64,
        backing_file_len: u64,
    ) -> LibTpuResult<Self> {
        let Some(end) = offset.checked_add(length) else {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(manifest_path),
                String::from(array_key),
                chunk_index,
                length,
                backing_file_len,
                String::from("OcdbtChunkByteSpan offset + length overflowed u64"),
            ));
        };
        if length == 0 || end > backing_file_len {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(manifest_path),
                String::from(array_key),
                chunk_index,
                end,
                backing_file_len,
                format!(
                    "OcdbtChunkByteSpan [{offset}..{end}) invalid for backing file len {backing_file_len}"
                ),
            ));
        }
        Ok(Self { offset, length })
    }

    /// Returns the exclusive end byte offset (`offset + length`).
    #[must_use]
    pub const fn end_offset(self) -> u64 {
        self.offset.saturating_add(self.length)
    }
}

/// Validated 2D Zarr v3 chunk grid tile dimensions `(chunk_rows, chunk_cols)` (`ZarrV3ChunkGridShape`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display)]
#[display("zarr_chunk({chunk_rows}x{chunk_cols})")]
pub struct ZarrV3ChunkGridShape {
    /// Number of rows per Zarr v3 shard chunk (`>= 1`).
    pub chunk_rows: usize,
    /// Number of columns per Zarr v3 shard chunk (`>= 1`).
    pub chunk_cols: usize,
}

impl ZarrV3ChunkGridShape {
    /// Validates non-zero Zarr v3 2D chunk dimensions.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the Zarr v3 / `Orbax` directory.
    /// * `array_key` - Logical parameter array key.
    /// * `chunk_rows` - Rows per Zarr v3 chunk.
    /// * `chunk_cols` - Columns per Zarr v3 chunk.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] if either dimension is zero or overflows `usize`.
    pub fn new_checked(
        manifest_path: &str,
        array_key: &str,
        chunk_rows: usize,
        chunk_cols: usize,
    ) -> LibTpuResult<Self> {
        if chunk_rows == 0 || chunk_cols == 0 || chunk_rows.checked_mul(chunk_cols).is_none() {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(manifest_path),
                String::from(array_key),
                0,
                0,
                0,
                format!("ZarrV3ChunkGridShape ({chunk_rows}x{chunk_cols}) must be non-zero"),
            ));
        }
        Ok(Self {
            chunk_rows,
            chunk_cols,
        })
    }

    /// Returns the number of elements per chunk (`chunk_rows * chunk_cols`).
    #[must_use]
    pub const fn elements_per_chunk(self) -> usize {
        self.chunk_rows.saturating_mul(self.chunk_cols)
    }
}

#[cfg(test)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_addresses_sizes_and_pci_primitives() {
        let addr: HbmOffset =
            DeviceAddress::from(0x1000_u64) + DeviceAddress(0x10) - DeviceAddress(0x10);
        assert_eq!(u64::from(addr), 0x1000);
        assert_eq!(addr.to_string(), "0x1000");

        let hva =
            HostVirtualAddress::from(0x2000_u64) + HostVirtualAddress(8) - HostVirtualAddress(8);
        assert_eq!(u64::from(hva), 0x2000);
        assert_eq!(hva.to_string(), "0x2000");

        let iova: IovaAddr = IovaAddress::from(0x3000_u64) + IovaAddress(8) - IovaAddress(8);
        assert_eq!(u64::from(iova), 0x3000);
        assert_eq!(iova.to_string(), "0x3000");

        let vmem_addr: VmemOffset = VmemAddress::from(0x400_u32) + VmemAddress(4) - VmemAddress(4);
        assert_eq!(u32::from(vmem_addr), 0x400);
        assert_eq!(vmem_addr.to_string(), "0x400");

        let smem_addr: SmemOffset = SmemAddress::from(0x80_u32) + SmemAddress(4) - SmemAddress(4);
        assert_eq!(u32::from(smem_addr), 0x80);
        assert_eq!(smem_addr.to_string(), "0x80");

        let cmem_addr: CmemOffset = CmemAddress::from(0x1000_u32) + CmemAddress(4) - CmemAddress(4);
        assert_eq!(u32::from(cmem_addr), 0x1000);
        assert_eq!(cmem_addr.to_string(), "0x1000");

        let imem_addr = ImemAddress::from(0x2000_u32) + ImemAddress(4) - ImemAddress(4);
        assert_eq!(u32::from(imem_addr), 0x2000);
        assert_eq!(imem_addr.to_string(), "0x2000");

        let scratch_addr = SpmemAddress::from(0x3000_u32) + SpmemAddress(4) - SpmemAddress(4);
        assert_eq!(u32::from(scratch_addr), 0x3000);
        assert_eq!(scratch_addr.to_string(), "0x3000");

        let vm_off = VmOffset::from(0x100_u32) + VmOffset(4) - VmOffset(4);
        assert_eq!(u32::from(vm_off), 0x100);
        assert_eq!(vm_off.to_string(), "0x100");

        let sm_off = SmOffset::from(0x40_u32) + SmOffset(4) - SmOffset(4);
        assert_eq!(u32::from(sm_off), 0x40);
        assert_eq!(sm_off.to_string(), "0x40");

        let b_pc: ImemBundleIndex = BundlePc::from(0x20_u32) + BundlePc(1) - BundlePc(1);
        assert_eq!(u32::from(b_pc), 0x20);
        assert_eq!(b_pc.to_string(), "0x20");

        let bw = BitWidth::from(16_u16) + BitWidth(8) - BitWidth(8);
        assert_eq!(u16::from(bw), 16);
        assert_eq!(bw.to_string(), "16b");

        let sublanes = SublaneCount::from(8_u16) + SublaneCount(2) - SublaneCount(2);
        assert_eq!(u16::from(sublanes), 8);
        assert_eq!(sublanes.to_string(), "8");

        let lanes = LaneCount::from(128_u16) + LaneCount(16) - LaneCount(16);
        assert_eq!(u16::from(lanes), 128);
        assert_eq!(lanes.to_string(), "128");

        let csr_addr = CsrAddress::from(0x3000_u64) + CsrAddress(8) - CsrAddress(8);
        assert_eq!(u64::from(csr_addr), 0x3000);
        assert_eq!(csr_addr.to_string(), "0x3000");

        let mmio: BarOffset = MmioOffset::from(0x400_u64) + MmioOffset(4) - MmioOffset(4);
        assert_eq!(u64::from(mmio), 0x400);
        assert_eq!(mmio.to_string(), "0x400");

        let bsize = ByteSize::from(512_usize) + ByteSize(64) - ByteSize(64);
        assert_eq!(usize::from(bsize), 512);
        assert_eq!(bsize.to_string(), "512");

        let gsize = GranuleSize::from(256_usize) + GranuleSize(16) - GranuleSize(16);
        assert_eq!(usize::from(gsize), 256);
        assert_eq!(gsize.to_string(), "256");

        let align: Alignment =
            AlignmentBytes::from(4096_usize) + AlignmentBytes(16) - AlignmentBytes(16);
        assert_eq!(usize::from(align), 4096);
        assert_eq!(align.to_string(), "4096");

        let dim = DimensionSize::from(128_i64) + DimensionSize(1) - DimensionSize(1);
        assert_eq!(i64::from(dim), 128);
        assert_eq!(dim.to_string(), "128");

        let dim_idx = DimensionIndex::from(2_usize) + DimensionIndex(1) - DimensionIndex(1);
        assert_eq!(usize::from(dim_idx), 2);
        assert_eq!(dim_idx.to_string(), "2");

        let st_sz = StructSize::from(32_usize) + StructSize(8) - StructSize(8);
        assert_eq!(usize::from(st_sz), 32);
        assert_eq!(st_sz.to_string(), "32");

        let bdf = BdfAddress::parse_bdf("0000:00:04.0");
        assert_eq!(bdf, Some(BdfAddress::new(0, 0, 4, 0)));
        assert_eq!(
            BdfAddress::parse_bdf("0000-00-04.0"),
            Some(BdfAddress::new(0, 0, 4, 0))
        );
        assert_eq!(BdfAddress::new(0, 0, 4, 0).to_string(), "0000:00:04.0");
        assert_eq!(BdfAddress::parse_bdf("invalid"), None);
        assert_eq!(BdfAddress::parse_bdf("0000:00"), None);
        assert_eq!(BdfAddress::parse_bdf("0000:00:04"), None);
        assert_eq!(BdfAddress::parse_bdf("zzzz:00:04.0"), None);
        assert_eq!(BdfAddress::parse_bdf("0000:zz:04.0"), None);
        assert_eq!(BdfAddress::parse_bdf("0000:00:zz.0"), None);
        assert_eq!(BdfAddress::parse_bdf("0000:00:04.z"), None);

        let bdf_slot: PciBdfSlot = BdfAddress::new(0, 0, 4, 0);
        let bdf_alias: PciBdfAddress = bdf_slot;
        assert_eq!(bdf_alias.device, 4);

        let pci_revision = PciRevisionId::from(1_u8) + PciRevisionId(1) - PciRevisionId(1);
        assert_eq!(u8::from(pci_revision), 1);
        assert_eq!(pci_revision.to_string(), "0x01");

        let bar = BarIndex::from(2_u32) + BarIndex(1) - BarIndex(1);
        assert_eq!(u32::from(bar), 2);
        assert_eq!(bar.to_string(), "2");

        let pt_idx = PageTableIndex::from(7_u32) + PageTableIndex(1) - PageTableIndex(1);
        assert_eq!(u32::from(pt_idx), 7);
        assert_eq!(pt_idx.to_string(), "7");

        let irq_vec = InterruptVector::from(3_u32) + InterruptVector(1) - InterruptVector(1);
        assert_eq!(u32::from(irq_vec), 3);
        assert_eq!(irq_vec.to_string(), "3");

        let fd = FileDescriptor::from(3_i32);
        assert_eq!(i32::from(fd), 3);
        assert_eq!(fd.to_string(), "3");

        let efd = EventFdHandle::from(4_i32);
        assert_eq!(i32::from(efd), 4);
        assert_eq!(efd.to_string(), "4");

        let dmabuf = DmaBufFd::from(5_i32);
        assert_eq!(i32::from(dmabuf), 5);
        assert_eq!(dmabuf.to_string(), "5");

        let ioctl_cmd = IoctlCommand::from(0x4020_dc08_u64);
        assert_eq!(u64::from(ioctl_cmd), 0x4020_dc08);
        assert_eq!(ioctl_cmd.to_string(), "0x4020dc08");

        let vendor_id = PciVendorId::from(0x1ae0_u16);
        assert_eq!(u16::from(vendor_id), 0x1ae0);
        assert_eq!(vendor_id.to_string(), "0x1ae0");

        let pci_dev_id = PciDeviceId::from(0x006f_u16);
        assert_eq!(u16::from(pci_dev_id), 0x006f);
        assert_eq!(pci_dev_id.to_string(), "0x006f");

        let iommu = IommuGroupId::from(12_u32);
        assert_eq!(u32::from(iommu), 12);
        assert_eq!(iommu.to_string(), "12");

        let hbm_addr: HbmAddress = DeviceAddress::from(0x1000_u64);
        assert_eq!(u64::from(hbm_addr), 0x1000);

        let vbo = VmemByteOffset::from(0x800_u64) + VmemByteOffset(16) - VmemByteOffset(16);
        assert_eq!(u64::from(vbo), 0x800);
        assert_eq!(vbo.to_string(), "0x800");
        assert_eq!(
            vbo.checked_add(VmemByteOffset(16))
                .and_then(|x| x.checked_sub(VmemByteOffset(16))),
            Ok(vbo)
        );
        assert!(
            VmemByteOffset(u64::MAX)
                .checked_add(VmemByteOffset(1))
                .is_err()
        );
        assert!(VmemByteOffset(0).checked_sub(VmemByteOffset(1)).is_err());

        let sbo = SmemByteOffset::from(0x100_u64) + SmemByteOffset(8) - SmemByteOffset(8);
        assert_eq!(u64::from(sbo), 0x100);
        assert_eq!(sbo.to_string(), "0x100");
        assert_eq!(
            sbo.checked_add(SmemByteOffset(8))
                .and_then(|x| x.checked_sub(SmemByteOffset(8))),
            Ok(sbo)
        );
        assert!(
            SmemByteOffset(u64::MAX)
                .checked_add(SmemByteOffset(1))
                .is_err()
        );
        assert!(SmemByteOffset(0).checked_sub(SmemByteOffset(1)).is_err());

        let cbo = CmemByteOffset::from(0x2000_u64) + CmemByteOffset(32) - CmemByteOffset(32);
        assert_eq!(u64::from(cbo), 0x2000);
        assert_eq!(cbo.to_string(), "0x2000");
        assert_eq!(
            cbo.checked_add(CmemByteOffset(32))
                .and_then(|x| x.checked_sub(CmemByteOffset(32))),
            Ok(cbo)
        );
        assert!(
            CmemByteOffset(u64::MAX)
                .checked_add(CmemByteOffset(1))
                .is_err()
        );
        assert!(CmemByteOffset(0).checked_sub(CmemByteOffset(1)).is_err());

        let hbo: HbmByteOffset = DeviceAddress::from(0x4000_u64);
        assert_eq!(u64::from(hbo), 0x4000);

        let ipc: ImemBundlePc = BundlePc::from(7_u32);
        assert_eq!(u32::from(ipc), 7);

        let smask = SublaneMask::from(0xFF_u8) + SublaneMask(0) - SublaneMask(0);
        assert_eq!(u8::from(smask), 0xFF);
        assert_eq!(smask.to_string(), "0xff");

        assert_eq!(VmemAddress::new_aligned(10, 1024), Ok(VmemAddress(256)));
        assert!(VmemAddress::new_aligned(2048, 1024).is_err());
        assert_eq!(
            VmemByteOffset::new_aligned(300, 1024),
            Ok(VmemByteOffset(512))
        );
        assert!(VmemByteOffset::new_aligned(2048, 1024).is_err());

        let pcie_bdf = PcieDomainBusDevFn::parse_bdf("0001:03:04.2");
        assert_eq!(pcie_bdf, PcieDomainBusDevFn::new_checked(1, 3, 4, 2));
        if let Ok(pb) = pcie_bdf {
            assert_eq!(
                (pb.domain(), pb.bus(), pb.device(), pb.function()),
                (1, 3, 4, 2)
            );
            assert_eq!(pb.to_string(), "0001:03:04.2");
            assert_eq!(u32::from(pb), pb.0);
            assert_eq!(
                PcieDomainBusDevFn::from(pb.0) + PcieDomainBusDevFn(0) - PcieDomainBusDevFn(0),
                pb
            );
        }
        assert!(PcieDomainBusDevFn::new_checked(0, 0, 32, 0).is_err());
        assert!(PcieDomainBusDevFn::new_checked(0, 0, 0, 8).is_err());
        assert!(PcieDomainBusDevFn::parse_bdf("bad").is_err());

        let vendor_id: PcieVendorId = PciVendorId(0x1ae0);
        let device_id: PcieDeviceId = PciDeviceId(0x006f);
        let sp_mem: SpMemAddress = SpmemAddress(0x400);
        let imem_pc: ImemPc = BundlePc(12);
        assert_eq!(
            (vendor_id.0, device_id.0, sp_mem.0, imem_pc.0),
            (0x1ae0, 0x006f, 0x400, 12)
        );

        assert_eq!(
            DeviceAddress(10).checked_add(DeviceAddress(5)),
            Ok(DeviceAddress(15))
        );
        assert!(
            DeviceAddress(u64::MAX)
                .checked_add(DeviceAddress(1))
                .is_err()
        );
        assert_eq!(
            DeviceAddress(10).checked_sub(DeviceAddress(5)),
            Ok(DeviceAddress(5))
        );
        assert!(DeviceAddress(0).checked_sub(DeviceAddress(1)).is_err());

        assert_eq!(
            HostVirtualAddress(2).checked_add(HostVirtualAddress(3)),
            Ok(HostVirtualAddress(5))
        );
        assert!(
            HostVirtualAddress(u64::MAX)
                .checked_add(HostVirtualAddress(1))
                .is_err()
        );
        assert_eq!(
            HostVirtualAddress(5).checked_sub(HostVirtualAddress(3)),
            Ok(HostVirtualAddress(2))
        );
        assert!(
            HostVirtualAddress(0)
                .checked_sub(HostVirtualAddress(1))
                .is_err()
        );

        assert_eq!(
            IovaAddress(2).checked_add(IovaAddress(3)),
            Ok(IovaAddress(5))
        );
        assert!(IovaAddress(u64::MAX).checked_add(IovaAddress(1)).is_err());
        assert_eq!(
            IovaAddress(5).checked_sub(IovaAddress(3)),
            Ok(IovaAddress(2))
        );
        assert!(IovaAddress(0).checked_sub(IovaAddress(1)).is_err());

        assert_eq!(
            VmemAddress(2).checked_add(VmemAddress(3)),
            Ok(VmemAddress(5))
        );
        assert!(VmemAddress(u32::MAX).checked_add(VmemAddress(1)).is_err());
        assert_eq!(
            VmemAddress(5).checked_sub(VmemAddress(3)),
            Ok(VmemAddress(2))
        );
        assert!(VmemAddress(0).checked_sub(VmemAddress(1)).is_err());

        assert_eq!(
            SmemAddress(2).checked_add(SmemAddress(3)),
            Ok(SmemAddress(5))
        );
        assert!(SmemAddress(u32::MAX).checked_add(SmemAddress(1)).is_err());
        assert_eq!(
            SmemAddress(5).checked_sub(SmemAddress(3)),
            Ok(SmemAddress(2))
        );
        assert!(SmemAddress(0).checked_sub(SmemAddress(1)).is_err());

        assert_eq!(
            CmemAddress(2).checked_add(CmemAddress(3)),
            Ok(CmemAddress(5))
        );
        assert!(CmemAddress(u32::MAX).checked_add(CmemAddress(1)).is_err());
        assert_eq!(
            CmemAddress(5).checked_sub(CmemAddress(3)),
            Ok(CmemAddress(2))
        );
        assert!(CmemAddress(0).checked_sub(CmemAddress(1)).is_err());

        assert_eq!(
            ImemAddress(2).checked_add(ImemAddress(3)),
            Ok(ImemAddress(5))
        );
        assert!(ImemAddress(u32::MAX).checked_add(ImemAddress(1)).is_err());
        assert_eq!(
            ImemAddress(5).checked_sub(ImemAddress(3)),
            Ok(ImemAddress(2))
        );
        assert!(ImemAddress(0).checked_sub(ImemAddress(1)).is_err());

        assert_eq!(
            SpmemAddress(2).checked_add(SpmemAddress(3)),
            Ok(SpmemAddress(5))
        );
        assert!(SpmemAddress(u32::MAX).checked_add(SpmemAddress(1)).is_err());
        assert_eq!(
            SpmemAddress(5).checked_sub(SpmemAddress(3)),
            Ok(SpmemAddress(2))
        );
        assert!(SpmemAddress(0).checked_sub(SpmemAddress(1)).is_err());

        assert_eq!(BundlePc(2).checked_add(BundlePc(3)), Ok(BundlePc(5)));
        assert!(BundlePc(u32::MAX).checked_add(BundlePc(1)).is_err());
        assert_eq!(BundlePc(5).checked_sub(BundlePc(3)), Ok(BundlePc(2)));
        assert!(BundlePc(0).checked_sub(BundlePc(1)).is_err());

        assert_eq!(
            SublaneCount(2).checked_add(SublaneCount(3)),
            Ok(SublaneCount(5))
        );
        assert!(SublaneCount(u16::MAX).checked_add(SublaneCount(1)).is_err());
        assert_eq!(
            SublaneCount(5).checked_sub(SublaneCount(3)),
            Ok(SublaneCount(2))
        );
        assert!(SublaneCount(0).checked_sub(SublaneCount(1)).is_err());

        assert_eq!(LaneCount(2).checked_add(LaneCount(3)), Ok(LaneCount(5)));
        assert!(LaneCount(u16::MAX).checked_add(LaneCount(1)).is_err());
        assert_eq!(LaneCount(5).checked_sub(LaneCount(3)), Ok(LaneCount(2)));
        assert!(LaneCount(0).checked_sub(LaneCount(1)).is_err());

        assert_eq!(CsrAddress(2).checked_add(CsrAddress(3)), Ok(CsrAddress(5)));
        assert!(CsrAddress(u64::MAX).checked_add(CsrAddress(1)).is_err());
        assert_eq!(CsrAddress(5).checked_sub(CsrAddress(3)), Ok(CsrAddress(2)));
        assert!(CsrAddress(0).checked_sub(CsrAddress(1)).is_err());

        assert_eq!(MmioOffset(2).checked_add(MmioOffset(3)), Ok(MmioOffset(5)));
        assert!(MmioOffset(u64::MAX).checked_add(MmioOffset(1)).is_err());
        assert_eq!(MmioOffset(5).checked_sub(MmioOffset(3)), Ok(MmioOffset(2)));
        assert!(MmioOffset(0).checked_sub(MmioOffset(1)).is_err());

        assert_eq!(ByteSize(2).checked_add(ByteSize(3)), Ok(ByteSize(5)));
        assert!(ByteSize(usize::MAX).checked_add(ByteSize(1)).is_err());
        assert_eq!(ByteSize(5).checked_sub(ByteSize(3)), Ok(ByteSize(2)));
        assert!(ByteSize(0).checked_sub(ByteSize(1)).is_err());

        assert_eq!(BarIndex(2).checked_add(BarIndex(1)), Ok(BarIndex(3)));
        assert!(BarIndex(u32::MAX).checked_add(BarIndex(1)).is_err());
        assert_eq!(BarIndex(3).checked_sub(BarIndex(1)), Ok(BarIndex(2)));
        assert!(BarIndex(0).checked_sub(BarIndex(1)).is_err());

        assert_eq!(
            PcieDomainBusDevFn(2).checked_add(PcieDomainBusDevFn(1)),
            Ok(PcieDomainBusDevFn(3))
        );
        assert!(
            PcieDomainBusDevFn(u32::MAX)
                .checked_add(PcieDomainBusDevFn(1))
                .is_err()
        );
        assert_eq!(
            PcieDomainBusDevFn(3).checked_sub(PcieDomainBusDevFn(1)),
            Ok(PcieDomainBusDevFn(2))
        );
        assert!(
            PcieDomainBusDevFn(0)
                .checked_sub(PcieDomainBusDevFn(1))
                .is_err()
        );

        assert!(ExternalPjrtLibraryPath::from_env_value("   ").is_none());
        let ext_p = ExternalPjrtLibraryPath::from_env_value(" /tmp/custom_pjrt.so ");
        assert!(ext_p.is_some());
        if let Some(valid_ext) = ext_p {
            assert_eq!(
                valid_ext.as_path(),
                std::path::Path::new("/tmp/custom_pjrt.so")
            );
            assert_eq!(valid_ext.to_string(), "/tmp/custom_pjrt.so");
            assert_ne!(format!("{valid_ext:?}"), "");
            assert!(valid_ext.points_to_same_file(std::path::Path::new("/tmp/custom_pjrt.so")));
            assert!(!valid_ext.points_to_same_file(std::path::Path::new("/tmp/other_pjrt.so")));
            let cargo_manifest =
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
            if let Some(real_ext) =
                ExternalPjrtLibraryPath::from_env_value(&cargo_manifest.to_string_lossy())
            {
                assert!(real_ext.points_to_same_file(&cargo_manifest));
            }
        }
        assert!(ExternalPjrtLibraryPath::same_file_identity(
            Some((1, 42)),
            Some((1, 42)),
            std::path::Path::new("/a"),
            std::path::Path::new("/b"),
        ));
        assert!(!ExternalPjrtLibraryPath::same_file_identity(
            Some((1, 42)),
            Some((1, 99)),
            std::path::Path::new("/a"),
            std::path::Path::new("/a"),
        ));
        assert!(ExternalPjrtLibraryPath::same_file_identity(
            None,
            Some((1, 42)),
            std::path::Path::new("/same"),
            std::path::Path::new("/same"),
        ));

        assert_eq!(HugepageSizeKind::default(), HugepageSizeKind::Standard4KiB);
        for (raw_hp, expected_bytes) in [
            (0_u8, 4 * 1024),
            (1_u8, 2 * 1024 * 1024),
            (2_u8, 2 * 1024 * 1024),
            (3_u8, 1024 * 1024 * 1024),
            (9_u8, 1024 * 1024 * 1024),
        ] {
            let hp = HugepageSizeKind::from_raw(raw_hp);
            assert!(hp.as_raw() <= 3);
            assert_eq!(hp.byte_size(), expected_bytes);
            assert_ne!(hp.to_string(), "");
            assert_ne!(format!("{hp:?}"), "");
        }

        assert!(StagingStripeBytes::new(0).is_err());
        assert!(StagingStripeBytes::new(5000).is_err());
        let stripe =
            StagingStripeBytes::new(2 * 1024 * 1024).unwrap_or(StagingStripeBytes(4 * 1024));
        assert_eq!(stripe.as_usize(), 2 * 1024 * 1024);
        assert_eq!(usize::from(stripe), 2 * 1024 * 1024);
        assert_eq!(StagingStripeBytes::from(2 * 1024 * 1024_usize), stripe);
        assert_ne!(stripe.to_string(), "");

        assert_eq!(
            HostBufferPinMode::default(),
            HostBufferPinMode::ParallelHugepagePinned
        );
        for raw_pm in 0_u8..=3 {
            let pm = HostBufferPinMode::from_raw(raw_pm);
            assert!(pm.as_raw() <= 2);
            assert_ne!(pm.to_string(), "");
            assert_ne!(format!("{pm:?}"), "");
        }

        let bar2_off = Bar2PinnedApertureOffset::from(BAR2_HUGEPAGE_ALIGNMENT_BYTES)
            + Bar2PinnedApertureOffset(0)
            - Bar2PinnedApertureOffset(0);
        assert!(bar2_off.is_hugepage_aligned());
        assert!(!Bar2PinnedApertureOffset(4096).is_hugepage_aligned());
        assert_eq!(bar2_off.as_u64(), BAR2_HUGEPAGE_ALIGNMENT_BYTES);
        assert_eq!(u64::from(bar2_off), BAR2_HUGEPAGE_ALIGNMENT_BYTES);
        assert_ne!(bar2_off.to_string(), "");
        assert_eq!(
            Bar2PinnedApertureOffset(2).checked_add(Bar2PinnedApertureOffset(3)),
            Ok(Bar2PinnedApertureOffset(5))
        );
        assert!(
            Bar2PinnedApertureOffset(u64::MAX)
                .checked_add(Bar2PinnedApertureOffset(1))
                .is_err()
        );
        assert_eq!(
            Bar2PinnedApertureOffset(5).checked_sub(Bar2PinnedApertureOffset(3)),
            Ok(Bar2PinnedApertureOffset(2))
        );
        assert!(
            Bar2PinnedApertureOffset(0)
                .checked_sub(Bar2PinnedApertureOffset(1))
                .is_err()
        );

        let vfio_flags = VfioDmaMapFlags::READ_WRITE | VfioDmaMapFlags::P2P_BAR_PEER;
        assert!(vfio_flags.contains(VfioDmaMapFlags::READ));
        assert!(vfio_flags.contains(VfioDmaMapFlags::WRITE));
        assert!(vfio_flags.contains(VfioDmaMapFlags::P2P_BAR_PEER));

        assert_eq!(NumaNodeMask::from_node_id(-1).as_u64(), 0);
        assert_eq!(NumaNodeMask::from_node_id(64).as_u64(), 0);
        let nmask = NumaNodeMask::from_node_id(1);
        assert!(nmask.contains_node(1));
        assert!(!nmask.contains_node(0));
        assert!(!nmask.contains_node(64));
        assert_eq!(u64::from(nmask), 2);
        assert_eq!(NumaNodeMask::from(2_u64), nmask);
        assert_ne!(nmask.to_string(), "");

        assert_eq!(
            NumaMemoryPolicyKind::default(),
            NumaMemoryPolicyKind::DefaultLocal
        );
        for raw_np in 0_u8..=3 {
            let np = NumaMemoryPolicyKind::from_raw(raw_np);
            assert!(np.as_raw() <= 2);
            assert_ne!(np.to_string(), "");
            assert_ne!(format!("{np:?}"), "");
        }

        assert!(NvmeDirectBlockOffset::new_block_aligned(512).is_err());
        let nvme_off = NvmeDirectBlockOffset::new_block_aligned(8192)
            .unwrap_or(NvmeDirectBlockOffset(0))
            + NvmeDirectBlockOffset(4096)
            - NvmeDirectBlockOffset(4096);
        assert_eq!(nvme_off.as_u64(), 8192);
        assert_eq!(u64::from(nvme_off), 8192);
        assert_eq!(NvmeDirectBlockOffset::from(8192_u64), nvme_off);
        assert_ne!(nvme_off.to_string(), "");

        let uslot = IoUringFixedBufferSlot::from(5_u16);
        assert_eq!(uslot.as_u16(), 5);
        assert_eq!(u16::from(uslot), 5);
        assert_eq!(uslot.to_string(), "uring_buf_5");

        let db_flags = DmaBufPeerAttachmentFlags::BAR2_EXPORT
            | DmaBufPeerAttachmentFlags::NVME_P2P_READ
            | DmaBufPeerAttachmentFlags::RDMA_NIC_MR
            | DmaBufPeerAttachmentFlags::IOMMU_COHERENT;
        assert!(db_flags.contains(DmaBufPeerAttachmentFlags::NVME_P2P_READ));
        assert!(db_flags.contains(DmaBufPeerAttachmentFlags::RDMA_NIC_MR));

        assert_eq!(
            PcieP2pDistanceClass::default(),
            PcieP2pDistanceClass::CrossSocketHostBounceRequired
        );
        assert!(PcieP2pDistanceClass::SamePciSwitchAcsCleared.supports_direct_bar2_p2p());
        assert!(PcieP2pDistanceClass::SameRootComplexPeer.supports_direct_bar2_p2p());
        assert!(!PcieP2pDistanceClass::CrossSocketHostBounceRequired.supports_direct_bar2_p2p());
        for raw_p2p in 0_u8..=3 {
            let cls = PcieP2pDistanceClass::from_raw(raw_p2p);
            assert!(cls.as_raw() <= 2);
            assert_ne!(cls.to_string(), "");
        }
        assert!(DmaBufFd::new_valid(-1).is_err());
        assert_eq!(DmaBufFd::new_valid(7).map(DmaBufFd::as_raw_fd), Ok(7));

        assert!(PcieAcsCapabilityFlags::empty().permits_direct_switch_p2p());
        assert!(PcieAcsCapabilityFlags::SOURCE_VALIDATION.permits_direct_switch_p2p());
        assert!(!PcieAcsCapabilityFlags::P2P_REQUEST_REDIRECT.permits_direct_switch_p2p());
        assert!(
            (PcieAcsCapabilityFlags::P2P_REQUEST_REDIRECT
                | PcieAcsCapabilityFlags::DIRECT_TRANSLATED_P2P)
                .permits_direct_switch_p2p()
        );

        let cmb = NvmeCmbBarOffset::from(0x4000_u64) + NvmeCmbBarOffset(16) - NvmeCmbBarOffset(16);
        assert_eq!(cmb.as_u64(), 0x4000);
        assert_eq!(u64::from(cmb), 0x4000);
        assert_eq!(cmb.to_string(), "nvme_cmb+0x4000");

        assert!(IoUringQueueDepth::new(0).is_err());
        assert!(IoUringQueueDepth::new(3).is_err());
        assert!(IoUringQueueDepth::new(8192).is_err());
        let qd = IoUringQueueDepth::new(64).unwrap_or(IoUringQueueDepth(1));
        assert_eq!(qd.as_u16(), 64);
        assert_eq!(u16::from(qd), 64);
        assert_eq!(IoUringQueueDepth::from(64_u16), qd);
        assert_eq!(qd.to_string(), "uring_qd_64");

        assert_eq!(IoUringPollMode::default(), IoUringPollMode::InterruptDriven);
        for raw_pm in 0_u8..=3 {
            let pm = IoUringPollMode::from_raw(raw_pm);
            assert!(pm.as_raw() <= 2);
            assert_ne!(pm.to_string(), "");
        }

        assert!(SafetensorsHeaderByteLen::new_checked("bad.safetensors", 0).is_err());
        assert!(
            SafetensorsHeaderByteLen::new_checked(
                "bad.safetensors",
                SafetensorsHeaderByteLen::MAX_HEADER_BYTES + 1
            )
            .is_err()
        );
        let shdr = SafetensorsHeaderByteLen::new_checked("ok.safetensors", 256)
            .unwrap_or(SafetensorsHeaderByteLen(1));
        assert_eq!(shdr.as_u64(), 256);
        assert_eq!(u64::from(shdr), 256);
        assert_eq!(SafetensorsHeaderByteLen::from(256_u64), shdr);
        assert_ne!(shdr.to_string(), "");

        assert!(
            CheckpointTensorByteSpan::new_checked("ok.safetensors", shdr, "w", 64, 32, 128)
                .is_err()
        );
        assert!(
            CheckpointTensorByteSpan::new_checked("ok.safetensors", shdr, "w", 0, 256, 128)
                .is_err()
        );
        let span = CheckpointTensorByteSpan::new_checked("ok.safetensors", shdr, "w", 0, 128, 128)
            .unwrap_or(CheckpointTensorByteSpan { start: 0, end: 0 });
        assert_eq!(span.byte_len(), 128);
        assert_eq!(span.to_string(), "[0..128)");

        assert_eq!(
            CheckpointShardPlacementSpec::default(),
            CheckpointShardPlacementSpec::ReplicatedAllChips
        );
        for raw_sp in 0_u8..=3 {
            let sp = CheckpointShardPlacementSpec::from_raw(raw_sp);
            assert!(sp.as_raw() <= 2);
            assert_ne!(sp.to_string(), "");
        }

        let lk = IbverbsLkey::from(0x1234_5678_u32);
        let rk = IbverbsRkey::from(0x8765_4321_u32);
        assert_eq!(lk.as_u32(), 0x1234_5678);
        assert_eq!(u32::from(lk), 0x1234_5678);
        assert_eq!(IbverbsLkey::default().as_u32(), 0);
        assert_ne!(lk.to_string(), "");
        assert_eq!(rk.as_u32(), 0x8765_4321);
        assert_eq!(u32::from(rk), 0x8765_4321);
        assert_eq!(IbverbsRkey::default().as_u32(), 0);
        assert_ne!(rk.to_string(), "");

        let rdma_acc = RdmaDmaBufAccessFlags::LOCAL_WRITE
            | RdmaDmaBufAccessFlags::REMOTE_WRITE
            | RdmaDmaBufAccessFlags::REMOTE_READ
            | RdmaDmaBufAccessFlags::RELAXED_ORDERING;
        assert!(rdma_acc.contains(RdmaDmaBufAccessFlags::RELAXED_ORDERING));
        assert!(RdmaDmaBufAccessFlags::default().is_empty());

        assert_eq!(
            Bar2WriteCombineMode::default(),
            Bar2WriteCombineMode::NonTemporalSimdStream64B
        );
        for raw_wc in 0_u8..=2 {
            let wc = Bar2WriteCombineMode::from_raw(raw_wc);
            assert!(wc.as_raw() <= 1);
            assert_ne!(wc.to_string(), "");
        }

        let ocdbt_root = OcdbtBtreeRootOffset::from(4096_u64) + OcdbtBtreeRootOffset(64)
            - OcdbtBtreeRootOffset(64);
        assert_eq!(ocdbt_root.as_u64(), 4096);
        assert_eq!(u64::from(ocdbt_root), 4096);
        assert_eq!(OcdbtBtreeRootOffset::default().as_u64(), 0);
        assert_eq!(ocdbt_root.to_string(), "ocdbt_root+0x1000");

        assert!(OcdbtChunkByteSpan::new_checked("m", "w", 0, u64::MAX, 4, 1024).is_err());
        assert!(OcdbtChunkByteSpan::new_checked("m", "w", 0, 16, 0, 1024).is_err());
        assert!(OcdbtChunkByteSpan::new_checked("m", "w", 0, 512, 1024, 1024).is_err());
        let ospan = OcdbtChunkByteSpan::new_checked("m", "w", 0, 64, 128, 1024).unwrap_or(
            OcdbtChunkByteSpan {
                offset: 0,
                length: 0,
            },
        );
        assert_eq!(ospan.end_offset(), 192);
        assert_eq!(ospan.to_string(), "ocdbt_chunk[64..+128)");

        assert!(ZarrV3ChunkGridShape::new_checked("m", "w", 0, 16).is_err());
        assert!(ZarrV3ChunkGridShape::new_checked("m", "w", 16, 0).is_err());
        assert!(ZarrV3ChunkGridShape::new_checked("m", "w", usize::MAX, 2).is_err());
        let zgrid =
            ZarrV3ChunkGridShape::new_checked("m", "w", 64, 128).unwrap_or(ZarrV3ChunkGridShape {
                chunk_rows: 1,
                chunk_cols: 1,
            });
        assert_eq!(zgrid.elements_per_chunk(), 8192);
        assert_eq!(zgrid.to_string(), "zarr_chunk(64x128)");
    }
}
