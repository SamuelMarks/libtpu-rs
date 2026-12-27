//! `PCIe` `Bus:Device.Function` slots, BAR indices, Linux VFIO/Gasket descriptors, and hugepage staging primitives.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Add, Display, From, Into, Sub};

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
    ///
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
        let ext_id: Option<(u64, u64)> = None;
        #[cfg(not(unix))]
        let self_id: Option<(u64, u64)> = None;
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
        /// Peer-to-peer `PCIe` BAR2 aperture mapping (`1 << 2`).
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
