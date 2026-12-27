//! Strongly-typed real-silicon kernel descriptors, physical MMIO/HBM addresses, and hardware ISA words.
//!
//! Eliminates primitive obsession across Linux `VFIO` (`0x3B`), `Gasket` (`0xDC`), `PCIe` config-space
//! command flags, physical BAR0/BAR2/GCSR/HBM/IOVA memory offsets, HIB DMA rings, `SyncFlag` files,
//! and generation-specific `DeepSea` VLIW machine-bundle byte arrays (`Jellyfish`, `Pufferfish`,
//! `Viperfish`, `Ghostlite`, and `Ironwood`).

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Add, Display, From, Into, Sub};
use num_enum::{IntoPrimitive, TryFromPrimitive};

/// Exact unpacked hardware VLIW bundle byte width for `Jellyfish` / `Dragonfish` (`TPU v2` / `v3`, `41` bytes).
pub const JELLYFISH_BUNDLE_SIZE_BYTES: usize = 41;

/// Exact HBM-stored hardware VLIW bundle byte width for `Jellyfish` / `Dragonfish` (`41` bytes + `0x55` check byte = `42` bytes).
pub const JELLYFISH_HBM_BUNDLE_SIZE_BYTES: usize = 42;

/// Exact unpacked hardware VLIW bundle byte width for `Pufferfish` (`TPU v4` / `v4lite`, `51` bytes).
pub const PUFFERFISH_BUNDLE_SIZE_BYTES: usize = 51;

/// Exact unpacked hardware VLIW bundle byte width for `Viperfish` (`TPU v5e` / `v5p`, `64` bytes).
pub const VIPERFISH_BUNDLE_SIZE_BYTES: usize = 64;

/// Exact unpacked hardware VLIW bundle byte width for `Ghostlite` / Trillium (`TPU v6e`, `64` bytes).
pub const GHOSTLITE_BUNDLE_SIZE_BYTES: usize = 64;

/// Exact unpacked hardware VLIW bundle byte width for `Ghostfish` / Ironwood (`TPU7x` / `6acc60406`, `64` bytes).
pub const IRONWOOD_BUNDLE_SIZE_BYTES: usize = 64;

/// Macro implementing checked `checked_add` and `checked_sub` returning [`LibTpuResult`] for unsigned newtypes.
macro_rules! impl_checked_silicon_arith {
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

/// Macro implementing validated non-negative POSIX file-descriptor newtypes (`>= 0`).
macro_rules! impl_validated_fd_newtype {
    ($ty:ident, $param:literal, $prefix:literal) => {
        impl $ty {
            /// Validates a non-negative Linux kernel file descriptor (`>= 0`).
            ///
            /// # Arguments
            ///
            /// * `raw_fd` - Raw POSIX file descriptor returned by `open` or `ioctl`.
            ///
            /// # Errors
            ///
            /// Returns [`LibTpuError::InvalidArgument`] if `raw_fd < 0`.
            pub fn new(raw_fd: i32) -> LibTpuResult<Self> {
                if raw_fd < 0 {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: $param,
                        reason: format!("invalid negative file descriptor {raw_fd}"),
                    });
                }
                Ok(Self(raw_fd))
            }

            /// Returns the underlying raw 32-bit POSIX file descriptor.
            #[must_use]
            pub const fn as_raw_fd(self) -> i32 {
                self.0
            }
        }

        impl TryFrom<i64> for $ty {
            type Error = LibTpuError;

            fn try_from(value: i64) -> LibTpuResult<Self> {
                let raw = i32::try_from(value)
                    .map_err(|_| LibTpuError::NumericOverflow { context: $prefix })?;
                Self::new(raw)
            }
        }
    };
}

/// Linux `/dev/vfio/vfio` IOMMU container file descriptor (`VfioContainerFd`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("vfio_container_fd({_0})")]
pub struct VfioContainerFd(pub i32);

/// Linux `/dev/vfio/<group>` IOMMU group file descriptor (`VfioGroupFd`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("vfio_group_fd({_0})")]
pub struct VfioGroupFd(pub i32);

/// Linux `VFIO_GROUP_GET_DEVICE_FD` per-chip `PCIe` endpoint file descriptor (`VfioDeviceFd`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("vfio_device_fd({_0})")]
pub struct VfioDeviceFd(pub i32);

/// Linux `/dev/accel<N>` Gasket kernel driver file descriptor (`GasketDeviceFd`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("gasket_device_fd({_0})")]
pub struct GasketDeviceFd(pub i32);

impl_validated_fd_newtype!(VfioContainerFd, "vfio_container_fd", "VfioContainerFd");
impl_validated_fd_newtype!(VfioGroupFd, "vfio_group_fd", "VfioGroupFd");
impl_validated_fd_newtype!(VfioDeviceFd, "vfio_device_fd", "VfioDeviceFd");
impl_validated_fd_newtype!(GasketDeviceFd, "gasket_device_fd", "GasketDeviceFd");

/// Hardware `PCIe` MSI-X interrupt vector index (`MsixVectorIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("msix_vec({_0})")]
pub struct MsixVectorIndex(pub u32);

impl TryFrom<usize> for MsixVectorIndex {
    type Error = LibTpuError;

    fn try_from(value: usize) -> LibTpuResult<Self> {
        u32::try_from(value)
            .map(Self)
            .map_err(|_| LibTpuError::NumericOverflow {
                context: "MsixVectorIndex",
            })
    }
}

/// Canonical Linux `VFIO_PCI_*_REGION_INDEX` enumeration (`VfioPciRegionKind`).
#[repr(u32)]
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Display,
    IntoPrimitive,
    TryFromPrimitive,
)]
pub enum VfioPciRegionKind {
    /// `VFIO_PCI_BAR0_REGION_INDEX` (`0`).
    #[display("BAR0")]
    Bar0 = 0,
    /// `VFIO_PCI_BAR1_REGION_INDEX` (`1`).
    #[display("BAR1")]
    Bar1 = 1,
    /// `VFIO_PCI_BAR2_REGION_INDEX` (`2`).
    #[display("BAR2")]
    Bar2 = 2,
    /// `VFIO_PCI_BAR3_REGION_INDEX` (`3`).
    #[display("BAR3")]
    Bar3 = 3,
    /// `VFIO_PCI_BAR4_REGION_INDEX` (`4`).
    #[display("BAR4")]
    Bar4 = 4,
    /// `VFIO_PCI_BAR5_REGION_INDEX` (`5`).
    #[display("BAR5")]
    Bar5 = 5,
    /// `VFIO_PCI_ROM_REGION_INDEX` (`6`).
    #[display("ROM")]
    Rom = 6,
    /// `VFIO_PCI_CONFIG_REGION_INDEX` (`7`).
    #[display("PCI_CONFIG")]
    PciConfig = 7,
    /// `VFIO_PCI_VGA_REGION_INDEX` (`8`).
    #[display("VGA")]
    Vga = 8,
}

/// Strongly-typed Linux `VFIO_DEVICE_GET_REGION_INFO` region index (`VfioRegionIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("vfio_region({_0})")]
pub struct VfioRegionIndex(pub u32);

impl VfioRegionIndex {
    /// `VFIO_PCI_BAR0_REGION_INDEX` (`0`).
    pub const BAR0: Self = Self(0);
    /// `VFIO_PCI_BAR2_REGION_INDEX` (`2`).
    pub const BAR2: Self = Self(2);
    /// `VFIO_PCI_BAR4_REGION_INDEX` (`4`).
    pub const BAR4: Self = Self(4);
    /// `VFIO_PCI_CONFIG_REGION_INDEX` (`7`).
    pub const PCI_CONFIG: Self = Self(7);

    /// Converts this [`VfioRegionIndex`] into its standard [`VfioPciRegionKind`] if within `0..=8`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `self.0 > 8`.
    pub fn to_pci_region_kind(self) -> LibTpuResult<VfioPciRegionKind> {
        VfioPciRegionKind::try_from(self.0).map_err(|_| LibTpuError::InvalidArgument {
            parameter: "vfio_region_index",
            reason: format!("unknown VFIO PCI region index {}", self.0),
        })
    }
}

impl From<VfioPciRegionKind> for VfioRegionIndex {
    fn from(kind: VfioPciRegionKind) -> Self {
        Self(u32::from(kind))
    }
}

impl TryFrom<usize> for VfioRegionIndex {
    type Error = LibTpuError;

    fn try_from(value: usize) -> LibTpuResult<Self> {
        u32::try_from(value)
            .map(Self)
            .map_err(|_| LibTpuError::NumericOverflow {
                context: "VfioRegionIndex",
            })
    }
}

bitflags::bitflags! {
    /// Standard `PCIe` Configuration Space Command Register (`offset 0x04`) bitflags (`PcieCommandRegFlags`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PcieCommandRegFlags: u16 {
        /// `PCI_COMMAND_IO` (`0x0001`): Respond to I/O Space accesses.
        const IO_SPACE = 1 << 0;
        /// `PCI_COMMAND_MEMORY` (`0x0002`): Respond to BAR Memory Space MMIO accesses.
        const MEMORY_SPACE = 1 << 1;
        /// `PCI_COMMAND_MASTER` (`0x0004`): Enable upstream Bus-Master `PCIe` DMA TLPs.
        const BUS_MASTER = 1 << 2;
        /// `PCI_COMMAND_PARITY` (`0x0040`): Enable parity error response.
        const PARITY_ERROR_RESPONSE = 1 << 6;
        /// `PCI_COMMAND_SERR` (`0x0100`): Enable `SERR#` driver reporting.
        const SERR_ENABLE = 1 << 8;
        /// `PCI_COMMAND_INTX_DISABLE` (`0x0400`): Disable legacy `INTx` assertion when MSI-X is active.
        const INTX_DISABLE = 1 << 10;
        /// Canonical Cloud TPU VFIO DMA enablement mask (`MEMORY_SPACE | BUS_MASTER`).
        const MEMORY_AND_BUS_MASTER = Self::MEMORY_SPACE.bits() | Self::BUS_MASTER.bits();
    }
}

/// Physical `PCIe` BAR0 MMIO byte offset (`Bar0MmioOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("bar0+{_0:#010x}")]
pub struct Bar0MmioOffset(pub u64);

/// Physical `PCIe` BAR2 MMIO byte offset (`Bar2MmioOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("bar2+{_0:#010x}")]
pub struct Bar2MmioOffset(pub u64);

/// Physical Global Control & Status Register (`GCSR`) byte address (`GcsrPhysicalAddr`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("gcsr@{_0:#010x}")]
pub struct GcsrPhysicalAddr(pub u64);

/// Physical on-package TPU `HBM` byte address (`PhysicalHbmAddr`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hbm@{_0:#014x}")]
pub struct PhysicalHbmAddr(pub u64);

/// Firmware/runtime reserved high-`HBM` 32-bit word offset (`ReservedHbmWordOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hbm_word+{_0}")]
pub struct ReservedHbmWordOffset(pub u64);

impl ReservedHbmWordOffset {
    /// Converts this 32-bit word offset into a checked [`PhysicalHbmAddr`] byte address (`word * 4`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::NumericOverflow`] if `self.0 * 4` overflows `u64`.
    pub const fn to_physical_hbm_addr(self) -> LibTpuResult<PhysicalHbmAddr> {
        match self.0.checked_mul(4) {
            Some(bytes) => Ok(PhysicalHbmAddr(bytes)),
            None => Err(LibTpuError::NumericOverflow {
                context: "ReservedHbmWordOffset::to_physical_hbm_addr",
            }),
        }
    }
}

/// IOMMU-mapped host-to-device DMA I/O Virtual Address (`HardwareIova`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("iova@{_0:#014x}")]
pub struct HardwareIova(pub u64);

impl HardwareIova {
    /// Validates that `iova` is aligned to a `4096`-byte Linux IOMMU base page boundary.
    ///
    /// # Arguments
    ///
    /// * `iova` - Candidate 64-bit I/O virtual address.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DmaAlignmentError`] if `(iova & 0xFFF) != 0`.
    pub const fn new_page_aligned(iova: u64) -> LibTpuResult<Self> {
        if (iova & 0xFFF) != 0 {
            return Err(LibTpuError::DmaAlignmentError {
                address: iova,
                required_alignment: 4096,
            });
        }
        Ok(Self(iova))
    }
}

/// Type alias for [`Bar0MmioOffset`] (`Bar0Offset`).
pub type Bar0Offset = Bar0MmioOffset;

/// Type alias for [`Bar2MmioOffset`] (`Bar2Offset`).
pub type Bar2Offset = Bar2MmioOffset;

/// Type alias for [`GcsrPhysicalAddr`] (`GcsrRegAddr`).
pub type GcsrRegAddr = GcsrPhysicalAddr;

/// Type alias for [`PhysicalHbmAddr`] (`PhysicalHbmOffset`).
pub type PhysicalHbmOffset = PhysicalHbmAddr;

/// 64-bit packed hardware VLIW slot/instruction machine word (`HardwareVliwWord64`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into)]
#[display("{_0:#018x}")]
pub struct HardwareVliwWord64(pub u64);

impl HardwareVliwWord64 {
    /// Extracts a `bit_width`-bit unsigned field starting at `bit_offset` (`0..64`).
    ///
    /// # Arguments
    ///
    /// * `bit_offset` - Zero-based least-significant bit offset within the 64-bit word.
    /// * `bit_width` - Width of the bitfield in bits (`1..=64`, `bit_offset + bit_width <= 64`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `bit_width == 0` or `bit_offset + bit_width > 64`.
    pub fn extract_bits(self, bit_offset: u32, bit_width: u32) -> LibTpuResult<u64> {
        if bit_width == 0 || bit_offset.saturating_add(bit_width) > 64 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "bitfield_range",
                reason: format!(
                    "invalid VLIW bit range [{bit_offset}..+{bit_width}] in 64-bit word"
                ),
            });
        }
        let shifted = self.0 >> bit_offset;
        let mask = if bit_width == 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        Ok(shifted & mask)
    }

    /// Inserts `value` into `[bit_offset .. bit_offset + bit_width)` returning the updated [`HardwareVliwWord64`].
    ///
    /// # Arguments
    ///
    /// * `bit_offset` - Zero-based least-significant bit offset within the 64-bit word.
    /// * `bit_width` - Width of the bitfield in bits (`1..=64`, `bit_offset + bit_width <= 64`).
    /// * `value` - Unsigned field value that must fit within `bit_width` bits.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if the range exceeds 64 bits or `value` overflows `bit_width`.
    pub fn with_inserted_bits(
        self,
        bit_offset: u32,
        bit_width: u32,
        value: u64,
    ) -> LibTpuResult<Self> {
        if bit_width == 0 || bit_offset.saturating_add(bit_width) > 64 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "bitfield_range",
                reason: format!(
                    "invalid VLIW bit range [{bit_offset}..+{bit_width}] in 64-bit word"
                ),
            });
        }
        let mask = if bit_width == 64 {
            u64::MAX
        } else {
            (1_u64 << bit_width) - 1
        };
        if (value & !mask) != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "bitfield_value",
                reason: format!("value {value:#x} exceeds {bit_width}-bit mask {mask:#x}"),
            });
        }
        let cleared = self.0 & !(mask << bit_offset);
        Ok(Self(cleared | ((value & mask) << bit_offset)))
    }

    /// Computes the 1-bit even-parity check bit (`0` or `1`) over all 64 bits of `self`.
    #[must_use]
    pub const fn even_parity_bit(self) -> u8 {
        (self.0.count_ones() & 1) as u8
    }
}

/// Macro generating fixed-width `#[repr(transparent)]` generation VLIW bundle byte newtypes.
macro_rules! impl_bundle_bytes_newtype {
    ($ty:ident, $len:expr, $label:literal) => {
        impl $ty {
            /// Exact hardware VLIW bundle byte length (`BundleSizeBytes` in `libtpu.so`).
            pub const BYTE_LEN: usize = $len;

            /// Constructs a zero-initialized hardware bundle of [`Self::BYTE_LEN`] bytes.
            #[must_use]
            pub const fn zeroed() -> Self {
                Self([0_u8; $len])
            }

            /// Borrows the underlying `[u8; Self::BYTE_LEN]` slice.
            #[must_use]
            pub const fn as_slice(&self) -> &[u8] {
                &self.0
            }
        }

        impl TryFrom<&[u8]> for $ty {
            type Error = LibTpuError;

            fn try_from(bytes: &[u8]) -> LibTpuResult<Self> {
                if bytes.len() != $len {
                    return Err(LibTpuError::BufferSizeMismatch {
                        expected_bytes: $len,
                        actual_bytes: bytes.len(),
                    });
                }
                let mut arr = [0_u8; $len];
                arr.copy_from_slice(bytes);
                Ok(Self(arr))
            }
        }

        impl core::fmt::Display for $ty {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "{}({}B)", $label, $len)
            }
        }
    };
}

/// Authentic `41`-byte `Jellyfish` / `Dragonfish` (`TPU v2` / `v3`) `TensorCore` VLIW bundle (`JellyfishBundleBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into)]
pub struct JellyfishBundleBytes(pub [u8; JELLYFISH_BUNDLE_SIZE_BYTES]);

/// Authentic `51`-byte `Pufferfish` (`TPU v4` / `v4lite`) `TensorCore` VLIW bundle (`PufferfishBundleBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into)]
pub struct PufferfishBundleBytes(pub [u8; PUFFERFISH_BUNDLE_SIZE_BYTES]);

/// Authentic `64`-byte `Viperfish` (`TPU v5e` / `v5p`) `TensorCore` VLIW bundle (`ViperfishBundleBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into)]
pub struct ViperfishBundleBytes(pub [u8; VIPERFISH_BUNDLE_SIZE_BYTES]);

/// Authentic `64`-byte `Ghostlite` / Trillium (`TPU v6e`) `TensorCore` VLIW bundle (`GhostliteBundleBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into)]
pub struct GhostliteBundleBytes(pub [u8; GHOSTLITE_BUNDLE_SIZE_BYTES]);

/// Authentic `64`-byte `Ghostfish` / Ironwood (`TPU7x` / `6acc60406`) `TensorCore` VLIW bundle (`IronwoodBundleBytes`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into)]
pub struct IronwoodBundleBytes(pub [u8; IRONWOOD_BUNDLE_SIZE_BYTES]);

impl_bundle_bytes_newtype!(
    JellyfishBundleBytes,
    JELLYFISH_BUNDLE_SIZE_BYTES,
    "jxc_bundle"
);
impl_bundle_bytes_newtype!(
    PufferfishBundleBytes,
    PUFFERFISH_BUNDLE_SIZE_BYTES,
    "pxc_bundle"
);
impl_bundle_bytes_newtype!(
    ViperfishBundleBytes,
    VIPERFISH_BUNDLE_SIZE_BYTES,
    "vxc_bundle"
);
impl_bundle_bytes_newtype!(
    GhostliteBundleBytes,
    GHOSTLITE_BUNDLE_SIZE_BYTES,
    "glc_bundle"
);
impl_bundle_bytes_newtype!(
    IronwoodBundleBytes,
    IRONWOOD_BUNDLE_SIZE_BYTES,
    "gfc_bundle"
);

/// Hardware on-chip `SyncFlag` register identifier (`HardwareSyncFlagId`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hw_sflag({_0})")]
pub struct HardwareSyncFlagId(pub u32);

/// Hardware `completion_state_sync_flag_word_offset` in `SyncFlag` SRAM (`CompletionSyncFlagWordOffset`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("completion_sflag_word({_0})")]
pub struct CompletionSyncFlagWordOffset(pub u32);

/// Host Interface Block (`HIB`) hardware DMA / host-command queue index (`HibQueueIndex`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_q({_0})")]
pub struct HibQueueIndex(pub u16);

/// Host Interface Block (`HIB`) hardware descriptor-ring consumer head pointer (`HibRingHead`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_head({_0})")]
pub struct HibRingHead(pub u64);

/// Host Interface Block (`HIB`) hardware descriptor-ring producer tail pointer (`HibRingTail`).
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("hib_tail({_0})")]
pub struct HibRingTail(pub u64);

impl_checked_silicon_arith!(
    MsixVectorIndex,
    VfioRegionIndex,
    Bar0MmioOffset,
    Bar2MmioOffset,
    GcsrPhysicalAddr,
    PhysicalHbmAddr,
    ReservedHbmWordOffset,
    HardwareIova,
    HardwareSyncFlagId,
    CompletionSyncFlagWordOffset,
    HibQueueIndex,
    HibRingHead,
    HibRingTail,
);

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    type TestResult = LibTpuResult<()>;

    #[test]
    fn test_kernel_fds_msix_vfio_regions_and_pcie_cmd_flags() -> TestResult {
        let cfd = VfioContainerFd::new(3)?;
        let gfd = VfioGroupFd::try_from(4_i64)?;
        let dfd = VfioDeviceFd::try_from(5_i64)?;
        let afd = GasketDeviceFd::try_from(6_i64)?;
        assert_eq!(cfd.as_raw_fd(), 3);
        assert_eq!(gfd.as_raw_fd(), 4);
        assert_eq!(dfd.as_raw_fd(), 5);
        assert_eq!(afd.as_raw_fd(), 6);
        assert_eq!(i32::from(VfioContainerFd::from(7)), 7);
        assert_ne!(cfd.to_string(), "");
        assert_ne!(gfd.to_string(), "");
        assert_ne!(dfd.to_string(), "");
        assert_ne!(afd.to_string(), "");

        assert!(VfioContainerFd::new(-1).is_err());
        assert!(VfioGroupFd::new(-2).is_err());
        assert!(VfioDeviceFd::new(-3).is_err());
        assert!(GasketDeviceFd::new(-4).is_err());
        assert!(VfioContainerFd::try_from(i64::MAX).is_err());
        assert!(VfioGroupFd::try_from(i64::MIN).is_err());
        assert!(VfioDeviceFd::try_from(i64::MAX).is_err());
        assert!(GasketDeviceFd::try_from(i64::MAX).is_err());

        let vec_idx = MsixVectorIndex::try_from(12_usize)?;
        assert_eq!(
            vec_idx
                .checked_add(MsixVectorIndex(3))?
                .checked_sub(MsixVectorIndex(5))?,
            MsixVectorIndex(10)
        );
        assert!(
            MsixVectorIndex(u32::MAX)
                .checked_add(MsixVectorIndex(1))
                .is_err()
        );
        assert!(MsixVectorIndex(0).checked_sub(MsixVectorIndex(1)).is_err());
        assert!(MsixVectorIndex::try_from(usize::MAX).is_err());
        assert_ne!(vec_idx.to_string(), "");

        for raw in 0_u32..=8 {
            let ridx = VfioRegionIndex::try_from(raw as usize)?;
            let kind = ridx.to_pci_region_kind()?;
            assert_eq!(VfioRegionIndex::from(kind), ridx);
            assert_ne!(kind.to_string(), "");
        }
        assert_eq!(
            VfioRegionIndex::BAR0.to_pci_region_kind()?,
            VfioPciRegionKind::Bar0
        );
        assert_eq!(
            VfioRegionIndex::BAR2.to_pci_region_kind()?,
            VfioPciRegionKind::Bar2
        );
        assert_eq!(
            VfioRegionIndex::BAR4.to_pci_region_kind()?,
            VfioPciRegionKind::Bar4
        );
        assert_eq!(
            VfioRegionIndex::PCI_CONFIG.to_pci_region_kind()?,
            VfioPciRegionKind::PciConfig
        );
        assert!(VfioRegionIndex(99).to_pci_region_kind().is_err());
        assert!(VfioRegionIndex::try_from(usize::MAX).is_err());
        assert_eq!(
            VfioRegionIndex(2)
                .checked_add(VfioRegionIndex(2))?
                .checked_sub(VfioRegionIndex(1))?,
            VfioRegionIndex(3)
        );
        assert!(
            VfioRegionIndex(u32::MAX)
                .checked_add(VfioRegionIndex(1))
                .is_err()
        );
        assert!(VfioRegionIndex(0).checked_sub(VfioRegionIndex(1)).is_err());
        assert_ne!(VfioRegionIndex::BAR0.to_string(), "");

        let cmd = PcieCommandRegFlags::MEMORY_AND_BUS_MASTER | PcieCommandRegFlags::INTX_DISABLE;
        assert!(cmd.contains(PcieCommandRegFlags::MEMORY_SPACE));
        assert!(cmd.contains(PcieCommandRegFlags::BUS_MASTER));
        assert!(!cmd.contains(PcieCommandRegFlags::IO_SPACE));
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_physical_mmio_hbm_iova_and_vliw_bundle_newtypes() -> TestResult {
        let b0: Bar0Offset = Bar0MmioOffset(0x1_0000).checked_add(Bar0MmioOffset(8))?;
        assert_eq!(b0.checked_sub(Bar0MmioOffset(8))?, Bar0MmioOffset(0x1_0000));
        assert!(
            Bar0MmioOffset(u64::MAX)
                .checked_add(Bar0MmioOffset(1))
                .is_err()
        );
        assert!(Bar0MmioOffset(0).checked_sub(Bar0MmioOffset(1)).is_err());

        let b2: Bar2Offset = Bar2MmioOffset(0x0403_A018).checked_add(Bar2MmioOffset(0x40))?;
        assert_eq!(
            b2.checked_sub(Bar2MmioOffset(0x40))?,
            Bar2MmioOffset(0x0403_A018)
        );
        assert!(
            Bar2MmioOffset(u64::MAX)
                .checked_add(Bar2MmioOffset(1))
                .is_err()
        );
        assert!(Bar2MmioOffset(0).checked_sub(Bar2MmioOffset(1)).is_err());

        let gcsr: GcsrRegAddr = GcsrPhysicalAddr(0xC220_2018).checked_add(GcsrPhysicalAddr(8))?;
        assert_eq!(
            gcsr.checked_sub(GcsrPhysicalAddr(8))?,
            GcsrPhysicalAddr(0xC220_2018)
        );
        assert!(
            GcsrPhysicalAddr(u64::MAX)
                .checked_add(GcsrPhysicalAddr(1))
                .is_err()
        );
        assert!(
            GcsrPhysicalAddr(0)
                .checked_sub(GcsrPhysicalAddr(1))
                .is_err()
        );

        let rword = ReservedHbmWordOffset(3_187_408_896);
        let hbm: PhysicalHbmOffset = rword.to_physical_hbm_addr()?;
        assert_eq!(hbm, PhysicalHbmAddr(12_749_635_584));
        assert_eq!(
            hbm.checked_add(PhysicalHbmAddr(64))?
                .checked_sub(PhysicalHbmAddr(64))?,
            hbm
        );
        assert!(
            PhysicalHbmAddr(u64::MAX)
                .checked_add(PhysicalHbmAddr(1))
                .is_err()
        );
        assert!(PhysicalHbmAddr(0).checked_sub(PhysicalHbmAddr(1)).is_err());
        assert_eq!(
            rword
                .checked_add(ReservedHbmWordOffset(4))?
                .checked_sub(ReservedHbmWordOffset(4))?,
            rword
        );
        assert!(
            ReservedHbmWordOffset(u64::MAX)
                .checked_add(ReservedHbmWordOffset(1))
                .is_err()
        );
        assert!(
            ReservedHbmWordOffset(0)
                .checked_sub(ReservedHbmWordOffset(1))
                .is_err()
        );
        assert!(
            ReservedHbmWordOffset(u64::MAX)
                .to_physical_hbm_addr()
                .is_err()
        );

        let iova = HardwareIova::new_page_aligned(0x0040_0000)?;
        assert_eq!(
            iova.checked_add(HardwareIova(0x1000))?
                .checked_sub(HardwareIova(0x1000))?,
            iova
        );
        assert!(HardwareIova::new_page_aligned(0x1003).is_err());
        assert!(HardwareIova(u64::MAX).checked_add(HardwareIova(1)).is_err());
        assert!(HardwareIova(0).checked_sub(HardwareIova(1)).is_err());

        let w0 = HardwareVliwWord64(0)
            .with_inserted_bits(0, 8, 0x55)?
            .with_inserted_bits(8, 12, 0xABC)?
            .with_inserted_bits(0, 64, 0x0123_4567_89AB_CDEF)?;
        assert_eq!(w0.extract_bits(0, 64)?, 0x0123_4567_89AB_CDEF);
        assert_eq!(w0.extract_bits(0, 8)?, 0xEF);
        assert!(w0.even_parity_bit() <= 1);
        assert!(w0.extract_bits(0, 0).is_err());
        assert!(w0.extract_bits(60, 8).is_err());
        assert!(w0.with_inserted_bits(0, 0, 0).is_err());
        assert!(w0.with_inserted_bits(60, 8, 1).is_err());
        assert!(w0.with_inserted_bits(0, 4, 0xFF).is_err());

        let jf = JellyfishBundleBytes::zeroed();
        let pf = PufferfishBundleBytes::zeroed();
        let vf = ViperfishBundleBytes::zeroed();
        let gl = GhostliteBundleBytes::zeroed();
        let iw = IronwoodBundleBytes::zeroed();
        assert_eq!(JellyfishBundleBytes::try_from(jf.as_slice())?, jf);
        assert_eq!(PufferfishBundleBytes::try_from(pf.as_slice())?, pf);
        assert_eq!(ViperfishBundleBytes::try_from(vf.as_slice())?, vf);
        assert_eq!(GhostliteBundleBytes::try_from(gl.as_slice())?, gl);
        assert_eq!(IronwoodBundleBytes::try_from(iw.as_slice())?, iw);
        assert!(JellyfishBundleBytes::try_from(&[0_u8; 8][..]).is_err());
        assert!(PufferfishBundleBytes::try_from(&[0_u8; 8][..]).is_err());
        assert!(ViperfishBundleBytes::try_from(&[0_u8; 8][..]).is_err());
        assert!(GhostliteBundleBytes::try_from(&[0_u8; 8][..]).is_err());
        assert!(IronwoodBundleBytes::try_from(&[0_u8; 8][..]).is_err());
        assert_ne!(jf.to_string(), "");
        assert_ne!(pf.to_string(), "");
        assert_ne!(vf.to_string(), "");
        assert_ne!(gl.to_string(), "");
        assert_ne!(iw.to_string(), "");

        let sf = HardwareSyncFlagId(7).checked_add(HardwareSyncFlagId(2))?;
        assert_eq!(
            sf.checked_sub(HardwareSyncFlagId(2))?,
            HardwareSyncFlagId(7)
        );
        assert!(
            HardwareSyncFlagId(u32::MAX)
                .checked_add(HardwareSyncFlagId(1))
                .is_err()
        );
        assert!(
            HardwareSyncFlagId(0)
                .checked_sub(HardwareSyncFlagId(1))
                .is_err()
        );

        let csf = CompletionSyncFlagWordOffset(4089)
            .checked_add(CompletionSyncFlagWordOffset(8))?
            .checked_sub(CompletionSyncFlagWordOffset(8))?;
        assert_eq!(csf, CompletionSyncFlagWordOffset(4089));
        assert!(
            CompletionSyncFlagWordOffset(u32::MAX)
                .checked_add(CompletionSyncFlagWordOffset(1))
                .is_err()
        );
        assert!(
            CompletionSyncFlagWordOffset(0)
                .checked_sub(CompletionSyncFlagWordOffset(1))
                .is_err()
        );

        let hq = HibQueueIndex(1)
            .checked_add(HibQueueIndex(2))?
            .checked_sub(HibQueueIndex(2))?;
        let hh = HibRingHead(10)
            .checked_add(HibRingHead(6))?
            .checked_sub(HibRingHead(6))?;
        let ht = HibRingTail(12)
            .checked_add(HibRingTail(4))?
            .checked_sub(HibRingTail(4))?;
        assert_eq!(hq, HibQueueIndex(1));
        assert_eq!(hh, HibRingHead(10));
        assert_eq!(ht, HibRingTail(12));
        assert!(
            HibQueueIndex(u16::MAX)
                .checked_add(HibQueueIndex(1))
                .is_err()
        );
        assert!(HibQueueIndex(0).checked_sub(HibQueueIndex(1)).is_err());
        assert!(HibRingHead(u64::MAX).checked_add(HibRingHead(1)).is_err());
        assert!(HibRingHead(0).checked_sub(HibRingHead(1)).is_err());
        assert!(HibRingTail(u64::MAX).checked_add(HibRingTail(1)).is_err());
        assert!(HibRingTail(0).checked_sub(HibRingTail(1)).is_err());
        assert_ne!(
            format!("{b0} {b2} {gcsr} {hbm} {rword} {iova} {w0} {sf} {csf} {hq} {hh} {ht}"),
            ""
        );
        Ok(())
    }
}
