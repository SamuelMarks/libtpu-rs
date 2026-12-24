//! Strongly-typed device memory space addresses (`HBM`, `VMEM`, `SMEM`, `CMEM`, `IMEM`, `SPMEM`, `IOVA`) and sizes.

use crate::error::{LibTpuError, LibTpuResult};
use derive_more::{Add, Display, From, Into, Sub};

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

/// Per-device emulated HBM capacity quota ceiling in bytes (`EmulatedHbmQuotaBytes`).
///
/// A value of `0` ([`Self::UNLIMITED`]) disables explicit quota enforcement, while any positive
/// byte count caps emulated HBM allocations (`--xla_tpu_emulated_hbm_limit_mib`) to catch real-TPU
/// out-of-memory failures (`16 GiB` `v5e` / `32 GiB` `v6e` / `95 GiB` `v5p` / `192 GiB` `v7x`)
/// locally without exhausting host RAM/swap.
#[repr(transparent)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Display, From, Into, Add, Sub,
)]
#[display("{_0}")]
pub struct EmulatedHbmQuotaBytes(pub u64);

impl EmulatedHbmQuotaBytes {
    /// Sentinel quota value (`0`) indicating that no explicit emulated HBM byte cap is active.
    pub const UNLIMITED: Self = Self(0);

    /// Constructs the generation-exact default [`EmulatedHbmQuotaBytes`] matching
    /// [`crate::types::hardware::TpuGeneration::hbm_bytes_per_device`].
    ///
    /// # Arguments
    ///
    /// * `generation` - Target Cloud TPU silicon generation (`v2`..`v7x`).
    #[must_use]
    pub const fn for_generation(generation: crate::types::hardware::TpuGeneration) -> Self {
        Self(generation.hbm_bytes_per_device())
    }

    /// Constructs a positive [`EmulatedHbmQuotaBytes`] from a mebibyte (`MiB`) flag override.
    ///
    /// # Arguments
    ///
    /// * `mib` - Requested emulated HBM ceiling in mebibytes (`1..=16_777_216`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `mib == 0` or `mib > 16_777_216`.
    pub fn from_mib(mib: u64) -> LibTpuResult<Self> {
        if mib == 0 || mib > 16_777_216 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "xla_tpu_emulated_hbm_limit_mib",
                reason: format!(
                    "Emulated HBM quota {mib} MiB out of range (expected 1..=16777216 MiB)"
                ),
            });
        }
        Ok(Self(mib * 1024 * 1024))
    }

    /// Returns `true` when this quota is [`Self::UNLIMITED`] (`0`).
    #[must_use]
    pub const fn is_unlimited(self) -> bool {
        self.0 == 0
    }

    /// Returns the raw quota ceiling in bytes.
    #[must_use]
    pub const fn as_bytes(self) -> u64 {
        self.0
    }

    /// Returns the quota ceiling rounded up to whole mebibytes (`MiB`).
    #[must_use]
    pub const fn to_mib_ceil(self) -> u64 {
        self.0.div_ceil(1024 * 1024)
    }

    /// Reserves `requested_bytes` on top of `current_allocated_bytes`, enforcing `self` when non-zero.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Emulated TPU device ordinal.
    /// * `generation` - Generation short name (`"v2"`..`"v7x"`).
    /// * `current_allocated_bytes` - Bytes currently allocated on `device_id`.
    /// * `requested_bytes` - Additional bytes requested for allocation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmulatedHbmQuotaExceededError`] if `self.0 > 0` and the new total exceeds `self.0`,
    /// or if `current_allocated_bytes + requested_bytes` overflows `u64`.
    pub fn checked_reserve(
        self,
        device_id: u32,
        generation: &'static str,
        current_allocated_bytes: u64,
        requested_bytes: u64,
    ) -> LibTpuResult<u64> {
        let Some(next_allocated) = current_allocated_bytes.checked_add(requested_bytes) else {
            return Err(LibTpuError::emulated_hbm_quota_exceeded_error(
                device_id,
                generation,
                requested_bytes,
                current_allocated_bytes,
                self.0,
                String::from("emulated HBM byte accounting overflowed u64"),
            ));
        };
        if self.0 > 0 && next_allocated > self.0 {
            return Err(LibTpuError::emulated_hbm_quota_exceeded_error(
                device_id,
                generation,
                requested_bytes,
                current_allocated_bytes,
                self.0,
                format!(
                    "allocation of {requested_bytes} B with {current_allocated_bytes} B live exceeds emulated HBM quota {} B",
                    self.0
                ),
            ));
        }
        Ok(next_allocated)
    }

    /// Releases `released_bytes` from `current_allocated_bytes` with saturating floor at `0`.
    ///
    /// # Arguments
    ///
    /// * `current_allocated_bytes` - Bytes currently tracked as allocated.
    /// * `released_bytes` - Bytes being freed.
    #[must_use]
    pub const fn release(current_allocated_bytes: u64, released_bytes: u64) -> u64 {
        current_allocated_bytes.saturating_sub(released_bytes)
    }
}
