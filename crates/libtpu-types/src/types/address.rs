//! Strongly-typed memory addresses, byte sizes, alignments, and `PCIe` / kernel driver primitives.
//!
//! Provides type-safe representations for HBM, VMEM, SMEM, CMEM, IMEM, SPMEM, IOVA, and BAR MMIO
//! addresses, byte/granule/alignment sizes, `PCIe` Bus:Device.Function slots, and Linux VFIO/Gasket
//! file descriptors and `ioctl` commands.

use crate::error::{LibTpuError, LibTpuResult};

/// `NVMe` `O_DIRECT`, `io_uring`, `PCIe` P2P/ACS, RDMA, and checkpoint byte-span primitives.
///
mod alignment_checked;
/// `PCIe` `Bus:Device.Function` slots, BAR indices, VFIO/Gasket descriptors, and hugepages.
///
mod bar_pcie_bdf;
/// Device memory space addresses (`HBM`, `VMEM`, `SMEM`, `CMEM`, `IMEM`, `SPMEM`, `IOVA`).
///
mod device_spaces;

pub use self::alignment_checked::*;
pub use self::bar_pcie_bdf::*;
pub use self::device_spaces::*;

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
    EmulatedHbmQuotaBytes,
    BarIndex,
    PcieDomainBusDevFn,
);

/// Unit tests for address, alignment, `PCIe`, and checkpoint primitives.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
