//! Foundational Cloud TPU Hardware Abstraction Layer (`libtpu-hal`).
//!
//! Parallel workspace sub-crate providing `LIBTPU_INIT_ARGS` runtime configuration (`config`),
//! `DeepSea` BAR0/GCSR register maps and `VFIO`/`Gasket` `ioctl` layouts (`registers`),
//! `sysfs` `PCIe` topology discovery (`pci`), HBM/VMEM region allocators (`memory`), and
//! calibrated 8-generation `TensorCore` `VPU` Extended Unary Pipeline (`EUP`) ROM models (`vpu_eup_rom`).

#![cfg_attr(all(test, coverage_nightly), feature(coverage_attribute))]

/// Foundational error types re-exported from `libtpu-types` and `libtpu-proto`.
pub mod error {
    pub use libtpu_proto::LibTpuErrorStatusProtoExt;
    pub use libtpu_types::error::*;
}

/// Compiled protobuf schemas re-exported from `libtpu-proto`.
pub mod proto {
    pub use libtpu_proto::*;
}

/// Foundational hardware domain types re-exported from `libtpu-types`.
pub mod types {
    pub use libtpu_types::types::*;
}

/// Runtime configuration and `LIBTPU_INIT_ARGS` / environment variable parser.
///
pub mod config;
/// HBM/VMEM region allocation, BAR MMIO apertures, and device memory statistics.
///
pub mod memory;
/// Scoped parallel chunk dispatcher and deterministic `Blake3` subtree hashing.
///
pub mod parallel_hash;
/// Linux `sysfs` `PCIe` hardware discovery and TPU topology descriptors.
///
pub mod pci;
/// Gasket/VFIO `ioctl` constants, `DeepSea` BAR0 register maps, and CSR bitflags.
///
pub mod registers;
/// Process-wide immutable HBM slab generation token registry.
///
pub mod slab_tokens;
/// Calibrated Cloud TPU VPU Extended Unary Pipeline (`EUP`) hardware polynomial ROM models.
///
pub mod vpu_eup_rom;

pub use self::memory::*;
pub use self::pci::*;
pub use self::registers::*;
pub use self::vpu_eup_rom::*;

pub use self::parallel_hash::*;
pub use self::slab_tokens::*;
