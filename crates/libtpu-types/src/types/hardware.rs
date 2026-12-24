//! TPU hardware generations, core classifications, and 3D torus mesh coordinates.
//!
//! Defines [`TpuGeneration`] (`v2` through `TPU7x` / `Ironwood`), [`TpuCoreTypeEnum`]
//! (`TensorCore`, `SparseCore`, `BarnaCore`), and [`ChipCoordinates`] 3D torus geometry.

/// Host Interface Block (`HIB`), PLL clocks, `TpuGeneration`, and `SparseCore` masks.
///
mod hib_pll_clocks;
/// Host SIMD micro-kernel geometry (`AMX`, `AVX-512`, `BFMMLA`) and NUMA topology.
///
mod host_numa_simd;
/// Inter-Chip Interconnect (`ICI`) ports, virtual channels, and 3D torus coordinates.
///
mod ici_topology;
/// Post-`v0.0.54` bare-metal HIB, `PCIe` Gen4/Gen5, `SparseCore` SG-DMA, multi-rack OCS, and CPU types.
///
mod post_v054_silicon_ocs;

pub use self::hib_pll_clocks::*;
pub use self::host_numa_simd::*;
pub use self::ici_topology::*;
pub use self::post_v054_silicon_ocs::*;

/// Unit tests for hardware primitives.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;

/// Unit tests for post-`v0.0.54` hardware, `PCIe`, `SparseCore`, OCS, and CPU domain primitives.
///
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod post_v054_tests;
