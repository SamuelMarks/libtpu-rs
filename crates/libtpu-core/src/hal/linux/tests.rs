//! Unit and live-silicon tests for `LinuxDeviceHal`, Gasket/VFIO drivers, HIB graduation, and HBM DMA.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Pure Gasket driver, `PhysicalPosixHardwareBackend`, and execution target mode tests.
///
mod bar_mmio_readiness_tests;
/// Phase 3 unified BAR0 readiness and live Cloud TPU Phase 2–4 hardware bring-up tests.
///
mod cross_generation_parity_tests;
/// Staging fault propagation, `IMEM`/`CMEM` residency, HIB graduation, and silicon lease tests.
///
mod gasket_pt_tests;
/// Post-`v0.0.54` Phase 1 HIB microcode/lease graduation, `MXU0..3`, host SIMD, and Gasket ATT tests.
///
mod post_v054_phase1_tests;
/// Post-`v0.0.54` Phase 2 & Phase 3 whole-step residency, indexed `SparseCore` SG-DMA,
/// precomputed SPMD replica rings, and direct `erf`/`erfc` EUP folding tests.
///
mod post_v054_phase2_phase3_tests;
/// Post-`v0.0.54` Phase 4 pipelined `8–16 MiB` bidirectional optical ring streaming and
/// `64`–`256`-chip 3-tier multi-rack optical OCS + `MegaScale` DCN hybrid collective tests.
///
mod post_v054_phase4_tests;
/// Page-table hashing, pinned DMA inspection, residency invalidation, and ICI fault tests.
///
mod sysfs_discovery_tests;
/// `SparseCore` `SPMEM` overlap, HIB port fallbacks, and MSI-X poisoned doorbell tests.
///
mod vfio_handshake_tests;

use self::bar_mmio_readiness_tests::MockGasketAndVfioSyscalls;
