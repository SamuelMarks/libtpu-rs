//! Binary VLIW & `SparseCore` bitstream execution engine and `ICI` RDMA fabric.

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::super::{ExecutionScratchPool, TpuCoreVmState, TypedRegisterSlot};
use crate::compiler::isa::{decode_bundle_for_generation, generation_bundle_byte_width};
use crate::compiler::sparsecore::{
    EmbeddingGatherDedupEngine, SparseCoreOp, SparseCoreV2Codec, SparseCoreV3Codec,
};
use crate::compiler::{CompiledProgram, LloBundle};
use crate::distributed::{
    IciCollectiveAlgorithm, IciCollectiveEngine, IciHardwareCollectiveKind,
    IciOpticalRdmaRingProgram,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{ChipCoordinates, CollectiveReductionOp, DeviceId, ElementType, TpuGeneration};
use parking_lot::{Mutex, RwLock};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// [`ArchitecturalBitStreamEngine`] VLIW and `SparseCore` HBM bitstream executor.
///
mod bitstream_executor;
/// Zero-staging in-place donated two-table `F32` `SparseCore` Adagrad fast-path.
///
mod donated_adagrad;
/// [`DecodedImemProgramCache`], `CMEM` cache, trace ring, and [`VirtualIciTorusFabric`].
///
mod imem_cache_ici_fabric;
/// Recycled large HBM slab pool, [`PeriodicHbmSlab`], and [`SparseHbmStore`].
///
mod sparse_hbm_store;

pub use self::bitstream_executor::*;
pub use self::imem_cache_ici_fabric::*;
pub use self::sparse_hbm_store::*;

/// Unit tests for `SparseHbmStore`, `DecodedImemProgramCache`, and `ArchitecturalBitStreamEngine`.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
