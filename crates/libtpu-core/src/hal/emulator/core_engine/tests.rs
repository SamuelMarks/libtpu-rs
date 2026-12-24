//! Unit tests for `SparseHbmStore`, `DecodedImemProgramCache`, and `ArchitecturalBitStreamEngine`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// `SparseHbmStore` slab demotion, `IMEM` cache LRU, trace ring, and worker TLS tests.
///
mod hbm_slab_pool_tests;
/// `PeriodicHbmSlab`, periodic elementwise classifiers, and `v6e` `SparseCore` tests.
///
mod imem_fastpath_tests;
