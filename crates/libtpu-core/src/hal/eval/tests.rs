//! Unit and `proptest` verification suite for tensor evaluator kernels and SPMD collectives.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::compiler::TpuInstructionBundle;

/// SPMD collectives, `ThreeFry`/`Philox` PRNG, fused elementwise DAG, and bundle tests.
///
mod contraction_fused_tests;
/// Phase 5 binary-tree `AllReduce`, transcendental ULP `proptest`, VPU EUP, and `Ironwood` `MX` tests.
///
mod edge_error_branch_tests;
/// Large `>= 262_144` parallel binary/compare/select, strided byte slice, and 32-bit int tests.
///
mod parallel_alu_slice_tests;
/// Radix `argsort`, fast-path fallback guards, `BroadcastInDim`, `Iota`, and 2D row scatter tests.
///
mod radix_sort_sparse_tests;
/// Exhaustive Phase 8 dtype/op evaluator and `StridedReductionPlan` schedule tests.
///
mod reduction_collective_tests;
/// Parallel `ThreeFry`, fused DAG, `SelectAndScatter`, `Gather`, `Scatter`, and `SparseCore` tests.
///
mod slice_scatter_control_tests;
