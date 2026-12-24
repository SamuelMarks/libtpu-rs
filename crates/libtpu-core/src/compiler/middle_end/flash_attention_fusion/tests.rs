//! Unit tests for `FlashAttentionPatternFusionPass` (`SDPA`, `MHA`, and `GQA`).

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::compiler::CompiledProgram;

/// Unit tests for optimization barriers, constant indices, `DynamicGather`, and `Select` max.
///
mod barrier_dynamic_gather_tests;
/// Unit tests for direct bundle `FlashAttentionPatternFusionPass` and 4D slice folding.
///
mod bundle_matcher_slice_tests;
/// Unit tests for tiling validation, causal MHA/GQA MLIR fusion, and `BundleDefIndex`.
///
mod causal_mha_gqa_index_tests;
