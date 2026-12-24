//! Unit tests for GotoBLAS/BLIS tiled GEMM, worker pools, panel caches, and N-D convolutions.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
pub(super) use crate::types::MemoryLayout;

/// Pack-free skinny-`M` and strided batched GEMM branch coverage tests.
///
mod batched_strided_skinny_tests;
/// ISA override matrix, feature masks, and large multi-panel `BF16` tiling tests.
///
mod f32_bf16_gemm_tests;
/// Tile geometry, `cblas` layout guards, Apple `AMX` Accelerate closures, and overflow tests.
///
mod fp8_mxfp4_quant_gemm_tests;
/// `SimdIsaLevel` probing, cache blocking, and tiled N-D convolution group/dilation tests.
///
mod isa_probe_blocking_tests;
/// `GemmWorkerPool` lifecycle, `SpmdWorkerSubteamScope`, and `F32`/`BF16` GEMM parity tests.
///
mod worker_pool_subteam_tests;
