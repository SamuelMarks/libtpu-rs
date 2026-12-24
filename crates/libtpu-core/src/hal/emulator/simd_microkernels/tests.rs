//! Unit tests for multi-versioned SIMD GEMM micro-kernels, `ThreeFry2x32`, and `Ironwood` `MXFP`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// `FP8`/`BF16` LUTs, `AMX`, `BFMMLA`, `AVX-512`, and `ScalarPortable` GEMM parity tests.
///
mod gemm_lut_amx_tests;
/// `Ironwood` `MXFP4`/`MXFP8` block-scaled SIMD dequantization and `ThreeFry2x32` parity tests.
///
mod threefry_mxfp_tests;
