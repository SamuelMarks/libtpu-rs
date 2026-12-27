//! Multi-versioned SIMD register-blocked GEMM micro-kernels and L1/L2 `FP8`/`BF16` lookup codecs.
//!
//! Provides checked-bounds micro-kernel dispatch across [`SimdIsaLevel`] (`ScalarPortable`,
//! `Aarch64Neon`, `Aarch64NeonBf16`, `X86Avx2Fma`, `X86Avx512Bf16`, `X86Avx512Fp16Fp8`) with
//! zero `clippy::indexing_slicing` suppressions, plus L1-resident `F8E4M3FN`/`F8E5M2` -> `f32`
//! tables and L2-resident `BF16` -> `F8E4M3FN` conversion tables.

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::tiled_gemm::SimdIsaLevel;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    AmxTilePaletteId, AmxTileRegIndex, AmxTileRowBytes, AmxTileRowCount, Avx512Bf16Zen4TileShape,
    Bar2WriteCombineMode, BfmmlaRegisterQuadShape, ElementType, XfeatureTilePermissionFlags,
};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `aarch64` `FEAT_BF16` (`vbfmmlaq_f32`) `2x4x2` and `8x16` matrix micro-kernels and portable twin.
///
mod aarch64_bfmmla;
/// Checked `BFMMLA` `8x16` and `aarch64` NEON / `ScalarPortable` `12x32` `BF16`-pair dispatchers.
///
mod aarch64_neon;
/// NEON, AVX2, and AVX-512 `BF16`/`FP8` quantization and fast byte-cast micro-kernels.
///
mod bf16_quantize_unpack;
/// L1/L2 `FP8`/`BF16` lookup tables and NEON/AVX2 `FP8` unpack micro-kernels.
///
mod fp8_bf16_lut_tables;
/// Vectorized Lemire `randint` reductions and `Ironwood` `MXFP4`/`MXFP8` block-scale dequantizers.
///
mod scalar_portable;
/// `WebAssembly` `simd128` (+ `relaxed-simd`) `4x12` GEMM, `BF16`, `MXFP4` LUT, and `ThreeFry2x32` kernels.
///
mod wasm_simd128;
/// Non-temporal BAR2 streaming copy and `x86_64` Intel `AMX-BF16` (`tdpbf16ps`) tile sessions.
///
mod x86_amx_tile;
/// Checked `F32` block micro-kernel dispatcher and vectorized `ThreeFry2x32` PRNG stream kernels.
///
mod x86_avx2_fma;
/// `x86_64` `AVX512_BF16`, `AVX-512F`, and `AVX2` `12x32` `BF16`-pair GEMM micro-kernels.
///
mod x86_avx512_bf16_fp8;
/// `aarch64` NEON `8x12`, `x86_64` AVX2 `6x16`, and AVX-512 `12x32` `F32` GEMM micro-kernels.
///
mod x86_avx512_f32_kernels;

pub use self::aarch64_bfmmla::*;
pub use self::aarch64_neon::*;
pub use self::bf16_quantize_unpack::*;
pub use self::fp8_bf16_lut_tables::*;
pub use self::scalar_portable::*;
pub use self::wasm_simd128::*;
pub use self::x86_amx_tile::*;
pub use self::x86_avx2_fma::*;
pub use self::x86_avx512_bf16_fp8::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::x86_avx512_f32_kernels::*;

/// Unit tests for SIMD micro-kernels and `ScalarPortable` differential parity.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
