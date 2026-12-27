//! High-throughput GotoBLAS/BLIS cache-blocked host GEMM and convolution kernels.
//!
//! Combines NUMA-aware [`GemmWorkerPool`] multi-core parallelism, shared L3 `B`-panel strip
//! packing, L1/L2 `FP8`/`BF16` lookup codecs, and [`SimdIsaLevel`] register-blocked FMA
//! micro-kernels ([`crate::hal::emulator::simd_microkernels`]) with zero `clippy::indexing_slicing` suppressions.

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::simd_microkernels::{
    AmxTileConfigPalette1, ScopedAmxTileSession, accumulate_amx_bf16_32x32_kstream_in_session,
    accumulate_bf16_pair_block_12x32_checked, accumulate_bfmmla_block_8x16_checked,
    accumulate_f32_block_microkernel_checked, decode_f8e4m3fn_lut, decode_f8e5m2_lut,
    dispatch_skinny_bf16_row_fma_with_isa, dispatch_skinny_f32_fma_axpy_with_isa,
    quantize_f32_slice_to_bf16_bytes_with_isa, unpack_bf16_bytes_to_f32,
    unpack_bf16_bytes_to_f32_with_isa, unpack_f8e4m3fn_slice_to_f32,
    unpack_fp8_to_bf16_u16_with_isa,
};
use crate::compiler::InstructionAttrs;
use crate::config::resolved_global_init_config;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    AmxOuterTileGeometry, BfmmlaRegisterQuadShape, ElementType, PhysicalCoreCount, PrecisionMode,
    Shape, WorkerThreadCount,
};
use derive_more::Display;
use parking_lot::{Condvar, Mutex};
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

/// Intel `AMX-BF16` `32x16p` panel packers and `32x32` outer-product tiled GEMM driver.
///
mod amx_outer_driver;
/// Apple `Accelerate.framework` (`BNNSMatMul`, `cblas_sgemm`), Darwin `sysctl`, and GCD FFI bindings.
///
mod apple_accelerate_ffi;
/// `BF16`-pair panel packing and `aarch64` `BFMMLA` `8x16` tiled contraction driver.
///
mod bf16_bfmmla_driver;
/// Cache-blocked 2D byte transpose and `F32` GotoBLAS/BLIS batched tiled GEMM driver.
///
mod blis_tile_driver;
/// macOS Apple `AMX` Accelerate / `BNNSGraph` `BF16` & `F32` hardware offload and core `BF16` GEMM.
///
mod bnns_accelerate;
/// Im2col tiled N-D convolution, depthwise spatial conv, and fused Megatron dual-backward GEMM.
///
mod conv_dual_bwd_gemm;
/// Exact IEEE-754 `F64` double-precision tiled GEMM and systolic tree-order reductions.
///
mod f64_gemm_driver;
/// [`SimdIsaLevel`], host CPU feature probing, Apple `cblas` FFI loader, and [`PackedPanelCache`].
///
mod isa_feature_probe;
/// GotoBLAS/BLIS `A` and `B` panel packers, `PC` panel multiplication, and strided `B`-panel caching.
///
mod panel_cache;
/// Pack-free skinny-`M` / outer-product GEMM and arbitrary-stride batched GEMM dispatchers.
///
mod skinny_strided_gemm;
/// NUMA-aware [`GemmWorkerPool`], [`SpmdWorkerSubteamScope`], and parallel tile work descriptors.
///
mod worker_pool;

#[allow(clippy::wildcard_imports, unused_imports)]
use self::amx_outer_driver::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::apple_accelerate_ffi::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::bf16_bfmmla_driver::*;
pub use self::blis_tile_driver::*;
pub use self::bnns_accelerate::ensure_calling_thread_apple_pcore_qos;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::bnns_accelerate::*;
pub use self::conv_dual_bwd_gemm::*;
pub use self::f64_gemm_driver::*;
pub use self::isa_feature_probe::*;
pub use self::panel_cache::*;
pub use self::skinny_strided_gemm::*;
pub use self::worker_pool::*;

/// Unit tests for cache-blocked GEMM, panel packing, worker pools, and convolutions.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
