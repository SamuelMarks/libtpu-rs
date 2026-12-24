//! Multi-threaded L1/VMEM tiled `FlashAttention`, `SlicedDiagonalDot`, and `FP8` casts.

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::simd_microkernels::{
    bf16_to_f8e4m3fn_lut, convert_bf16_bytes_to_f8e4m3fn_fast, convert_f32_bytes_to_bf16_fast,
    convert_f32_bytes_to_f8e4m3fn_fast, decode_f8e4m3fn_lut, f8e4m3fn_to_f32_lut,
    f8e5m2_to_f32_lut, unpack_bf16_bytes_to_f32, unpack_f8e4m3fn_slice_to_f32,
    unpack_f8e5m2_slice_to_f32,
};
use super::tiled_gemm::{
    PackedPanelCacheKey, active_gemm_worker_pool, batched_strided_gemm_bytes_with_precision,
    batched_tiled_gemm_f32_with_precision, decode_raw_elem_to_f32, global_packed_panel_cache,
    pack_f32_to_bytes, round_f32_to_bf16_rne, unpack_bytes_to_f32,
};
use crate::compiler::middle_end::{FLASH_ATTN_BLOCK_KV, FLASH_ATTN_BLOCK_Q};
use crate::compiler::opcode::{FlashAttentionFusionAttr, SlicedDiagonalDotAttr};
use crate::types::{AccumulationTreeOrder, AttentionMaskKind, ElementType, PrecisionMode};
use std::sync::Arc;

/// Tiled `FlashAttention` backward gradient and explicit mask helpers.
///
mod attention_bwd_tiles;
/// Fast `BF16`/`FP8` conversion, fused `FP8` GEMM, and `SlicedDiagonalDot`.
///
mod fp8_panel_pack;
/// Multi-threaded online-softmax forward `FlashAttention` evaluator.
///
mod online_softmax_fwd;
/// Pallas Ragged Paged KV-Cache Attention decode kernel and block-table bounds validator.
///
pub mod paged_kv_decode;

pub use self::attention_bwd_tiles::*;
pub use self::fp8_panel_pack::*;
pub use self::online_softmax_fwd::*;
pub use self::paged_kv_decode::*;

/// Unit tests for `FlashAttention`, `SlicedDiagonalDot`, and `FP8` casts.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
