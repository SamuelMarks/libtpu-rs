//! Standalone Cycle-Accurate Architectural Cloud TPU Hardware Emulator (`VirtualVfioGasketDevice`).
//!
//! Implements Phase 7.4:
//! - [`crate::hal::emulator::core_engine`]: Hardware binary bitstream execution engine (`ArchitecturalBitStreamEngine`)
//!   decoding and executing real generation-specific VLIW (`jfc`, `dfc`, `pfc`, `vfc`, `gfc`, `iwc`)
//!   and `SparseCore` V2/V3 bitstreams directly from virtual `SparseHbmStore`, plus multi-chip
//!   3D twisted-torus `ICI` RDMA fabric (`VirtualIciTorusFabric`).
//! - [`crate::hal::emulator::device`]: Standalone `PCIe` / `VFIO` (`0x3B`) / `Gasket` (`0xDC`) kernel device emulator
//!   (`VirtualVfioGasketDevice`) trapping BAR0/BAR2 MMIO doorbells, translating IOMMU DMA mappings,
//!   recording `XPlane` hardware trace rings in HBM, and signaling real OS `eventfd` descriptors.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Hardware binary VLIW & `SparseCore` bitstream engine and 3D torus `ICI` RDMA switch.
///
pub mod core_engine;
/// Virtual `PCIe` `VFIO`/`Gasket` device backend (`VirtualVfioGasketDevice`).
///
pub mod device;
/// Fused online-softmax `FlashAttention`, `SlicedDiagonalDot`, and `FP8` kernels.
///
pub mod flash_attention;
/// Multi-versioned SIMD register-blocked GEMM micro-kernels and `FP8`/`BF16` lookup codecs.
///
pub mod simd_microkernels;
/// Cache-blocked (`64x64x64`) and persistent worker-pool host GEMM & convolution kernels.
///
pub mod tiled_gemm;

pub use core_engine::{
    ArchitecturalBitStreamEngine, BitstreamExecutionSummary, DEFAULT_IMEM_PROGRAM_CACHE_CAPACITY,
    DecodedImemCacheEntry, DecodedImemCacheKey, DecodedImemProgramCache, HBM_CMEM_RODATA_BASE,
    HBM_IMEM_SPARSECORE_BASE, HBM_IMEM_TENSORCORE_BASE, HBM_SLAB_MIN_BYTES,
    HBM_XPLANE_TRACE_RING_BASE, HardwareTraceRingRecord, LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES,
    SparseHbmStore, VirtualIciTorusFabric, copy_slice_to_uninit_large_hbm_slab,
    lookup_immutable_hbm_slab_token, recycle_large_hbm_slab, take_large_hbm_slab_for_overwrite,
    take_uninit_large_hbm_slab_capacity,
};
pub use device::{
    BAR0_CSR_XPLANE_TRACE_CURSOR, BAR2_CMEM_LEN_CSR_OFFSET, BAR2_DMA_RING_OFFSET,
    BAR2_INPUT_ADDR_TABLE_OFFSET, BAR2_INPUT_COUNT_CSR_OFFSET, BAR2_INPUT_LEN_TABLE_OFFSET,
    BAR2_OUTPUT_ADDR_TABLE_OFFSET, BAR2_OUTPUT_COUNT_CSR_OFFSET, BAR2_OUTPUT_LEN_TABLE_OFFSET,
    BAR2_SC_IMEM_LEN_CSR_OFFSET, VirtualVfioGasketDevice, encode_device_hbm_iova,
    unpack_device_hbm_iova,
};
pub use flash_attention::{
    FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET, PagedKvDecodeAttentionSpec, decode_le_i32_vec,
    eval_batched_gemm_bytes_with_fp8_fusion, eval_flash_attention_bwd_dq_custom_call_bytes,
    eval_flash_attention_fused_bytes, eval_flash_attention_fused_bytes_with_slice,
    eval_flash_attention_fused_bytes_with_slice_and_precision, eval_flash_attention_fused_f32,
    eval_flash_attention_grad_tiled_bytes, eval_paged_kv_decode_attention_f32_with_isa,
    eval_paged_kv_decode_custom_call_bytes, eval_sliced_diagonal_dot_bytes,
    eval_sliced_diagonal_dot_to_f32, is_flash_attention_bwd_dq_custom_call_target,
    is_paged_kv_decode_custom_call_target, pack_panel_from_bf16_quantized_fp8,
    try_convert_fast_float_bytes, validate_paged_kv_block_tables,
};
pub use simd_microkernels::{
    AmxTileConfigPalette1, ScopedAmxTileSession, bf16_to_f8e4m3fn_lut, build_f8e4m3fn_to_f32_lut,
    build_f8e5m2_to_f32_lut, convert_bf16_bytes_to_f8e4m3fn_fast,
    convert_f32_bytes_to_f8e4m3fn_fast, decode_f8e4m3fn_lut, decode_f8e5m2_lut,
    dequantize_mxfp4_blocks_with_isa, detect_aarch64_feat_bf16,
    dispatch_amx_bf16_32x32_tile_checked, dispatch_bfmmla_2x4x2_tile,
    dispatch_packed_bf16_pair_microkernel_checked, dispatch_packed_microkernel_checked,
    eval_ironwood_mx_block_scaled_gemm_with_isa, f8e4m3fn_to_bf16_u16_lut, f8e4m3fn_to_f32_lut,
    f8e5m2_to_bf16_u16_lut, f8e5m2_to_f32_lut, invoke_os_amx_xtiledata_arch_prctl,
    ironwood_e8m0_half_scale_f32, microkernel_amx_bf16_32x32_portable,
    microkernel_bf16_pair_portable_12x32, microkernel_bfmmla_2x4x2_portable,
    microkernel_generic_portable, microkernel_scalar_portable_4x8,
    probe_x86_amx_bf16_cpuid_and_xcr0, quantize_f32_slice_to_bf16_bytes_with_isa,
    reduce_dual_randint_lemire_i32, threefry2x32_planar_u32_with_isa,
    threefry2x32_randint_i32_mode_with_isa, threefry2x32_randint_i32_with_isa,
    threefry2x32_scalar_pair, threefry2x32_stream_u32_with_isa, unpack_bf16_bytes_to_f32_with_isa,
    unpack_f8e4m3fn_slice_to_f32, unpack_f8e5m2_slice_to_f32, unpack_fp8_to_bf16_u16_with_isa,
    unpack_mxfp4_block32_portable, validate_bf16_pair_microkernel_bounds,
    validate_microkernel_panel_bounds,
};
pub use tiled_gemm::{
    CacheBlockingParams, DEFAULT_PACKED_PANEL_CACHE_CAPACITY, GEMM_KC, GEMM_MC, GEMM_NC,
    GEMM_PARALLEL_THRESHOLD, GEMM_TILE_DIM, GemmWorkDescriptor, GemmWorkerPool, PackedPanelCache,
    PackedPanelCacheKey, SimdIsaLevel, SpmdWorkerSubteamScope, active_gemm_worker_pool,
    batched_strided_gemm_bytes_with_isa, batched_strided_gemm_bytes_with_precision,
    batched_tiled_gemm_f32, batched_tiled_gemm_f32_with_isa, batched_tiled_gemm_f32_with_precision,
    batched_tiled_gemm_f64, compute_row_major_strides, decode_raw_elem_to_f32, dense_tile_gemm_f32,
    eval_convolution_nd_tiled, eval_dot_general_bytes_fast, eval_dot_general_nd_tiled,
    global_gemm_worker_pool, global_host_gemm_invocations, global_packed_panel_cache,
    pack_f32_to_bytes, pack_panel_a, pack_panel_a_bytes, pack_panel_b, pack_panel_b_bytes,
    pack_permuted_nd, prewarm_stationary_weight_panel_cache,
    prewarm_stationary_weight_panel_cache_with_isa, record_host_gemm_invocation,
    round_f32_to_bf16_rne, split_f32_to_bf16_hi_lo, spmd_subteam_gemm_worker_pool,
    transpose_2d_f32_into, transpose_2d_fixed_elem_bytes, unpack_bytes_to_f32,
};
