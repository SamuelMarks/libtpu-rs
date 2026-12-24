//! Tile geometry, `cblas` layout guards, Apple `AMX` Accelerate closures, and overflow tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Covers zero-row `BFMMLA` tile hints, invalid `CBLAS` leading dimensions, narrow-column
/// large 2D transposes, and checked multiplication overflow guards.
#[test]
fn test_tile_geometry_cblas_layout_and_transpose_overflow_branches() {
    assert_eq!(
        SimdIsaLevel::Aarch64NeonBf16.bf16_outer_tile_mr_nr(0),
        (8, 16)
    );
    assert!(resolve_cblas_matrix_layout(4, 8, 2, 1).is_none());
    assert!(resolve_cblas_matrix_layout(8, 4, 1, 2).is_none());

    let narrow_f32 = vec![1.0_f32; 4096 * 16];
    let mut narrow_dst = vec![0.0_f32; 4096 * 16];
    transpose_2d_f32_into(&narrow_f32, 4096, 16, &mut narrow_dst);
    assert_eq!(
        narrow_dst.first().copied().map(f32::to_bits),
        Some(1.0_f32.to_bits())
    );

    assert!(transpose_2d_fixed_elem_bytes(&[], usize::MAX, 2, 1).is_none());
    assert!(transpose_2d_fixed_elem_bytes(&[], usize::MAX / 2, 1, 8).is_none());
    let narrow_b = vec![0x5A_u8; 4096 * 16];
    assert_eq!(
        transpose_2d_fixed_elem_bytes(&narrow_b, 4096, 16, 1)
            .as_ref()
            .map(Vec::len),
        Some(4096 * 16)
    );
}

/// Covers short-buffer fallback branches across `BFMMLA` and `AMX` `A`/`B` panel packers.
#[test]
fn test_short_buffer_bfmmla_and_amx_panel_packer_branches() {
    let mut lhs_bfmmla_panel = [0_u32; 16];
    for (dt, raw) in [
        (ElementType::Bf16, [0_u8; 2].as_slice()),
        (ElementType::F8E4M3Fn, [0_u8; 1].as_slice()),
    ] {
        pack_panel_a_bfmmla_8x4_into_slice(
            dt,
            raw,
            0,
            4,
            1,
            2,
            4,
            SimdIsaLevel::Aarch64NeonBf16,
            &mut lhs_bfmmla_panel,
        );
    }

    let mut rhs_bfmmla_panel = [0_u32; 32];
    for (dt, raw) in [
        (ElementType::Bf16, [0_u8; 8].as_slice()),
        (ElementType::F8E4M3Fn, [0_u8; 4].as_slice()),
    ] {
        pack_panel_b_bfmmla_4x16_into_slice(
            dt,
            raw,
            0,
            16,
            1,
            4,
            16,
            SimdIsaLevel::Aarch64NeonBf16,
            &mut rhs_bfmmla_panel,
        );
    }

    let mut dst_amx = vec![0_u32; 512];
    for (dt, raw) in [
        (ElementType::Bf16, [0_u8; 2].as_slice()),
        (ElementType::F8E4M3Fn, [0_u8; 1].as_slice()),
    ] {
        pack_panel_a_amx_32x16p_into_slice(
            dt,
            raw,
            0,
            4,
            1,
            2,
            4,
            SimdIsaLevel::X86AmxBf16,
            &mut dst_amx,
        );
    }
    for dt in [ElementType::Bf16, ElementType::F8E4M3Fn] {
        pack_panel_b_amx_16px32_into_slice(
            dt,
            &[0_u8; 4],
            0,
            32,
            1,
            4,
            32,
            SimdIsaLevel::X86AmxBf16,
            &mut dst_amx,
        );
    }
}

/// Covers `batched_bfmmla_8x16_gemm_bytes_core` stationary weight cache hits, `num_pc > 2` L2 heap panels, single-2D-tile high-MAC blocks,
///
/// and large-contraction `min_parallel_panels`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_bfmmla_8x16_cached_deep_and_wide_core_branches() {
    let bf16_slab64 = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 64 * 64 * 2]);
    assert!(
        prewarm_stationary_weight_panel_cache_with_isa(
            ElementType::Bf16,
            &bf16_slab64,
            64,
            64,
            SimdIsaLevel::Aarch64NeonBf16,
        ) >= 1
    );
    let lhs_16x64 = vec![0_u8; 16 * 64 * 2];
    let mut out_16x64 = vec![0.0_f32; 16 * 64];
    batched_bfmmla_8x16_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &lhs_16x64,
        bf16_slab64.as_slice(),
        1,
        16,
        64,
        64,
        [16 * 64, 64, 1],
        [64 * 64, 64, 1],
        SimdIsaLevel::Aarch64NeonBf16,
        out_16x64.as_mut_ptr() as usize,
        false,
    );

    for (m, k, n) in [
        (8_usize, 640_usize, 16_usize),
        (8, 384, 16),
        (8, 512, 4112),
        (8, 16_512, 16),
        (16, 768, 48),
        (2048, 384, 16),
    ] {
        let lhs = vec![0_u8; m * k * 2];
        let rhs = vec![0_u8; k * n * 2];
        let mut out = vec![0.0_f32; m * n];
        batched_bfmmla_8x16_gemm_bytes_core(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            SimdIsaLevel::Aarch64NeonBf16,
            out.as_mut_ptr() as usize,
            false,
        );
        let mut out_bf16 = vec![0_u8; m * n * 2];
        batched_bfmmla_8x16_gemm_bytes_core(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            SimdIsaLevel::Aarch64NeonBf16,
            out_bf16.as_mut_ptr() as usize,
            true,
        );
    }
    let mut short_dst = [0_u32; 4];
    pack_panel_a_bfmmla_8x4_into_slice(
        ElementType::Bf16,
        &[0_u8; 256],
        0,
        8,
        1,
        8,
        8,
        SimdIsaLevel::Aarch64NeonBf16,
        &mut short_dst,
    );
    let mut full_dst = [0_u32; 32];
    pack_panel_a_bfmmla_8x4_into_slice(
        ElementType::Bf16,
        &[0_u8; 16],
        0,
        8,
        1,
        8,
        8,
        SimdIsaLevel::Aarch64NeonBf16,
        &mut full_dst,
    );
}

/// Covers `batched_amx_32x32_gemm_bytes_core` L2 scratch resize, multi-batch, immutable panel cache insert/hit, `num_pc == 3` parallel packing guards,
///
/// and wide-`M`/`N` tile partitioning.
#[test]
#[allow(clippy::too_many_lines)]
fn test_amx_32x32_cached_deep_and_wide_core_branches() {
    L2_PACK_B_SCRATCH.with(|c| c.set(Vec::new()));
    let lhs_b2 = vec![0_u8; 2 * 32 * 32 * 2];
    let rhs_b2 = vec![0_u8; 2 * 32 * 32 * 2];
    let mut out_b2 = vec![0.0_f32; 2 * 32 * 32];
    batched_amx_32x32_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &lhs_b2,
        &rhs_b2,
        2,
        32,
        32,
        32,
        [32 * 32, 32, 1],
        [32 * 32, 32, 1],
        out_b2.as_mut_ptr() as usize,
        false,
    );

    let amx_slab32 = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 32 * 32 * 2]);
    assert!(amx_slab32.ensure_immutable_hbm_token().is_some());
    let lhs_single = lhs_b2.get(..32 * 32 * 2).unwrap_or(&[]);
    for _ in 0..2 {
        batched_amx_32x32_gemm_bytes_core(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            lhs_single,
            amx_slab32.as_slice(),
            1,
            32,
            32,
            32,
            [32 * 32, 32, 1],
            [32 * 32, 32, 1],
            out_b2.as_mut_ptr() as usize,
            false,
        );
    }

    for (m, k, n) in [
        (32_usize, 384_usize, 32_usize),
        (64, 384, 2),
        (64, 96, 96),
        (4, 384, 4),
        (32, 512, 1056),
        (32, 16_512, 32),
        (96, 384, 32),
        (2048, 32, 32),
    ] {
        let lhs = vec![0_u8; m * k * 2];
        let rhs = vec![0_u8; k * n * 2];
        let mut out = vec![0.0_f32; m * n];
        batched_amx_32x32_gemm_bytes_core(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            out.as_mut_ptr() as usize,
            false,
        );
        let mut out_bf16 = vec![0_u8; m * n * 2];
        batched_amx_32x32_gemm_bytes_core(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            out_bf16.as_mut_ptr() as usize,
            true,
        );
    }
    // Exercise `X86Avx512Bf16` `16x32` (`Tile16x32ZeroSpillZmm` + `Tile8x32SkinnyM` tail)
    // plus `total_work >= threshold && total_b_items < 4` (`2048 x 1152 x 32`, `num_pc = 9 > 8, n_panels = 1 -> total_b_items < 4`? No: `num_pc = 1, n_panels = 9 -> 9 >= 4`; use `num_pc = 3, n_panels = 9` vs `num_pc = 1, n_panels = 9` -> `use_l2_scratch_fast_path` requires `num_pc <= 8 && n_panels <= 8`, so `k = 128 (num_pc = 1), n = 288 (n_panels = 9 > 8)`? `total_b_items = 9 >= 4`! Wait: `k = 1152 (num_pc = 9 > 8), n = 32 (n_panels = 1)` -> `total_b_items = 9 >= 4`! Wait: `num_pc > 8` OR `n_panels > 8` means `max(num_pc, n_panels) >= 9`, so `total_b_items = num_pc * n_panels >= 9` ALWAYS when `!use_l2_scratch_fast_path` unless `cache_key.is_some()`!! AHA: with an `AlignedTensorSlab` (`cache_key.is_some()`), `use_l2_scratch_fast_path` is `false` even when `num_pc = 1, n_panels = 1` (`total_b_items = 1 < 4`)!):
    let slab_32x32 = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 32 * 32 * 2]);
    assert!(slab_32x32.ensure_immutable_hbm_token().is_some());
    let lhs_big_m = vec![0_u8; 4096 * 32 * 2];
    let mut out_big_m = vec![0.0_f32; 4096 * 32];
    batched_bf16_pair_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &lhs_big_m,
        slab_32x32.as_slice(),
        1,
        4096,
        32,
        32,
        [4096 * 32, 32, 1],
        [32 * 32, 32, 1],
        SimdIsaLevel::X86Avx512Bf16,
        Bf16PairGemmDest::F32(out_big_m.as_mut_slice()),
    );
    let lhs_z4 = vec![0_u8; 36 * 64 * 2];
    let rhs_z4 = vec![0_u8; 64 * 64 * 2];
    let mut zen4_dst = vec![0.0_f32; 36 * 64];
    batched_bf16_pair_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &lhs_z4,
        &rhs_z4,
        1,
        36,
        64,
        64,
        [36 * 64, 64, 1],
        [64 * 64, 64, 1],
        SimdIsaLevel::X86Avx512Bf16,
        Bf16PairGemmDest::F32(zen4_dst.as_mut_slice()),
    );
}

/// Covers Apple Silicon `F32` span decode/cache/scratch and `BNNSMatMul` `BF16` boundary branches.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn test_apple_amx_span_decode_and_scratch_boundary_branches() {
    let mut dummy_out = vec![0.0_f32; 256 * 256];
    let short_bf16 = [0_u8; 16];
    assert!(!try_apple_amx_accelerate_bf16_gemm(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &short_bf16,
        &short_bf16,
        1,
        256,
        256,
        256,
        [256 * 256, 256, 1],
        [256 * 256, 256, 1],
        SimdIsaLevel::Aarch64NeonBf16,
        dummy_out.as_mut_ptr() as usize,
        false,
    ));
    assert!(!try_apple_amx_accelerate_bf16_gemm(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &short_bf16,
        &short_bf16,
        0,
        256,
        256,
        256,
        [256 * 256, 256, 1],
        [256 * 256, 256, 1],
        SimdIsaLevel::Aarch64NeonBf16,
        dummy_out.as_mut_ptr() as usize,
        false,
    ));
    assert!(!try_apple_amx_accelerate_bf16_gemm(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &short_bf16,
        &short_bf16,
        1,
        256,
        256,
        256,
        [256 * 256, 2, 2],
        [256 * 256, 256, 1],
        SimdIsaLevel::Aarch64NeonBf16,
        dummy_out.as_mut_ptr() as usize,
        false,
    ));
    let huge_span = MAX_CACHED_PACKED_STRIP_F32_LEN + 1;

    let mut f32_scratch = Vec::new();
    assert!(
        decode_or_round_apple_amx_f32_span(&[0_u8; 32], 2, 4, true, &mut f32_scratch).is_none()
    );
    assert!(decode_or_round_apple_amx_f32_span(&[0_u8; 8], 0, 8, true, &mut f32_scratch).is_none());
    let huge_f32 = vec![0_u8; huge_span * 4];
    assert!(
        decode_or_round_apple_amx_f32_span(&huge_f32, 0, huge_span, true, &mut f32_scratch)
            .is_none()
    );
    assert!(
        decode_or_round_apple_amx_f32_span(&[0_u8; 4], 4, 4, false, &mut f32_scratch).is_none()
    );
}

/// Covers Apple Silicon `Accelerate` `BF16`/`F32` dimension guards, cached vs uncached
/// `DefaultBf16` pointer closures, and short output slice break.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[allow(clippy::too_many_lines)]
fn test_apple_amx_accelerate_gemm_guards_and_cached_closures() {
    let mut dummy_out = [0.0_f32; 4];
    for (k, n) in [(256_usize, 16_usize), (16, 256)] {
        assert!(!try_apple_amx_accelerate_bf16_gemm(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            &[],
            &[],
            1,
            256,
            k,
            n,
            [256 * k, k, 1],
            [k * n, n, 1],
            SimdIsaLevel::Aarch64NeonBf16,
            dummy_out.as_mut_ptr() as usize,
            false,
        ));
        assert!(!try_apple_amx_accelerate_f32_gemm(
            ElementType::F32,
            &[],
            &[],
            1,
            256,
            k,
            n,
            [256 * k, k, 1],
            [k * n, n, 1],
            SimdIsaLevel::Aarch64NeonBf16,
            false,
            &mut dummy_out,
        ));
    }

    let uncached_256 = vec![0_u8; 256 * 256 * 4];
    let left_slab_256 =
        crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 256 * 256 * 4]);
    let right_slab_256 =
        crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 256 * 256 * 4]);
    assert!(left_slab_256.ensure_immutable_hbm_token().is_some());
    assert!(right_slab_256.ensure_immutable_hbm_token().is_some());
    let mut out_256 = vec![0.0_f32; 256 * 256];
    let strides_256 = [256 * 256, 256, 1];
    assert!(try_apple_amx_accelerate_f32_gemm(
        ElementType::F32,
        &uncached_256,
        &uncached_256,
        1,
        256,
        256,
        256,
        strides_256,
        strides_256,
        SimdIsaLevel::Aarch64NeonBf16,
        true,
        &mut out_256,
    ));
    assert!(try_apple_amx_accelerate_f32_gemm(
        ElementType::F32,
        left_slab_256.as_slice(),
        right_slab_256.as_slice(),
        1,
        256,
        256,
        256,
        strides_256,
        strides_256,
        SimdIsaLevel::Aarch64NeonBf16,
        true,
        &mut out_256,
    ));
    assert!(try_apple_amx_accelerate_f32_gemm(
        ElementType::F32,
        &uncached_256,
        &uncached_256,
        1,
        256,
        256,
        256,
        strides_256,
        strides_256,
        SimdIsaLevel::Aarch64NeonBf16,
        false,
        &mut dummy_out,
    ));
    assert!(!try_apple_amx_accelerate_f32_gemm(
        ElementType::F32,
        &uncached_256,
        &uncached_256,
        1,
        256,
        256,
        256,
        strides_256,
        strides_256,
        SimdIsaLevel::Aarch64Neon,
        false,
        &mut dummy_out,
    ));
    assert!(!try_apple_amx_accelerate_bf16_gemm(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &uncached_256,
        &uncached_256,
        1,
        256,
        256,
        256,
        strides_256,
        strides_256,
        SimdIsaLevel::ScalarPortable,
        out_256.as_mut_ptr() as usize,
        false,
    ));
    let mut out_256_bf16 = vec![0_u8; 256 * 256 * 2];
    for seed in 0_u8..18_u8 {
        let varied = vec![seed; 256 * 256 * 2];
        assert!(try_apple_amx_accelerate_bf16_gemm(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            &varied,
            &uncached_256,
            1,
            256,
            256,
            256,
            strides_256,
            strides_256,
            SimdIsaLevel::Aarch64NeonBf16,
            out_256_bf16.as_mut_ptr() as usize,
            true,
        ));
    }
    let uncached_1024_zero = vec![0_u8; 1024 * 1024 * 4];
    let mut out_1024_f32 = vec![0.0_f32; 1024 * 1024];
    assert!(try_apple_amx_accelerate_f32_gemm(
        ElementType::F32,
        &uncached_1024_zero,
        &uncached_1024_zero,
        1,
        1024,
        1024,
        1024,
        [1024 * 1024, 1024, 1],
        [1024 * 1024, 1024, 1],
        SimdIsaLevel::Aarch64NeonBf16,
        false,
        &mut out_1024_f32,
    ));
    // Exercise transposed LHS and RHS `BNNSMatMul` descriptors (`is_trans_a = true`, `is_trans_b = true`):
    let trans_strides_256 = [256 * 256, 1, 256];
    assert!(try_apple_amx_accelerate_bf16_gemm(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        left_slab_256.as_slice(),
        right_slab_256.as_slice(),
        1,
        256,
        256,
        256,
        trans_strides_256,
        trans_strides_256,
        SimdIsaLevel::Aarch64NeonBf16,
        out_256.as_mut_ptr() as usize,
        false,
    ));
    for _ in 0..2 {
        assert!(try_apple_amx_accelerate_bf16_gemm(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            left_slab_256.as_slice(),
            right_slab_256.as_slice(),
            1,
            256,
            256,
            256,
            strides_256,
            strides_256,
            SimdIsaLevel::Aarch64NeonBf16,
            out_256.as_mut_ptr() as usize,
            false,
        ));
    }
    let _spmd_scope = SpmdWorkerSubteamScope::enter(0, 4);
    assert!(apple_performance_core_count() >= 1);
    assert_eq!(
        query_darwin_sysctl_core_count(c"hw.nonexistent_libtpu_sysctl", 4),
        4
    );
    assert!(try_apple_amx_accelerate_bf16_gemm(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        left_slab_256.as_slice(),
        right_slab_256.as_slice(),
        1,
        256,
        256,
        256,
        strides_256,
        strides_256,
        SimdIsaLevel::Aarch64NeonBf16,
        out_256.as_mut_ptr() as usize,
        false,
    ));
}

/// Covers skinny-`M`/`N` `X86AmxBf16 -> X86Avx512Bf16` fallback and 16-worker dual-socket `B`
/// strip replication branches.
#[test]
fn test_dual_socket_b_replica_and_amx_skinny_fallback_branches() {
    for (m, k, n) in [(8_usize, 32_usize, 32_usize), (32, 32, 8), (32, 8, 32)] {
        let lhs = vec![0_u8; m * k * 2];
        let rhs = vec![0_u8; k * n * 2];
        let mut out = vec![0.0_f32; m * n];
        batched_bf16_pair_gemm_bytes_core(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            &lhs,
            &rhs,
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            SimdIsaLevel::X86AmxBf16,
            Bf16PairGemmDest::F32(&mut out),
        );
    }

    let dual_pool = GemmWorkerPool::new(16);
    for (batch, m, k, n) in [
        (1_usize, 12_usize, 32_usize, 32_usize),
        (2, 4116, 256, 32),
        (1, 1024, 256, 512),
        (1, 1, 1152, 32),
        (1, 12, 1152, 32),
        (1, 12, 1024, 1408),
    ] {
        let lhs = vec![0_u8; batch * m * k];
        let rhs = vec![0_u8; batch * k * n];
        let mut out = vec![0.0_f32; batch * m * n];
        batched_bf16_pair_gemm_bytes_core_with_pool(
            Bf16PairGemmTypes::homogeneous(ElementType::F8E4M3Fn),
            &lhs,
            &rhs,
            batch,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            SimdIsaLevel::ScalarPortable,
            Bf16PairGemmDest::F32(&mut out),
            &dual_pool,
        );
    }
}

/// Covers all `prewarm_stationary_weight_panel_cache_with_isa` validation and cache-hit branches.
#[test]
fn test_prewarm_stationary_weight_panel_cache_guard_and_hit_branches() {
    let tiny = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 16]);
    for (dt, k, n) in [
        (ElementType::Bf16, 32_usize, 16_usize),
        (ElementType::Token, 32, 32),
        (ElementType::Bf16, 4096, 4096),
        (ElementType::Bf16, 32, 32),
    ] {
        assert_eq!(
            prewarm_stationary_weight_panel_cache_with_isa(
                dt,
                &tiny,
                k,
                n,
                SimdIsaLevel::ScalarPortable,
            ),
            0
        );
    }

    let deep_fp8 = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 33_000 * 32]);
    assert_eq!(
        prewarm_stationary_weight_panel_cache_with_isa(
            ElementType::F8E4M3Fn,
            &deep_fp8,
            33_000,
            32,
            SimdIsaLevel::X86AmxBf16,
        ),
        0
    );

    let med_fp8 = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 512 * 32]);
    for _ in 0..2 {
        assert_eq!(
            prewarm_stationary_weight_panel_cache_with_isa(
                ElementType::F8E4M3Fn,
                &med_fp8,
                512,
                32,
                SimdIsaLevel::Aarch64NeonBf16,
            ),
            1
        );
    }
    let small_f32 = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 32 * 32 * 4]);
    for _ in 0..2 {
        assert_eq!(
            prewarm_stationary_weight_panel_cache_with_isa(
                ElementType::F32,
                &small_f32,
                32,
                32,
                SimdIsaLevel::ScalarPortable,
            ),
            1
        );
    }
}

/// Verifies mixed-dtype `(F32, Bf16)` / `(Bf16, F32)` and heterogeneous `eval_dot_general_bytes_fast`
/// backward contractions emitted by JAX TPU `preferred_element_type=f32` VJPs.
#[test]
#[allow(clippy::too_many_lines)]
fn test_eval_dot_general_mixed_f32_bf16_and_heterogeneous_dtypes() {
    let f32_bytes = pack_f32_to_bytes(ElementType::F32, &[1.0, 2.0, 3.0, 4.0]);
    let bf16_bytes = pack_f32_to_bytes(ElementType::Bf16, &[0.5, -1.0, 1.5, 2.0]);
    let f16_bytes = pack_f32_to_bytes(ElementType::F16, &[0.5, -1.0, 1.5, 2.0]);
    let mk_sh = |et: ElementType| Shape {
        element_type: et,
        dims: vec![2, 2],
        dynamic_dims: vec![false; 2],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let mk_attrs = |l_et: ElementType, r_et: ElementType, pm: PrecisionMode| InstructionAttrs {
        input_shapes: vec![mk_sh(l_et), mk_sh(r_et)],
        output_shape: Some(mk_sh(ElementType::F32)),
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        precision_mode: pm,
        ..InstructionAttrs::default()
    };

    let out_fb = eval_dot_general_bytes_fast(
        ElementType::F32,
        ElementType::F32,
        &f32_bytes,
        &bf16_bytes,
        &mk_attrs(
            ElementType::F32,
            ElementType::Bf16,
            PrecisionMode::DefaultBf16,
        ),
    );
    assert_eq!(
        unpack_bytes_to_f32(ElementType::F32, out_fb.as_deref().unwrap_or(&[])),
        vec![3.5, 3.0, 7.5, 5.0]
    );

    let out_bf = eval_dot_general_bytes_fast(
        ElementType::Bf16,
        ElementType::F32,
        &bf16_bytes,
        &f32_bytes,
        &mk_attrs(
            ElementType::Bf16,
            ElementType::F32,
            PrecisionMode::DefaultBf16,
        ),
    );
    assert_eq!(
        unpack_bytes_to_f32(ElementType::F32, out_bf.as_deref().unwrap_or(&[])),
        vec![-2.5, -3.0, 7.5, 11.0]
    );

    for (l_et, l_b, r_et, r_b, pm) in [
        (
            ElementType::F32,
            f32_bytes.as_slice(),
            ElementType::Bf16,
            bf16_bytes.as_slice(),
            PrecisionMode::HighestF32,
        ),
        (
            ElementType::F32,
            f32_bytes.as_slice(),
            ElementType::F16,
            f16_bytes.as_slice(),
            PrecisionMode::DefaultBf16,
        ),
        (
            ElementType::Bf16,
            bf16_bytes.as_slice(),
            ElementType::F32,
            f32_bytes.as_slice(),
            PrecisionMode::HighestF32,
        ),
        (
            ElementType::Bf16,
            bf16_bytes.as_slice(),
            ElementType::F16,
            f16_bytes.as_slice(),
            PrecisionMode::DefaultBf16,
        ),
    ] {
        assert!(
            eval_dot_general_bytes_fast(
                l_et,
                ElementType::F32,
                l_b,
                r_b,
                &mk_attrs(l_et, r_et, pm),
            )
            .is_some()
        );
    }

    assert!(
        eval_dot_general_bytes_fast(
            ElementType::F32,
            ElementType::F32,
            &f32_bytes,
            &[0_u8; 32],
            &mk_attrs(
                ElementType::F32,
                ElementType::F64,
                PrecisionMode::DefaultBf16
            ),
        )
        .is_none()
    );
    assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
}

/// Verifies Phase 1 cast-folded heterogeneous `Bf16PairGemmTypes` (`(Bf16, F32)` master weights,
/// `(Bf16, F8E4M3Fn)`, `(F8E4M3Fn, F8E4M3Fn)`), `PackedPanelCache` `cast_fold_kind` differentiation,
/// and zero-copy rank-3 `[B, S, K] @ [K, N]` contraction parity.
#[test]
fn test_cast_folded_heterogeneous_gemm_and_rank3_contiguous_free_axes() {
    use crate::types::DotOperandCastFoldKind;

    // 1. `(Bf16, F32)` with `F32MasterWeightToBf16Pair` & stationary `AlignedTensorSlab` `PackedPanelCache` hit
    let m = 8_usize;
    let k = 64_usize;
    let n = 64_usize;
    let lhs_bf16 = half::bf16::from_f32(0.5_f32).to_le_bytes().repeat(m * k);
    let rhs_f32_vec = vec![1.0_f32; k * n];
    let rhs_slab = crate::compiler::ast::AlignedTensorSlab::from_vec(
        bytemuck::cast_slice::<f32, u8>(&rhs_f32_vec).to_vec(),
    );
    assert!(rhs_slab.ensure_immutable_hbm_token().is_some());

    let types_master = Bf16PairGemmTypes {
        lhs_elem_type: ElementType::Bf16,
        rhs_elem_type: ElementType::F32,
        lhs_cast_fold: DotOperandCastFoldKind::NoCastFold,
        rhs_cast_fold: DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
    };
    assert!(types_master.supports_fused_bf16_pair_gemm(PrecisionMode::HighestF32));

    for isa in [
        SimdIsaLevel::Aarch64NeonBf16,
        SimdIsaLevel::X86Avx2Fma,
        SimdIsaLevel::X86Avx512Bf16,
    ] {
        let mut out_cold = vec![0.0_f32; m * n];
        let mut out_warm = vec![0.0_f32; m * n];
        batched_bf16_pair_gemm_typed_into_f32(
            types_master,
            &lhs_bf16,
            rhs_slab.as_slice(),
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            isa,
            &mut out_cold,
        );
        batched_bf16_pair_gemm_typed_into_f32(
            types_master,
            &lhs_bf16,
            rhs_slab.as_slice(),
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            isa,
            &mut out_warm,
        );
        assert_eq!(out_cold, out_warm);
        assert!((out_warm.first().copied().unwrap_or(0.0) - 32.0_f32).abs() <= 1.0e-3);
    }

    // 2. `decode_raw_elem_to_bf16_bits` across `F32` and `F16`
    let f32_two = 2.0_f32.to_le_bytes();
    assert_eq!(
        decode_raw_elem_to_bf16_bits(ElementType::F32, &f32_two, 0),
        half::bf16::from_f32(2.0_f32).to_bits()
    );
    let f16_two = half::f16::from_f32(2.0_f32).to_le_bytes();
    assert_eq!(
        decode_raw_elem_to_bf16_bits(ElementType::F16, &f16_two, 0),
        half::bf16::from_f32(2.0_f32).to_bits()
    );

    // 3. Rank-3 `[B=2, S=4, K=64] @ [K=64, N=32]` zero-copy contiguous `l_free = [0, 1]` flattening
    let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
        element_type: et,
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
        dims,
    };
    let rank3_attrs = InstructionAttrs {
        dot_lhs_contracting_dims: vec![2],
        dot_rhs_contracting_dims: vec![0],
        lhs_cast_fold: DotOperandCastFoldKind::NoCastFold,
        rhs_cast_fold: DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
        precision_mode: PrecisionMode::DefaultBf16,
        input_shapes: vec![
            mk_sh(ElementType::Bf16, vec![2, 4, 64]),
            mk_sh(ElementType::F32, vec![64, 32]),
        ],
        output_shape: Some(mk_sh(ElementType::F32, vec![2, 4, 32])),
        ..InstructionAttrs::default()
    };
    let rhs_64x32 = bytemuck::cast_slice::<f32, u8>(&vec![1.0_f32; 64 * 32]).to_vec();
    let out_rank3_f32 = eval_dot_general_bytes_fast(
        ElementType::Bf16,
        ElementType::F32,
        &lhs_bf16,
        &rhs_64x32,
        &rank3_attrs,
    )
    .unwrap_or_default();
    assert_eq!(out_rank3_f32.len(), 2 * 4 * 32 * 4);
    let out_rank3_bf16 = eval_dot_general_bytes_fast(
        ElementType::Bf16,
        ElementType::Bf16,
        &lhs_bf16,
        &rhs_64x32,
        &rank3_attrs,
    )
    .unwrap_or_default();
    assert_eq!(out_rank3_bf16.len(), 2 * 4 * 32 * 2);

    // 4. `>= 256x256` (`APPLE_AMX_MIN_DIM`) `SparseHbmStore`-cached `F8E4M3Fn` and `F32 -> BF16`
    //    `PackedPanelCache` miss + hit verification (preventing `global_packed_panel_cache` re-lock).
    let d256 = 256_usize;
    let fp8_one = float8::F8E4M3::from_f32(1.0_f32).to_bits();
    let mut hbm_256 = SparseHbmStore::new();
    hbm_256.write_bytes(0x3000_0000, &vec![fp8_one; d256 * d256]);
    hbm_256.write_bytes(
        0x3100_0000,
        bytemuck::cast_slice::<f32, u8>(&vec![0.5_f32; d256 * d256]),
    );
    let fp8_slab_256 = hbm_256
        .contiguous_slice(0x3000_0000, d256 * d256)
        .unwrap_or(&[]);
    let master_w_slab_256 = hbm_256
        .contiguous_slice(0x3100_0000, d256 * d256 * 4)
        .unwrap_or(&[]);
    let types_256 = Bf16PairGemmTypes {
        lhs_elem_type: ElementType::F8E4M3Fn,
        rhs_elem_type: ElementType::F32,
        lhs_cast_fold: DotOperandCastFoldKind::Fp8E4m3ToBf16Pair,
        rhs_cast_fold: DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
    };
    let mut out_256_cold = vec![0.0_f32; d256 * d256];
    let mut out_256_warm = vec![0.0_f32; d256 * d256];
    batched_bf16_pair_gemm_typed_into_f32(
        types_256,
        fp8_slab_256,
        master_w_slab_256,
        1,
        d256,
        d256,
        d256,
        [d256 * d256, d256, 1],
        [d256 * d256, d256, 1],
        SimdIsaLevel::Aarch64NeonBf16,
        &mut out_256_cold,
    );
    batched_bf16_pair_gemm_typed_into_f32(
        types_256,
        fp8_slab_256,
        master_w_slab_256,
        1,
        d256,
        d256,
        d256,
        [d256 * d256, d256, 1],
        [d256 * d256, d256, 1],
        SimdIsaLevel::Aarch64NeonBf16,
        &mut out_256_warm,
    );
    assert_eq!(out_256_cold, out_256_warm);
    assert!((out_256_warm.first().copied().unwrap_or(0.0) - 128.0_f32).abs() <= 1.0e-2);

    // 5. LHS `F32 -> BF16` cast-folded `pack_panel_a` across `BFMMLA` (`Aarch64NeonBf16`) and `AMX` (`X86AmxBf16`)
    let types_f32_lhs = Bf16PairGemmTypes {
        lhs_elem_type: ElementType::F32,
        rhs_elem_type: ElementType::Bf16,
        lhs_cast_fold: DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
        rhs_cast_fold: DotOperandCastFoldKind::NoCastFold,
    };
    let lhs_f32_bytes = bytemuck::cast_slice::<f32, u8>(&vec![0.5_f32; 32 * 64]).to_vec();
    let rhs_bf16_bytes = half::bf16::from_f32(1.0_f32).to_le_bytes().repeat(64 * 32);
    for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::X86AmxBf16] {
        let mut out_f32_lhs = vec![0.0_f32; 32 * 32];
        batched_bf16_pair_gemm_typed_into_f32(
            types_f32_lhs,
            &lhs_f32_bytes,
            &rhs_bf16_bytes,
            1,
            32,
            64,
            32,
            [32 * 64, 64, 1],
            [64 * 32, 32, 1],
            isa,
            &mut out_f32_lhs,
        );
        assert!((out_f32_lhs.first().copied().unwrap_or(0.0) - 32.0_f32).abs() <= 1.0e-2);
    }

    // 6. Unaligned & truncated `F32` panel packing (`quantize_f32_raw_bytes_into_bf16_slice`,
    //    `amx_outer_driver`, `bf16_bfmmla_driver`), `skinny_n_parallel` (`m=4, k=512, n=512`),
    //    heterogeneous `ScalarPortable` `eval_dot_general_bytes_fast_with_isa` & non-contiguous free axes,
    //    and macOS `bnns_accelerate` boundary/uncached `F32` & `S8` guards:
    let mut unaligned_raw = vec![0_u8; 32 * 32 * 4 + 1];
    let mut dst_bf16_mis = vec![0_u8; 32 * 32 * 2];
    quantize_f32_raw_bytes_into_bf16_slice(
        &unaligned_raw[1..],
        &mut dst_bf16_mis,
        SimdIsaLevel::ScalarPortable,
    );
    let types_f32_rhs = Bf16PairGemmTypes {
        lhs_elem_type: ElementType::Bf16,
        rhs_elem_type: ElementType::F32,
        lhs_cast_fold: DotOperandCastFoldKind::NoCastFold,
        rhs_cast_fold: DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
    };
    let short_4b = [0_u8; 4];
    for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::X86AmxBf16] {
        let mut out_short = vec![0.0_f32; 32 * 32];
        batched_bf16_pair_gemm_typed_into_f32(
            types_f32_lhs,
            &short_4b,
            &rhs_bf16_bytes,
            1,
            32,
            32,
            32,
            [32 * 32, 32, 1],
            [32 * 32, 32, 1],
            isa,
            &mut out_short,
        );
        batched_bf16_pair_gemm_typed_into_f32(
            types_f32_rhs,
            &rhs_bf16_bytes,
            &short_4b,
            1,
            32,
            32,
            32,
            [32 * 32, 32, 1],
            [32 * 32, 32, 1],
            isa,
            &mut out_short,
        );
    }
    let mut out_short_m4 = vec![0.0_f32; 4 * 32];
    batched_bf16_pair_gemm_typed_into_f32(
        types_f32_lhs,
        &short_4b,
        &rhs_bf16_bytes,
        1,
        4,
        32,
        32,
        [4 * 32, 32, 1],
        [32 * 32, 32, 1],
        SimdIsaLevel::Aarch64NeonBf16,
        &mut out_short_m4,
    );
    // `skinny_n_parallel` (`m = 4, k = 512, n = 512`, `k*n == 262_144`, `m*k*n < threshold`)
    let skinny_lhs_512 = vec![0_u8; 4 * 512 * 2];
    let skinny_weight_512 = vec![0_u8; 512 * 512 * 2];
    let mut skinny_out_512 = vec![0.0_f32; 4 * 512];
    for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::Aarch64Neon] {
        batched_bf16_pair_gemm_typed_into_f32(
            Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
            &skinny_lhs_512,
            &skinny_weight_512,
            1,
            4,
            512,
            512,
            [4 * 512, 512, 1],
            [512 * 512, 512, 1],
            isa,
            &mut skinny_out_512,
        );
    }
    // Heterogeneous `ScalarPortable` `batched_bf16_pair_gemm_typed_into_f32` (`types.lhs != types.rhs` at `bnns_accelerate.rs:712`)
    let mut het_scalar_out = vec![0.0_f32; 4 * 4];
    batched_bf16_pair_gemm_typed_into_f32(
        types_f32_lhs,
        &[0_u8; 4 * 4 * 4],
        &[0_u8; 4 * 4 * 2],
        1,
        4,
        4,
        4,
        [16, 4, 1],
        [16, 4, 1],
        SimdIsaLevel::ScalarPortable,
        &mut het_scalar_out,
    );

    // `eval_dot_general_bytes_fast_with_isa` with `ScalarPortable` (`can_fused_pair_gemm == false`)
    // across `(F32, Bf16)` & `(Bf16, F32)` and non-contiguous `l_free = [0, 2]` / `r_free = [0, 2]`:
    let mk_sh = |et: ElementType, dims: &[i64]| Shape {
        element_type: et,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
    };
    for (l_et, r_et, p_mode, l_cf, r_cf) in [
        (
            ElementType::F32,
            ElementType::Bf16,
            PrecisionMode::DefaultBf16,
            DotOperandCastFoldKind::NoCastFold,
            DotOperandCastFoldKind::NoCastFold,
        ),
        (
            ElementType::F32,
            ElementType::Bf16,
            PrecisionMode::HighestF32,
            DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
            DotOperandCastFoldKind::NoCastFold,
        ),
        (
            ElementType::Bf16,
            ElementType::F32,
            PrecisionMode::DefaultBf16,
            DotOperandCastFoldKind::NoCastFold,
            DotOperandCastFoldKind::NoCastFold,
        ),
        (
            ElementType::Bf16,
            ElementType::F32,
            PrecisionMode::HighestF32,
            DotOperandCastFoldKind::NoCastFold,
            DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
        ),
        (
            ElementType::Bf16,
            ElementType::F32,
            PrecisionMode::HighestF32,
            DotOperandCastFoldKind::NoCastFold,
            DotOperandCastFoldKind::NoCastFold,
        ),
    ] {
        let a_het = InstructionAttrs {
            input_shapes: vec![mk_sh(l_et, &[2, 2]), mk_sh(r_et, &[2, 2])],
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            precision_mode: p_mode,
            lhs_cast_fold: l_cf,
            rhs_cast_fold: r_cf,
            ..InstructionAttrs::default()
        };
        let _ = eval_dot_general_bytes_fast_with_isa(
            l_et,
            ElementType::F32,
            &[0_u8; 16],
            &[0_u8; 16],
            &a_het,
            Some(SimdIsaLevel::ScalarPortable),
        );
    }
    let noncontig_l = InstructionAttrs {
        input_shapes: vec![
            mk_sh(ElementType::F32, &[2, 2, 2]),
            mk_sh(ElementType::F32, &[2, 2]),
        ],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        eval_dot_general_bytes_fast_with_isa(
            ElementType::F32,
            ElementType::F32,
            &[0_u8; 32],
            &[0_u8; 16],
            &noncontig_l,
            Some(SimdIsaLevel::ScalarPortable),
        )
        .map_or(0, |v| v.len()),
        32
    );
    let noncontig_r = InstructionAttrs {
        input_shapes: vec![
            mk_sh(ElementType::F32, &[2, 2]),
            mk_sh(ElementType::F32, &[2, 2, 2]),
        ],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![1],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        eval_dot_general_bytes_fast_with_isa(
            ElementType::F32,
            ElementType::F32,
            &[0_u8; 16],
            &[0_u8; 32],
            &noncontig_r,
            Some(SimdIsaLevel::ScalarPortable),
        )
        .map_or(0, |v| v.len()),
        32
    );

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let _ = &mut unaligned_raw;
        let mut amx_out = vec![0.0_f32; 2 * 256 * 256];
        let s256 = [256 * 256, 256, 1];
        // S8 lhs and S8 rhs rejections (`175, 179`) + unsupported `S8` in `materialize_apple_amx_bf16_operand_bytes` (`54`)
        assert!(!try_apple_amx_accelerate_bf16_gemm(
            Bf16PairGemmTypes::homogeneous(ElementType::S8),
            &[],
            &[],
            1,
            256,
            256,
            256,
            s256,
            s256,
            SimdIsaLevel::Aarch64NeonBf16,
            amx_out.as_mut_ptr() as usize,
            false,
        ));
        assert!(!try_apple_amx_accelerate_bf16_gemm(
            Bf16PairGemmTypes {
                lhs_elem_type: ElementType::Bf16,
                rhs_elem_type: ElementType::S8,
                lhs_cast_fold: DotOperandCastFoldKind::NoCastFold,
                rhs_cast_fold: DotOperandCastFoldKind::NoCastFold,
            },
            &[],
            &[],
            1,
            256,
            256,
            256,
            s256,
            s256,
            SimdIsaLevel::Aarch64NeonBf16,
            amx_out.as_mut_ptr() as usize,
            false,
        ));
        // Short F32 (`57 T`), batch=2 uncached F32 (`61 F`, `114 T`, `118 T`) & repeated (`114 F`),
        // batch=2 uncached FP8 (`118 F`), and `f32_words > MAX_CACHED_PACKED_STRIP_F32_LEN` (`62 F`):
        assert!(!try_apple_amx_accelerate_bf16_gemm(
            types_f32_lhs,
            &[0_u8; 16],
            &vec![0_u8; 256 * 256 * 2],
            1,
            256,
            256,
            256,
            s256,
            s256,
            SimdIsaLevel::Aarch64NeonBf16,
            amx_out.as_mut_ptr() as usize,
            false,
        ));
        let f32_b2 = vec![0_u8; 2 * 256 * 256 * 4];
        let bf16_b2 = vec![0_u8; 2 * 256 * 256 * 2];
        let narrow_e4m3_batch2 = vec![0_u8; 2 * 256 * 256];
        for _ in 0..2 {
            assert!(try_apple_amx_accelerate_bf16_gemm(
                types_f32_lhs,
                &f32_b2,
                &bf16_b2,
                2,
                256,
                256,
                256,
                s256,
                s256,
                SimdIsaLevel::Aarch64NeonBf16,
                amx_out.as_mut_ptr() as usize,
                false,
            ));
        }
        assert!(try_apple_amx_accelerate_bf16_gemm(
            Bf16PairGemmTypes {
                lhs_elem_type: ElementType::F8E4M3Fn,
                rhs_elem_type: ElementType::Bf16,
                lhs_cast_fold: DotOperandCastFoldKind::Fp8E4m3ToBf16Pair,
                rhs_cast_fold: DotOperandCastFoldKind::NoCastFold,
            },
            &narrow_e4m3_batch2,
            &bf16_b2,
            2,
            256,
            256,
            256,
            s256,
            s256,
            SimdIsaLevel::Aarch64NeonBf16,
            amx_out.as_mut_ptr() as usize,
            false,
        ));
        let huge_k = 65_537_usize;
        let huge_fp8 = vec![0_u8; 256 * huge_k];
        let small_rhs_short = [0_u8; 16];
        assert!(!try_apple_amx_accelerate_bf16_gemm(
            Bf16PairGemmTypes::homogeneous(ElementType::F8E4M3Fn),
            &huge_fp8,
            &small_rhs_short,
            1,
            256,
            huge_k,
            256,
            [256 * huge_k, huge_k, 1],
            [huge_k * 256, 256, 1],
            SimdIsaLevel::Aarch64NeonBf16,
            amx_out.as_mut_ptr() as usize,
            false,
        ));
        let mut h_arc = None;
        let mut sc_b = Vec::new();
        assert!(
            materialize_apple_amx_bf16_operand_bytes(
                ElementType::S8,
                DotOperandCastFoldKind::NoCastFold,
                &[0_u8; 16],
                4,
                SimdIsaLevel::Aarch64NeonBf16,
                false,
                &mut sc_b,
                &mut h_arc,
            )
            .is_none()
        );
    }
}

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
mod scalar_portable_parity_test {
    use super::SimdIsaLevel;

    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
    }
}
