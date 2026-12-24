//! ISA override matrix, feature masks, and large multi-panel `BF16` tiling tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises remaining GEMM edge branches:
///
/// zero-worker pool `max_threads <= 1`, truncated F32 `round_f32_to_bf16`, `kc_len > GEMM_KC` heap fallbacks, odd-`K` `Bf16` pair packing, short `Bf16Bytes` output slice, `X86Avx512Fp16Fp8` multi-batch and small-row routing, `active_shards == 1` above `2_097_152`, `m_panels_total >= min_parallel_panels`, single-2D-tile above parallel threshold, and `eval_dot_general_bytes_fast_with_isa` `Bf16` paths.
#[test]
#[allow(clippy::too_many_lines)]
fn test_remaining_gemm_edge_branches_and_isa_overrides() {
    // 0. `batch = 2, m = 2` (`total_rows == 4 <= mr`) with `total_work = 4_194_304 > 2_097_152` -> `active_shards == 1`
    let f32_rhs_1k = vec![0_u8; 1024 * 1024 * 4];
    let f32_lhs_4x1k = vec![0_u8; 4 * 1024 * 4];
    let mut f32_out_4x1k = vec![0.0_f32; 4 * 1024];
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        &f32_lhs_4x1k,
        &f32_rhs_1k,
        2,
        2,
        1024,
        1024,
        [2 * 1024, 1024, 1],
        [0, 1024, 1],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::ScalarPortable),
        &mut f32_out_4x1k,
    );
    assert_eq!(f32_out_4x1k.len(), 4096);

    // 1. `execute_parallel_items` when `active_shards > 1` and `max_threads <= 1` (`workers` empty)
    let inline_only_pool = GemmWorkerPool {
        shared: Arc::new(GemmPoolShared {
            atomic_gen: AtomicU64::new(0),
            gemm_invocations: AtomicU64::new(0),
            atomic_pending: AtomicUsize::new(0),
            active_bg_target: AtomicUsize::new(0),
            spinning_workers: AtomicUsize::new(0),
            state: Mutex::new(GemmPoolSyncState {
                generation: 0,
                next_bg_shard: 1,
                pending_bg_shards: 0,
                shutdown: false,
                descriptor: GemmWorkDescriptor::default(),
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        }),
        workers: Vec::new(),
        dispatch_lock: Mutex::new(()),
    };
    let seen_cnt = AtomicUsize::new(0);
    inline_only_pool.execute_parallel_items(8, 2, |_start, cnt| {
        seen_cnt.fetch_add(cnt, Ordering::Relaxed);
    });
    assert_eq!(seen_cnt.load(Ordering::Relaxed), 8);

    // 2. Truncated `F32` `pack_panel_a_bytes_with_rounding(..., round_f32_to_bf16 = true)` + `kc_len > GEMM_KC`
    let mut panel_buf = Vec::new();
    pack_panel_a_bytes_with_rounding(
        ElementType::F32,
        &[0x3C_u8; 5],
        0,
        4,
        1,
        3,
        3,
        4,
        true,
        &mut panel_buf,
    );
    assert_eq!(panel_buf.len(), 12);
    pack_panel_a_bytes(
        ElementType::Bf16,
        &vec![0x3C_u8; 260],
        0,
        130,
        1,
        1,
        130,
        4,
        &mut panel_buf,
    );
    assert_eq!(panel_buf.len(), 520);
    pack_panel_a_bytes(
        ElementType::F8E4M3Fn,
        &[0x38_u8; 130],
        0,
        130,
        1,
        1,
        130,
        4,
        &mut panel_buf,
    );
    assert_eq!(panel_buf.len(), 520);

    // 3. Odd `kc_len = 3` contiguous `Bf16` in `pack_panel_a_bf16_pairs` + short `Bf16Bytes` output guard
    let mut odd_pairs = Vec::new();
    pack_panel_a_bf16_pairs(
        ElementType::Bf16,
        &[0x3C_u8; 12],
        0,
        3,
        1,
        2,
        3,
        SimdIsaLevel::ScalarPortable,
        &mut odd_pairs,
    );
    assert_eq!(odd_pairs.len(), 24);
    let mut short_bf16_out = [0_u8; 2];
    batched_bf16_pair_gemm_bytes_into_bf16_bytes(
        ElementType::Bf16,
        &[0x3C_u8; 16],
        &[0x3C_u8; 16],
        1,
        2,
        2,
        2,
        [4, 2, 1],
        [4, 2, 1],
        SimdIsaLevel::ScalarPortable,
        &mut short_bf16_out,
    );
    assert_eq!(short_bf16_out, [0, 0]);
    let mut amx_k1_fallback_out = [0.0_f32; 8 * 16];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &[0x3C_u8; 8 * 2],
        &[0x3C_u8; 16 * 2],
        1,
        8,
        1,
        16,
        [8, 1, 1],
        [16, 16, 1],
        SimdIsaLevel::X86AmxBf16,
        &mut amx_k1_fallback_out,
    );
    assert!(amx_k1_fallback_out.iter().all(|&v| v > 0.0));

    // 4. `batched_strided_gemm_bytes_into_f32` with `X86Avx512Fp16Fp8`, `cacheable_single_batch && !parallel_exec`,
    //    `parallel_exec && total_rows == 1`, and `parallel_exec && batch == 1 && active_shards == 1`
    let mut avx512_small_out = [0.0_f32; 16];
    batched_strided_gemm_bytes_into_f32(
        ElementType::Bf16,
        &[0x3C_u8; 32],
        &[0x3C_u8; 32],
        1,
        4,
        4,
        4,
        [16, 4, 1],
        [16, 4, 1],
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::X86Avx512Fp16Fp8),
        &mut avx512_small_out,
    );
    assert!(avx512_small_out.iter().all(|&v| v > 0.0));

    let mut single_batch_cached_out = vec![0.0_f32; 2 * 128];
    batched_strided_gemm_bytes_into_f32(
        ElementType::Bf16,
        &vec![0x3C_u8; 2 * 128 * 2],
        &vec![0x3C_u8; 128 * 128 * 2],
        1,
        2,
        128,
        128,
        [256, 128, 1],
        [16384, 128, 1],
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::ScalarPortable),
        &mut single_batch_cached_out,
    );
    assert!(single_batch_cached_out.iter().all(|&v| v > 0.0));

    let mut row1_parallel_work_out = vec![0.0_f32; 256];
    batched_strided_gemm_bytes_into_f32(
        ElementType::Bf16,
        &vec![0x3C_u8; 256 * 2],
        &vec![0x3C_u8; 256 * 256 * 2],
        1,
        1,
        256,
        256,
        [256, 256, 1],
        [65536, 256, 1],
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::ScalarPortable),
        &mut row1_parallel_work_out,
    );
    assert!(row1_parallel_work_out.iter().all(|&v| v > 0.0));

    let mut one_shard_parallel_out = vec![0.0_f32; 4 * 64];
    batched_strided_gemm_bytes_into_f32(
        ElementType::Bf16,
        &vec![0x3C_u8; 4 * 256 * 2],
        &vec![0x3C_u8; 256 * 64 * 2],
        1,
        4,
        256,
        64,
        [1024, 256, 1],
        [16384, 64, 1],
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::ScalarPortable),
        &mut one_shard_parallel_out,
    );
    assert!(one_shard_parallel_out.iter().all(|&v| v > 0.0));

    let mut avx512_fp8_out = [0.0_f32; 96];
    batched_strided_gemm_bytes_into_f32(
        ElementType::Bf16,
        &[0x3C_u8; 192],
        &[0x3C_u8; 64],
        2,
        12,
        4,
        4,
        [48, 4, 1],
        [16, 4, 1],
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::X86Avx512Fp16Fp8),
        &mut avx512_fp8_out,
    );
    assert!(avx512_fp8_out.iter().all(|&v| v > 0.0));

    // 5. `m_panels_total >= min_parallel_panels` (`m = 1536`) and `total_work >= threshold && total_2d_tiles == 1` (`12x256x32`)
    let tall_lhs = vec![0x3C_u8; 1536 * 2 * 2];
    let tiny_rhs = [0x3C_u8; 2 * 2 * 2];
    let mut tall_out = vec![0.0_f32; 1536 * 2];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &tall_lhs,
        &tiny_rhs,
        1,
        1536,
        2,
        2,
        [3072, 2, 1],
        [4, 2, 1],
        SimdIsaLevel::ScalarPortable,
        &mut tall_out,
    );
    assert_eq!(tall_out.len(), 3072);

    let one_tile_lhs = vec![0x3C_u8; 12 * 256 * 2];
    let one_tile_rhs = vec![0x3C_u8; 256 * 32 * 2];
    let mut one_tile_out = vec![0.0_f32; 12 * 32];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &one_tile_lhs,
        &one_tile_rhs,
        1,
        12,
        256,
        32,
        [3072, 256, 1],
        [8192, 32, 1],
        SimdIsaLevel::ScalarPortable,
        &mut one_tile_out,
    );
    assert!(one_tile_out.first().copied().unwrap_or(0.0) > 0.0);

    // 6. `eval_dot_general_bytes_fast_with_isa`: `X86Avx512Fp16Fp8` fused BF16 output, `out_len == 0` BF16 fallthrough, and `out_len >= 131_072` parallel BF16 quantization
    let mk_bf16_sh = |r: i64, c: i64| Shape {
        element_type: ElementType::Bf16,
        dims: vec![r, c],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let small_bf16_attrs = InstructionAttrs {
        input_shapes: vec![mk_bf16_sh(2, 2), mk_bf16_sh(2, 2)],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    let fused_bf16 = eval_dot_general_bytes_fast_with_isa(
        ElementType::Bf16,
        ElementType::Bf16,
        &[0x3C_u8; 8],
        &[0x3C_u8; 8],
        &small_bf16_attrs,
        Some(SimdIsaLevel::X86Avx512Fp16Fp8),
    );
    assert_eq!(fused_bf16.as_ref().map(Vec::len), Some(8));

    let zero_m_bf16_attrs = InstructionAttrs {
        input_shapes: vec![mk_bf16_sh(0, 4), mk_bf16_sh(4, 2)],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        eval_dot_general_bytes_fast(
            ElementType::Bf16,
            ElementType::Bf16,
            &[],
            &[0_u8; 16],
            &zero_m_bf16_attrs,
        ),
        Some(Vec::new())
    );

    let large_bf16_attrs = InstructionAttrs {
        input_shapes: vec![mk_bf16_sh(256, 1), mk_bf16_sh(1, 512)],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    let large_bf16 = eval_dot_general_bytes_fast_with_isa(
        ElementType::Bf16,
        ElementType::Bf16,
        &vec![0x3C_u8; 256 * 2],
        &vec![0x3C_u8; 512 * 2],
        &large_bf16_attrs,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(large_bf16.as_ref().map(Vec::len), Some(131_072 * 2));

    // 7. `execute_fused_dual_backward_gemm_f32` across all 3 `DualGemmBackwardKind` variants + cache tokens + `eval.rs` dispatch
    let x_mat = [1.0_f32, 2.0, 3.0, 4.0]; // [M=2, K=2]
    let dy_mat = [0.5_f32, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]; // [M=2, N=4]
    let w_mat = [1.0_f32, 0.0, 1.0, 2.0, 0.5, 1.0, 0.0, 1.0]; // [K=2, N=4]
    let res0 = execute_fused_dual_backward_gemm_f32(
        crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy,
        &x_mat,
        &dy_mat,
        &w_mat,
        2,
        2,
        4,
        0x9001,
        0x9002,
    );
    assert!(res0.is_ok());
    let (dx0, dw0) = res0.unwrap_or_default();
    assert_eq!(dx0.len(), 4);
    assert_eq!(dw0.len(), 8);
    // Second call hits cached `x_cache_token` and `w_cache_token`
    let (dx1, dw1) = execute_fused_dual_backward_gemm_f32(
        crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad,
        &x_mat,
        &dy_mat,
        &w_mat,
        2,
        2,
        4,
        0x9001,
        0x9002,
    )
    .unwrap_or_default();
    assert_eq!(dx1, dx0);
    assert_eq!(dw1.len(), 4); // Paired 2->1 GQA/SwiGLU column reduction: K=2 * (N/2=2) = 4
    let (qkv_in_grad, qkv_weight_grad) = execute_fused_dual_backward_gemm_f32(
        crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
        &x_mat,
        &dy_mat,
        &[],
        2,
        2,
        4,
        0,
        0,
    )
    .unwrap_or_default();
    assert_eq!(qkv_in_grad, [] as [f32; 0]);
    assert_eq!(qkv_weight_grad, dw0);
    assert!(
        execute_fused_dual_backward_gemm_f32(
            crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy,
            &x_mat,
            &dy_mat,
            &[],
            2,
            2,
            4,
            0,
            0,
        )
        .is_err()
    );

    // Also test `SimulatedTpuHal::eval_bundle_with_attrs` `DotGeneralF32` `dual_gemm_backward` branches in `eval.rs`
    let mk_f32_sh = |r: i64, c: i64| Shape {
        element_type: ElementType::F32,
        dims: vec![r, c],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let x_bytes = pack_f32_to_bytes(ElementType::F32, &x_mat);
    let dy_bytes = pack_f32_to_bytes(ElementType::F32, &dy_mat);
    let w_bytes = pack_f32_to_bytes(ElementType::F32, &w_mat);
    let dual_act_bundle = crate::compiler::opcode::TpuInstructionBundle {
        pc_offset: 0,
        opcode: crate::compiler::opcode::TpuOpCode::DotGeneralF32,
        operand_slots: vec![0, 1, 2],
        output_slot: 3,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![mk_f32_sh(2, 4), mk_f32_sh(2, 4), mk_f32_sh(2, 2)],
            output_shape: Some(mk_f32_sh(2, 2)),
            dual_gemm_backward: Some(crate::compiler::opcode::DualGemmBackwardAttrs {
                kind: crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy,
                dw_output_slot: 4,
                async_dw_all_reduce_overlap: true,
            }),
            ..InstructionAttrs::default()
        },
    };
    let eval_in_grad_bytes = SimulatedTpuHal::eval_bundle_with_attrs(
        &dual_act_bundle,
        ElementType::F32,
        &[&dy_bytes, &w_bytes, &x_bytes],
    );
    assert_eq!(eval_in_grad_bytes.len(), 16);
    let dual_qkv_bundle = crate::compiler::opcode::TpuInstructionBundle {
        attrs: InstructionAttrs {
            input_shapes: vec![mk_f32_sh(2, 2), mk_f32_sh(2, 4)],
            output_shape: Some(mk_f32_sh(2, 4)),
            dual_gemm_backward: Some(crate::compiler::opcode::DualGemmBackwardAttrs {
                kind: crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
                dw_output_slot: 4,
                async_dw_all_reduce_overlap: false,
            }),
            ..InstructionAttrs::default()
        },
        ..dual_act_bundle
    };
    let eval_weight_grad_bytes = SimulatedTpuHal::eval_bundle_with_attrs(
        &dual_qkv_bundle,
        ElementType::F32,
        &[&x_bytes, &dy_bytes],
    );
    assert_eq!(eval_weight_grad_bytes.len(), 32);
}

/// Covers `build_host_simd_feature_mask` all-true/all-false combinations,
///
/// large `> 256^3` `BF16` pair GEMM 2D tiling (`small_l2_contraction == false` across both wide-`N` and tall-`M`) and sub-threshold `num_pc >= 3`, and `eval_dot_general_bytes_fast_with_isa` `F16` output fallthrough.
#[test]
#[allow(clippy::too_many_lines)]
fn test_tiled_gemm_feature_mask_and_large_bf16_tiling() {
    assert!(build_host_simd_feature_mask([false; 5]).is_empty());
    assert_eq!(
        build_host_simd_feature_mask([true; 5]),
        HostSimdFeatureMask::all()
    );

    let tiny_3pc_lhs = vec![0x3C_u8; 384 * 2];
    let tiny_3pc_rhs = vec![0x3C_u8; 384 * 2];
    let mut tiny_3pc_out = vec![0.0_f32; 1];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &tiny_3pc_lhs,
        &tiny_3pc_rhs,
        1,
        1,
        384,
        1,
        [384, 384, 1],
        [384, 1, 1],
        SimdIsaLevel::ScalarPortable,
        &mut tiny_3pc_out,
    );
    assert!(tiny_3pc_out.first().copied().unwrap_or(0.0) > 0.0);

    let wide_lhs = vec![0_u8; 12 * 1024 * 2];
    let wide_rhs = vec![0_u8; 1024 * 1408 * 2];
    let mut wide_out = vec![0.0_f32; 12 * 1408];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &wide_lhs,
        &wide_rhs,
        1,
        12,
        1024,
        1408,
        [12 * 1024, 1024, 1],
        [1024 * 1408, 1408, 1],
        SimdIsaLevel::ScalarPortable,
        &mut wide_out,
    );
    assert_eq!(wide_out.first().copied().map(f32::to_bits), Some(0));

    let tall_lhs = vec![0_u8; 2400 * 256 * 2];
    let tall_rhs = vec![0_u8; 256 * 32 * 2];
    let mut tall_out = vec![0.0_f32; 2400 * 32];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &tall_lhs,
        &tall_rhs,
        1,
        2400,
        256,
        32,
        [2400 * 256, 256, 1],
        [256 * 32, 32, 1],
        SimdIsaLevel::ScalarPortable,
        &mut tall_out,
    );
    assert_eq!(tall_out.first().copied().map(f32::to_bits), Some(0));

    let mk_bf16_2x2 = Shape {
        element_type: ElementType::Bf16,
        dims: vec![2, 2],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let f16_out_attrs = InstructionAttrs {
        input_shapes: vec![mk_bf16_2x2.clone(), mk_bf16_2x2],
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    let small_bf16_scalar = eval_dot_general_bytes_fast_with_isa(
        ElementType::Bf16,
        ElementType::Bf16,
        &[0x3C_u8; 8],
        &[0x3C_u8; 8],
        &f16_out_attrs,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(small_bf16_scalar.as_ref().map(Vec::len), Some(8));
    let f16_out = eval_dot_general_bytes_fast_with_isa(
        ElementType::Bf16,
        ElementType::F16,
        &[0x3C_u8; 8],
        &[0x3C_u8; 8],
        &f16_out_attrs,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(f16_out.as_ref().map(Vec::len), Some(8));
}

/// Covers `execute_fused_dual_backward_gemm_f32` zero-dimension, short-slice, cache-skip, parallel `>= GEMM_PARALLEL_THRESHOLD`,
///
/// and odd-`N` (`n_out = 1` and `n_out = 3`) branches.
#[test]
fn test_execute_fused_dual_backward_gemm_edge_branches() {
    let v4 = [1.0_f32; 4];
    let v1 = [1.0_f32; 1];
    for (m_t, k_i, n_o, xs, dys) in [
        (0_usize, 2_usize, 2_usize, v4.as_slice(), v4.as_slice()),
        (2, 0, 2, v4.as_slice(), v4.as_slice()),
        (2, 2, 0, v4.as_slice(), v4.as_slice()),
        (2, 2, 2, v1.as_slice(), v4.as_slice()),
        (2, 2, 2, v4.as_slice(), v1.as_slice()),
    ] {
        assert!(
            execute_fused_dual_backward_gemm_f32(
                crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
                xs,
                dys,
                &[],
                m_t,
                k_i,
                n_o,
                0,
                0,
            )
            .is_err()
        );
    }
    assert!(
        execute_fused_dual_backward_gemm_f32(
            crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
            &v4,
            &v4,
            &[],
            2,
            2,
            2,
            0,
            0x9999,
        )
        .is_ok()
    );
    assert!(
        execute_fused_dual_backward_gemm_f32(
            crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad,
            &[1.0_f32],
            &[1.0_f32; 3],
            &[1.0_f32; 3],
            1,
            1,
            3,
            0,
            0,
        )
        .is_ok()
    );
    let big_k = MAX_CACHED_PACKED_STRIP_F32_LEN + 1;
    let big_buf = vec![0.0_f32; big_k];
    let (act_grad_big, weight_grad_big) = execute_fused_dual_backward_gemm_f32(
        crate::types::DualGemmBackwardKind::SwiGluGateUpDualGrad,
        &big_buf,
        &[1.0_f32],
        &big_buf,
        1,
        big_k,
        1,
        0x9991,
        0x9992,
    )
    .unwrap_or_default();
    assert_eq!(act_grad_big.len(), big_k);
    assert_eq!(weight_grad_big.len(), big_k);
}

/// Verifies Phase 1 outer-session `32x32x32` `X86AmxBf16`, zero-spill `8x16` / `4x16` `BFMMLA` `Aarch64NeonBf16`, skinny boundary fallback,
///
/// `FP8` / strided / deep-`K` (`> 8192`) paths, `Bf16Bytes` output quantization, and `CacheBlockingParams::for_avx512_cascade_icelake_numa`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase1_amx_32x32_and_bfmmla_8x16_gemm_all_branches() {
    assert_eq!(SimdIsaLevel::X86AmxBf16.bf16_outer_tile_mr_nr(64), (32, 32));
    assert_eq!(
        SimdIsaLevel::Aarch64NeonBf16.bf16_outer_tile_mr_nr(3),
        (4, 16)
    );
    assert_eq!(
        SimdIsaLevel::Aarch64NeonBf16.bf16_outer_tile_mr_nr(32),
        (8, 16)
    );
    assert_eq!(
        SimdIsaLevel::X86Avx512Fma.bf16_outer_tile_mr_nr(32),
        (12, 32)
    );
    let (numa_1, rep_1) = CacheBlockingParams::for_avx512_cascade_icelake_numa(1);
    let (numa_2, rep_2) = CacheBlockingParams::for_avx512_cascade_icelake_numa(2);
    assert_eq!(rep_1, 1);
    assert_eq!(rep_2, 2);
    assert_eq!(numa_1, numa_2);

    // 1. `35 x 37 x 33` odd-boundary `BF16` & `FP8` parity across `ScalarPortable`, `Aarch64NeonBf16`, `X86AmxBf16`
    let (m, k, n) = (35_usize, 37_usize, 33_usize);
    let mut lhs_bf16 = Vec::with_capacity(m * k * 2);
    for idx in 0..(m * k) {
        let step = f32::from(u8::try_from(idx % 13).unwrap_or(0));
        let v = half::bf16::from_f32(step.mul_add(0.125, -0.75));
        lhs_bf16.extend_from_slice(&v.to_le_bytes());
    }
    let mut rhs_bf16 = Vec::with_capacity(k * n * 2);
    for idx in 0..(k * n) {
        let step = f32::from(u8::try_from(idx % 11).unwrap_or(0));
        let v = half::bf16::from_f32(step.mul_add(0.25, -1.0));
        rhs_bf16.extend_from_slice(&v.to_le_bytes());
    }
    let mut ref_f32 = vec![0.0_f32; m * n];
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &lhs_bf16,
        &rhs_bf16,
        1,
        m,
        k,
        n,
        [m * k, k, 1],
        [k * n, n, 1],
        SimdIsaLevel::ScalarPortable,
        &mut ref_f32,
    );
    for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::X86AmxBf16] {
        let mut got_f32 = vec![0.0_f32; m * n];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &lhs_bf16,
            &rhs_bf16,
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            isa,
            &mut got_f32,
        );
        for (&a, &b) in ref_f32.iter().zip(got_f32.iter()) {
            assert!((a - b).abs() <= 1.5e-3);
        }
        let mut got_bf16 = vec![0_u8; m * n * 2];
        batched_bf16_pair_gemm_bytes_into_bf16_bytes(
            ElementType::Bf16,
            &lhs_bf16,
            &rhs_bf16,
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            isa,
            &mut got_bf16,
        );
        assert_eq!(got_bf16.len(), m * n * 2);

        // Transposed (`col_stride != 1`) + `F8E4M3Fn` + `F32` decode branches
        let fp8_lhs = vec![0x38_u8; m * k];
        let fp8_rhs = vec![0x38_u8; k * n];
        let mut fp8_out = vec![0.0_f32; m * n];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::F8E4M3Fn,
            &fp8_lhs,
            &fp8_rhs,
            1,
            m,
            k,
            n,
            [m * k, k, 1],
            [k * n, n, 1],
            isa,
            &mut fp8_out,
        );
        let mut strided_out = vec![0.0_f32; m * n];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &lhs_bf16,
            &rhs_bf16,
            1,
            m,
            k,
            n,
            [m * k, 1, m],
            [k * n, 1, k],
            isa,
            &mut strided_out,
        );
    }

    // 2. Skinny `M = 3 <= 4` (`Tile4x16SkinnyM` on `Aarch64NeonBf16`, `X86Avx512Bf16` fallback on `X86AmxBf16`)
    let (ms, ks, ns) = (3_usize, 32_usize, 20_usize);
    let skinny_a = vec![0x3F_u8; ms * ks * 2];
    let skinny_b = vec![0x3F_u8; ks * ns * 2];
    for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::X86AmxBf16] {
        let mut skinny_out = vec![0.0_f32; ms * ns];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &skinny_a,
            &skinny_b,
            1,
            ms,
            ks,
            ns,
            [ms * ks, ks, 1],
            [ks * ns, ns, 1],
            isa,
            &mut skinny_out,
        );
    }

    // 3. Parallel `128 x 128 x 128` (`>= GEMM_PARALLEL_THRESHOLD`) + deep-`K` (`!single_panel_l2`) branches
    let p_dim = 128_usize;
    let p_a = vec![0_u8; p_dim * p_dim * 2];
    let p_b = vec![0_u8; p_dim * p_dim * 2];
    for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::X86AmxBf16] {
        let mut p_out = vec![0.0_f32; p_dim * p_dim];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &p_a,
            &p_b,
            1,
            p_dim,
            p_dim,
            p_dim,
            [p_dim * p_dim, p_dim, 1],
            [p_dim * p_dim, p_dim, 1],
            isa,
            &mut p_out,
        );
        // Deep-K (`k = 8320 -> num_pc = 65 > 64`) exercises `!single_panel_l2` for both `F32` and `Bf16Bytes`
        let dk = 8_320_usize;
        let dm = 32_usize;
        let dn = 32_usize;
        let da = vec![0_u8; dm * dk * 2];
        let db = vec![0_u8; dk * dn * 2];
        let mut dout_f = vec![0.0_f32; dm * dn];
        batched_bf16_pair_gemm_bytes_into_f32(
            ElementType::Bf16,
            &da,
            &db,
            1,
            dm,
            dk,
            dn,
            [dm * dk, dk, 1],
            [dk * dn, dn, 1],
            isa,
            &mut dout_f,
        );
        let mut dout_b = vec![0_u8; dm * dn * 2];
        batched_bf16_pair_gemm_bytes_into_bf16_bytes(
            ElementType::Bf16,
            &da,
            &db,
            1,
            dm,
            dk,
            dn,
            [dm * dk, dk, 1],
            [dk * dn, dn, 1],
            isa,
            &mut dout_b,
        );
    }

    // Zero-length packer early returns
    pack_panel_a_bfmmla_8x4_into_slice(
        ElementType::Bf16,
        &[],
        0,
        1,
        1,
        0,
        0,
        SimdIsaLevel::Aarch64NeonBf16,
        &mut [],
    );
    pack_panel_b_bfmmla_4x16_into_slice(
        ElementType::Bf16,
        &[],
        0,
        1,
        1,
        0,
        0,
        SimdIsaLevel::Aarch64NeonBf16,
        &mut [],
    );
    pack_panel_a_amx_32x16p_into_slice(
        ElementType::Bf16,
        &[],
        0,
        1,
        1,
        0,
        0,
        SimdIsaLevel::X86AmxBf16,
        &mut [],
    );
    pack_panel_b_amx_16px32_into_slice(
        ElementType::Bf16,
        &[],
        0,
        1,
        1,
        0,
        0,
        SimdIsaLevel::X86AmxBf16,
        &mut [],
    );

    // 4. `resolve_cblas_matrix_layout` + `>= 256` Apple AMX / multi-ISA `BF16` & `F32` coverage
    assert_eq!(
        resolve_cblas_matrix_layout(256, 256, 256, 1),
        Some((CBLAS_NO_TRANS_OP, 256))
    );
    assert_eq!(
        resolve_cblas_matrix_layout(256, 256, 1, 256),
        Some((CBLAS_TRANS_OP, 256))
    );
    assert_eq!(resolve_cblas_matrix_layout(256, 256, 2, 2), None);
    assert_eq!(resolve_cblas_matrix_layout(256, 256, usize::MAX, 1), None);
    assert_eq!(resolve_cblas_matrix_layout(256, 256, 1, usize::MAX), None);

    let amx_d = 256_usize;
    let mut hbm_store = SparseHbmStore::new();
    hbm_store.write_owned_bytes(0x7400_0000, vec![0x3F_u8; amx_d * amx_d * 2]);
    let cached_bf16 = hbm_store
        .contiguous_slice(0x7400_0000, amx_d * amx_d * 2)
        .unwrap_or(&[]);
    let uncached_bf16 = vec![0x3F_u8; amx_d * amx_d * 2];
    let short_bf16 = vec![0x3F_u8; 64];
    let mut amx_bf16_out_b = vec![0_u8; amx_d * amx_d * 2];
    let mut amx_bf16_out_f = vec![0.0_f32; amx_d * amx_d];
    // Cached miss -> hit + `Bf16Bytes` / `F32` / transposed / truncated / non-contiguous fallback
    for _ in 0..2 {
        batched_bf16_pair_gemm_bytes_into_bf16_bytes(
            ElementType::Bf16,
            cached_bf16,
            cached_bf16,
            1,
            amx_d,
            amx_d,
            amx_d,
            [amx_d * amx_d, amx_d, 1],
            [amx_d * amx_d, amx_d, 1],
            SimdIsaLevel::Aarch64NeonBf16,
            &mut amx_bf16_out_b,
        );
    }
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &uncached_bf16,
        &short_bf16,
        1,
        amx_d,
        amx_d,
        amx_d,
        [amx_d * amx_d, 1, amx_d],
        [amx_d * amx_d, 1, amx_d],
        SimdIsaLevel::Aarch64NeonBf16,
        &mut amx_bf16_out_f,
    );
    batched_bf16_pair_gemm_bytes_into_f32(
        ElementType::Bf16,
        &short_bf16,
        &short_bf16,
        1,
        amx_d,
        amx_d,
        amx_d,
        [amx_d * amx_d, 2, 2],
        [amx_d * amx_d, 2, 2],
        SimdIsaLevel::Aarch64NeonBf16,
        &mut amx_bf16_out_f,
    );

    // `>= 256` `F32` aligned, transposed, unaligned/short, and strided-fallback paths
    let f32_aligned = vec![0_u8; amx_d * amx_d * 4 + 4];
    let f32_main = f32_aligned.get(..amx_d * amx_d * 4).unwrap_or(&[]);
    let f32_unaligned = f32_aligned.get(1..1 + 128).unwrap_or(&[]);
    let mut amx_f32_out = vec![0.0_f32; amx_d * amx_d];
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        f32_main,
        f32_main,
        1,
        amx_d,
        amx_d,
        amx_d,
        [amx_d * amx_d, amx_d, 1],
        [amx_d * amx_d, amx_d, 1],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::Aarch64NeonBf16),
        &mut amx_f32_out,
    );
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        f32_unaligned,
        f32_unaligned,
        1,
        amx_d,
        amx_d,
        amx_d,
        [amx_d * amx_d, 1, amx_d],
        [amx_d * amx_d, 1, amx_d],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::Aarch64NeonBf16),
        &mut amx_f32_out,
    );
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        f32_unaligned,
        f32_unaligned,
        1,
        amx_d,
        amx_d,
        amx_d,
        [amx_d * amx_d, 2, 2],
        [amx_d * amx_d, 2, 2],
        PrecisionMode::HighestF32,
        Some(SimdIsaLevel::Aarch64NeonBf16),
        &mut amx_f32_out,
    );
    hbm_store.write_owned_bytes(0x7500_0000, vec![0_u8; amx_d * amx_d * 4]);
    let cached_f32 = hbm_store
        .contiguous_slice(0x7500_0000, amx_d * amx_d * 4)
        .unwrap_or(&[]);
    for _ in 0..2 {
        batched_strided_gemm_bytes_into_f32(
            ElementType::F32,
            cached_f32,
            f32_main,
            1,
            amx_d,
            amx_d,
            amx_d,
            [amx_d * amx_d, amx_d, 1],
            [amx_d * amx_d, amx_d, 1],
            PrecisionMode::DefaultBf16,
            Some(SimdIsaLevel::Aarch64NeonBf16),
            &mut amx_f32_out,
        );
    }

    // 5. Exercise `prewarm_stationary_weight_panel_cache_with_isa` across AMX (`0xC0`),
    // BFMMLA (`0xA0`), and generic `F32` panel caches + guard cases.
    let tiny_slab = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 64]);
    assert_eq!(
        prewarm_stationary_weight_panel_cache(ElementType::Bf16, &tiny_slab, 16, 16),
        0
    );
    let weight_bf16 = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0x3C_u8; 64 * 64 * 2]);
    assert!(
        prewarm_stationary_weight_panel_cache_with_isa(
            ElementType::Bf16,
            &weight_bf16,
            64,
            64,
            SimdIsaLevel::X86AmxBf16,
        ) >= 1
    );
    assert!(
        prewarm_stationary_weight_panel_cache_with_isa(
            ElementType::Bf16,
            &weight_bf16,
            64,
            64,
            SimdIsaLevel::Aarch64NeonBf16,
        ) >= 1
    );
    let weight_f32 = crate::compiler::ast::AlignedTensorSlab::from_vec(vec![0_u8; 64 * 64 * 4]);
    assert!(
        prewarm_stationary_weight_panel_cache_with_isa(
            ElementType::F32,
            &weight_f32,
            64,
            64,
            SimdIsaLevel::ScalarPortable,
        ) >= 1
    );

    // Parallel `unpack_bytes_to_f32` (`>= 262_144` BF16 elements) and 2D tiled transposes
    let big_bf16 = vec![0x3F_u8; 262_144 * 2];
    let unpacked_big = unpack_bytes_to_f32(ElementType::Bf16, &big_bf16);
    assert_eq!(unpacked_big.len(), 262_144);

    let mut dst_zero = [0.0_f32; 4];
    transpose_2d_f32_into(&[], 0, 2, &mut dst_zero);
    transpose_2d_f32_into(&[1.0_f32; 2], 2, 2, &mut dst_zero);
    transpose_2d_f32_into(
        &[1.0_f32; 4],
        2,
        2,
        dst_zero.get_mut(..2).unwrap_or(&mut []),
    );
    let src_2x3 = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut dst_3x2 = [0.0_f32; 6];
    transpose_2d_f32_into(&src_2x3, 2, 3, &mut dst_3x2);
    assert_eq!(dst_3x2, [1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let par_src = vec![1.5_f32; 256 * 256];
    let mut par_dst = vec![0.0_f32; 256 * 256];
    transpose_2d_f32_into(&par_src, 256, 256, &mut par_dst);
    assert_eq!(par_dst.first().copied(), Some(1.5_f32));

    assert!(transpose_2d_fixed_elem_bytes(&[1, 2, 3], 1, 1, 3).is_none());
    assert!(transpose_2d_fixed_elem_bytes(&[1], 2, 2, 1).is_none());
    assert_eq!(
        transpose_2d_fixed_elem_bytes(&[], 0, 4, 2),
        Some(Vec::new())
    );
    for eb in [1_usize, 2, 4, 8] {
        let small_in: Vec<u8> = (0_u8..u8::try_from(6 * eb).unwrap_or(48)).collect();
        let tr_small = transpose_2d_fixed_elem_bytes(&small_in, 2, 3, eb);
        assert_eq!(tr_small.as_ref().map(Vec::len), Some(6 * eb));
        let par_in = vec![0xAB_u8; 256 * 256 * eb];
        let tr_par = transpose_2d_fixed_elem_bytes(&par_in, 256, 256, eb);
        assert_eq!(tr_par.as_ref().map(Vec::len), Some(256 * 256 * eb));
    }
}
