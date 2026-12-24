//! Unit tests for Swing Modulo `MXU`/`DMA` loops and dual-`TensorCore` ULP parity.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_multi_tile_mxu_dma_loop_with_and_without_all_reduce() -> LibTpuResult<()> {
    let pipeliner = SwingModuloPipeliner::new(TpuGeneration::V7x);
    let without_ar = pipeliner.pipeline_multi_tile_mxu_dma_loop("gemm_no_ar", 4, false)?;
    assert_eq!(without_ar.overlapped_collective_ops, 0);
    assert_eq!(without_ar.overlapped_dma_ops, 4);
    assert_eq!(without_ar.active_mxu_units, 4);

    let with_ar = pipeliner.pipeline_multi_tile_mxu_dma_loop("gemm_with_ar", 2, true)?;
    assert_eq!(with_ar.overlapped_collective_ops, 1);
    assert_eq!(with_ar.overlapped_dma_ops, 2);

    assert!(
        pipeliner
            .pipeline_multi_tile_mxu_dma_loop("invalid_zero_tiles", 0, false)
            .is_err()
    );

    for (generation, expected_tile, expected_tcs, dtype) in [
        (TpuGeneration::V4, 128_usize, 2_u8, ElementType::Bf16),
        (TpuGeneration::V5e, 128_usize, 1_u8, ElementType::F8E4M3Fn),
        (TpuGeneration::V5p, 128_usize, 2_u8, ElementType::F8E5M2),
        (TpuGeneration::V6e, 256_usize, 1_u8, ElementType::Bf16),
        (TpuGeneration::V7x, 256_usize, 2_u8, ElementType::F8E4M3Fn),
    ] {
        let gp = SwingModuloPipeliner::new(generation);
        let plan = gp.schedule_unelided_full_matrix_gemm(16_384, 16_384, 16_384, dtype, 4)?;
        assert_eq!(plan.tile_dim, expected_tile);
        assert_eq!(plan.tensor_cores_per_chip, expected_tcs);
        assert_eq!(plan.active_chips, 4);
        assert!(plan.max_bar_vmas_per_chip <= 2);
        assert_eq!(plan.prefetch_sync_flag, SyncFlagId(1));
        assert_eq!(plan.writeback_sync_flag, SyncFlagId(2));
        assert_eq!(plan.pipelined_loop.overlapped_dma_ops, 2);
        assert_ne!(plan.packed_bundles.len(), 0);
        assert_ne!(plan.encoded_isa_bitstream.len(), 0);
    }
    assert!(
        pipeliner
            .schedule_unelided_full_matrix_gemm(0, 2048, 2048, ElementType::Bf16, 4)
            .is_err()
    );
    assert!(
        pipeliner
            .schedule_unelided_full_matrix_gemm(2048, 0, 2048, ElementType::Bf16, 4)
            .is_err()
    );
    assert!(
        pipeliner
            .schedule_unelided_full_matrix_gemm(2048, 2048, 0, ElementType::Bf16, 4)
            .is_err()
    );
    assert!(
        pipeliner
            .schedule_unelided_full_matrix_gemm(2048, 2048, 2048, ElementType::Bf16, 0)
            .is_err()
    );

    // Exercise dual-channel `schedule_unelided_full_matrix_gemm_with_epilogue`, dual-TC spatial
    // partitioning (`TC0 + TC1`), all 8 `UnelidedVpuEpilogueKind` variants, all 4
    // `UnelidedOutputDowncastKind` modes (including NaN/Inf edge cases), and `SystolicTile128`/`256` parity
    for epilogue in [
        UnelidedVpuEpilogueKind::None,
        UnelidedVpuEpilogueKind::BiasAdd,
        UnelidedVpuEpilogueKind::Relu,
        UnelidedVpuEpilogueKind::Gelu,
        UnelidedVpuEpilogueKind::Silu,
        UnelidedVpuEpilogueKind::BiasRelu,
        UnelidedVpuEpilogueKind::BiasGelu,
        UnelidedVpuEpilogueKind::BiasSilu,
    ] {
        assert_ne!(epilogue.to_string(), "");
        let _ = epilogue.apply_f32(-0.75, 0.25);
    }
    for downcast in [
        UnelidedOutputDowncastKind::KeepF32,
        UnelidedOutputDowncastKind::RneBf16,
        UnelidedOutputDowncastKind::StochasticBf16,
        UnelidedOutputDowncastKind::RneF8E4M3Fn,
    ] {
        assert_ne!(downcast.to_string(), "");
        assert!(downcast.apply_roundtrip_f32(f32::NAN, 0x4000).is_nan());
        let _ = downcast.apply_roundtrip_f32(f32::INFINITY, 0x4000);
        let _ = downcast.apply_roundtrip_f32(1.125, 0x4000);
    }

    let v5p_pipe = SwingModuloPipeliner::new(TpuGeneration::V5p);
    let epi_plan = v5p_pipe.schedule_unelided_full_matrix_gemm_with_epilogue(
        4,
        4,
        260,
        ElementType::Bf16,
        1,
        UnelidedVpuEpilogueKind::BiasGelu,
        UnelidedOutputDowncastKind::RneBf16,
    )?;
    assert_eq!(epi_plan.dma_ring_channels, [0, 1, 2]);
    assert_eq!(epi_plan.tc0_output_tiles, 1);
    assert_eq!(epi_plan.tc1_output_tiles, 0);
    assert_eq!(epi_plan.pipelined_loop.overlapped_dma_ops, 3);
    let lhs_4x260: Vec<f32> = (0_i16..(4 * 260))
        .map(|i| (f32::from(i % 13) - 6.0) * 0.125)
        .collect();
    let rhs_260x4: Vec<f32> = (0_i16..(260 * 4))
        .map(|i| (f32::from(i % 11) - 5.0) * 0.25)
        .collect();
    let bias_4 = [0.5_f32, -0.25, 0.125, 0.0];
    let ref_out =
        evaluate_unelided_mxu_pipeline_reference(&epi_plan, &lhs_4x260, &rhs_260x4, Some(&bias_4))?;
    assert_eq!(ref_out.len(), 16);
    assert!(
        evaluate_unelided_mxu_pipeline_reference(&epi_plan, &[1.0_f32], &rhs_260x4, None).is_err()
    );

    for (gen_tc, epi, dc, dt) in [
        (
            TpuGeneration::V4,
            UnelidedVpuEpilogueKind::BiasAdd,
            UnelidedOutputDowncastKind::KeepF32,
            ElementType::F32,
        ),
        (
            TpuGeneration::V6e,
            UnelidedVpuEpilogueKind::BiasRelu,
            UnelidedOutputDowncastKind::StochasticBf16,
            ElementType::F8E4M3Fn,
        ),
        (
            TpuGeneration::V7x,
            UnelidedVpuEpilogueKind::BiasSilu,
            UnelidedOutputDowncastKind::RneF8E4M3Fn,
            ElementType::F8E5M2,
        ),
        (
            TpuGeneration::V7x,
            UnelidedVpuEpilogueKind::None,
            UnelidedOutputDowncastKind::KeepF32,
            ElementType::Bf16,
        ),
    ] {
        let p = SwingModuloPipeliner::new(gen_tc)
            .schedule_unelided_full_matrix_gemm_with_epilogue(512, 512, 512, dt, 1, epi, dc)?;
        if gen_tc.tensor_cores_per_chip() == 2 {
            assert!(p.tc1_output_tiles > 0);
        }
        let mini = SwingModuloPipeliner::new(gen_tc)
            .schedule_unelided_full_matrix_gemm_with_epilogue(2, 2, 4, dt, 1, epi, dc)?;
        let mini_out =
            evaluate_unelided_mxu_pipeline_reference(&mini, &[0.5_f32; 8], &[0.25_f32; 8], None)?;
        assert_eq!(mini_out.len(), 4);
        assert!(
            evaluate_unelided_mxu_pipeline_reference(&mini, &[0.5_f32; 8], &[0.25_f32; 2], None,)
                .is_err()
        );
    }

    let bwd_vliw = SwingModuloPipeliner::new(TpuGeneration::V6e)
        .schedule_flash_attention_backward_vliw(256, 256, 128, ElementType::Bf16)?;
    assert_eq!(bwd_vliw.q_tiles, 4);
    assert_eq!(bwd_vliw.kv_tiles, 4);
    assert_ne!(bwd_vliw.encoded_isa_bitstream.len(), 0);
    assert!(
        SwingModuloPipeliner::new(TpuGeneration::V6e)
            .schedule_flash_attention_backward_vliw(0, 256, 128, ElementType::Bf16)
            .is_err()
    );
    assert!(
        SwingModuloPipeliner::new(TpuGeneration::V6e)
            .schedule_flash_attention_backward_vliw(256, 0, 128, ElementType::Bf16)
            .is_err()
    );
    assert!(
        SwingModuloPipeliner::new(TpuGeneration::V6e)
            .schedule_flash_attention_backward_vliw(256, 256, 0, ElementType::Bf16)
            .is_err()
    );

    // Verify `spatial_partition_for_chip` & `execute_dual_tc_partitioned_unelided_gemm` (`0–1 ULP` parity)
    assert!(epi_plan.spatial_partition_for_chip(1).is_err());
    let p_dual = SwingModuloPipeliner::new(TpuGeneration::V5p)
        .schedule_unelided_full_matrix_gemm_with_epilogue(
            6,
            4,
            132,
            ElementType::Bf16,
            2,
            UnelidedVpuEpilogueKind::BiasSilu,
            UnelidedOutputDowncastKind::RneBf16,
        )?;
    let part0 = p_dual.spatial_partition_for_chip(0)?;
    let part1 = p_dual.spatial_partition_for_chip(1)?;
    assert_eq!(part0.tc0_row_start, 0);
    assert_eq!(part0.tc1_row_end, 3);
    assert_eq!(part1.tc0_row_start, 3);
    assert_eq!(part1.tc1_row_end, 6);
    assert!(
        part0.vmem_double_buffer_bytes_per_core
            <= crate::hal::ChipRegisterMap::for_generation(TpuGeneration::V5p)
                .vmem_capacity_bytes()
    );
    let lhs_6x132: Vec<f32> = (0_i16..(6 * 132))
        .map(|i| (f32::from(i % 17) - 8.0) * 0.125)
        .collect();
    let rhs_132x4: Vec<f32> = (0_i16..(132 * 4))
        .map(|i| (f32::from(i % 13) - 6.0) * 0.125)
        .collect();
    let (dual_out, max_ulp) = execute_dual_tc_partitioned_unelided_gemm(
        &p_dual,
        &lhs_6x132,
        &rhs_132x4,
        Some(&bias_4),
        UlpErrorBound(1),
    )?;
    assert_eq!(dual_out.len(), 24);
    assert_eq!(max_ulp, 0);

    // Single-row (`M = 1, N = 4`) dual-TC column-split branch + single-TC (`V6e`) inactive `TC1` branch + NaN/sign ULP helper branches
    let p_row1 = SwingModuloPipeliner::new(TpuGeneration::V4).schedule_unelided_full_matrix_gemm(
        1,
        4,
        4,
        ElementType::F8E4M3Fn,
        1,
    )?;
    let part_row1 = p_row1.spatial_partition_for_chip(0)?;
    assert_eq!(part_row1.tc0_col_end, 2);
    assert_eq!(part_row1.tc1_col_start, 2);
    let (_, ulp_row1) = execute_dual_tc_partitioned_unelided_gemm(
        &p_row1,
        &[0.5_f32; 4],
        &[0.25_f32; 16],
        None,
        UlpErrorBound(0),
    )?;
    assert_eq!(ulp_row1, 0);

    let p_1x1 = SwingModuloPipeliner::new(TpuGeneration::V6e).schedule_unelided_full_matrix_gemm(
        1,
        1,
        2,
        ElementType::F32,
        1,
    )?;
    let (_, ulp_1x1) = execute_dual_tc_partitioned_unelided_gemm(
        &p_1x1,
        &[f32::NAN, 1.0],
        &[1.0, 1.0],
        None,
        UlpErrorBound(0),
    )?;
    assert_eq!(ulp_1x1, 0);
    assert!(f32_ulp_distance(1.0, -1.0) > 0);
    assert_eq!(
        f32_ulp_distance(f32::from_bits(1.0_f32.to_bits() + 1), 1.0),
        1
    );
    assert!(verify_dual_tc_ulp_parity(&[1.0], &[1.0, 2.0], UlpErrorBound(1)).is_err());
    assert!(verify_dual_tc_ulp_parity(&[1.0], &[2.0], UlpErrorBound(1)).is_err());
    Ok(())
}

/// Exercises `1x1` dual-`TensorCore` `F8E5M2` partitions, empty sub-tile bounds, and `NaN`/signed-zero ULP checks.
#[test]
fn test_dual_tc_edge_partitions_and_ulp_zero_nan_branches() -> LibTpuResult<()> {
    let p_1x1_dual_f8e5m2 = SwingModuloPipeliner::new(TpuGeneration::V7x)
        .schedule_unelided_full_matrix_gemm(1, 1, 2, ElementType::F8E5M2, 2)?;
    let part_chip0 = p_1x1_dual_f8e5m2.spatial_partition_for_chip(0)?;
    let part_chip1 = p_1x1_dual_f8e5m2.spatial_partition_for_chip(1)?;
    assert_eq!(part_chip0.tc0_row_end, 1);
    assert_eq!(part_chip0.tc1_col_end, 0);
    assert_eq!(part_chip1.tc0_row_start, 1);
    assert_eq!(part_chip1.tc0_row_end, 1);

    let (_, ulp_f8e5m2) = execute_dual_tc_partitioned_unelided_gemm(
        &p_1x1_dual_f8e5m2,
        &[0.5_f32, -0.25_f32],
        &[0.25_f32, 0.5_f32],
        None,
        UlpErrorBound(0),
    )?;
    assert_eq!(ulp_f8e5m2, 0);

    let mut empty_out: [f32; 0] = [];
    eval_spatial_tc_submatrix(
        &p_1x1_dual_f8e5m2,
        &[0.5_f32, -0.25_f32],
        &[0.25_f32, 0.5_f32],
        None,
        (0, 1, 1, 1),
        &mut empty_out,
    );
    eval_spatial_tc_submatrix(
        &p_1x1_dual_f8e5m2,
        &[0.5_f32, -0.25_f32],
        &[0.25_f32, 0.5_f32],
        None,
        (0, 1, 0, 1),
        &mut empty_out,
    );

    assert!(f32_ulp_distance(f32::NAN, 1.0) > 0);
    assert_eq!(f32_ulp_distance(0.0, -0.0), 0);
    assert!(f32_ulp_distance(-0.0, 1.0) > 0);

    for tpu_gen in [
        TpuGeneration::V4,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let triple = SwingModuloPipeliner::new(tpu_gen).schedule_triple_buffered_bare_metal_gemm(
            2048,
            2048,
            2048,
            ElementType::Bf16,
            4,
            UnelidedVpuEpilogueKind::BiasSilu,
            UnelidedOutputDowncastKind::RneBf16,
        )?;
        assert_eq!(triple.vmem_buffer_depth, 3);
        let expected_mode = if tpu_gen.tensor_cores_per_chip() >= 2 {
            TensorCoreSpatialSplitMode::DualCoreSplitM
        } else {
            TensorCoreSpatialSplitMode::SingleCoreFullMatrix
        };
        assert_eq!(triple.spatial_split_mode, expected_mode);
        let part0 = triple.spatial_partition_for_chip(0)?;
        assert_eq!(part0.spatial_split_mode, expected_mode);
        assert!(part0.vmem_triple_buffer_bytes_per_core > part0.vmem_double_buffer_bytes_per_core);
    }
    let single_k_multi_out = SwingModuloPipeliner::new(TpuGeneration::V5p)
        .schedule_unelided_full_matrix_gemm(512, 512, 64, ElementType::Bf16, 1)?;
    assert_eq!(single_k_multi_out.vmem_buffer_depth, 2);
    let split_n_plan = SwingModuloPipeliner::new(TpuGeneration::V5p)
        .schedule_unelided_full_matrix_gemm(1, 4, 128, ElementType::Bf16, 1)?;
    assert_eq!(
        split_n_plan.spatial_split_mode,
        TensorCoreSpatialSplitMode::DualCoreSplitN
    );
    let single_1x1_plan = SwingModuloPipeliner::new(TpuGeneration::V5p)
        .schedule_unelided_full_matrix_gemm(1, 1, 128, ElementType::Bf16, 1)?;
    assert_eq!(
        single_1x1_plan.spatial_split_mode,
        TensorCoreSpatialSplitMode::SingleCoreFullMatrix
    );
    Ok(())
}
