//! Unit tests for `SPMEM` COO->CSR sorting, 4-subcore radix scatter, and 8-bank overlap.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::super::optimizers::SparseCoreGradientOptimizer;
#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_spmem_raw_gather_edge_cases() {
    // Empty table_bytes with non-empty index_bytes hits `total_elems == 0` when `num_indices > 0`
    let idx_zero = 0_i32.to_le_bytes();
    assert_eq!(
        EmbeddingGatherDedupEngine::forward_gather_raw_rows(&[], &idx_zero, ElementType::F32, 0,),
        Vec::<u8>::new()
    );
    // Oversized explicit_row_elems where `table_bytes.len() < row_byte_width` hits `table_bytes.get(..) == None`
    let undersized_out = EmbeddingGatherDedupEngine::forward_gather_raw_rows(
        &[0_u8; 4],
        &idx_zero,
        ElementType::F32,
        4,
    );
    assert_eq!(undersized_out, vec![0_u8; 16]);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_spmem_handshake_validation_and_short_table_safety() -> LibTpuResult<()> {
    let entries = [CooSparseEntry {
        sample_id: 0,
        row_id: 2,
        weight: 1.0,
    }];
    let opt = SparseCoreOptimizerConfig::new(SparseCoreGradientOptimizer::Sgd, 0.01);
    let mut short_table = vec![1.0_f32; 4];
    let (mut s_a, mut s_b, mut s_c) = (Vec::new(), Vec::new(), Vec::new());

    let v2_pipe = SparseCoreTensorCoreSyncPipeline::new(TpuGeneration::V2);
    assert!(
        v2_pipe
            .execute_forward_backward_handshake(
                4,
                4,
                1,
                &entries,
                EmbeddingCombiner::Sum,
                &opt,
                &mut short_table,
                &mut s_a,
                &mut s_b,
                &mut s_c,
                SyncFlagId(1),
                <[f32]>::to_vec,
            )
            .is_err()
    );

    let v7_pipe = SparseCoreTensorCoreSyncPipeline::new(TpuGeneration::V7x);
    for invalid_sf in [SyncFlagId(0), SyncFlagId(u32::from(u16::MAX))] {
        assert!(
            v7_pipe
                .execute_forward_backward_handshake(
                    4,
                    4,
                    1,
                    &entries,
                    EmbeddingCombiner::Sum,
                    &opt,
                    &mut short_table,
                    &mut s_a,
                    &mut s_b,
                    &mut s_c,
                    invalid_sf,
                    <[f32]>::to_vec,
                )
                .is_err()
        );
    }

    let rep = v7_pipe.execute_forward_backward_handshake(
        4,
        4,
        1,
        &entries,
        EmbeddingCombiner::Sum,
        &opt,
        &mut short_table,
        &mut s_a,
        &mut s_b,
        &mut s_c,
        SyncFlagId(8),
        |acts| vec![0.5_f32; acts.len()],
    )?;
    assert_eq!(rep.forward_activations, vec![0.0_f32; 4]);

    assert!(
        v7_pipe
            .execute_forward_backward_handshake(
                0,
                4,
                1,
                &entries,
                EmbeddingCombiner::Sum,
                &opt,
                &mut short_table,
                &mut s_a,
                &mut s_b,
                &mut s_c,
                SyncFlagId(8),
                <[f32]>::to_vec,
            )
            .is_err()
    );
    assert!(
        v7_pipe
            .execute_forward_backward_handshake(
                4,
                4,
                1,
                &entries,
                EmbeddingCombiner::Sum,
                &opt,
                &mut short_table,
                &mut s_a,
                &mut s_b,
                &mut s_c,
                SyncFlagId(8),
                |_| vec![1.0_f32; 1],
            )
            .is_err()
    );
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_unelided_sc0_sc3_coo_dma_queue_engine_all_optimizers_and_errors() -> LibTpuResult<()> {
    let buckets = CooDedupBucketCount::new(64)?;
    let dma_q = SparseCoreDmaQueueId::new(1)?;
    let entries = [
        CooSparseEntry {
            sample_id: 0,
            row_id: 0,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 1,
            weight: 0.5,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 2,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 3,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 1,
            weight: 1.5,
        },
    ];
    let upstream_grad = vec![0.25_f32; 2 * 4];

    // 1. Generation without SparseCore (V2) -> SparseCoreCooDmaQueueError
    let v2_eng = SparseCoreCooDmaQueueEngine::new(TpuGeneration::V2, 0);
    let mut tbl = vec![1.0_f32; 8 * 4];
    let mut s0 = vec![0.1_f32; 8 * 4];
    let mut s1 = vec![0.1_f32; 8 * 4];
    let mut s2 = vec![0.1_f32; 8 * 4];
    let adagrad_cfg = SparseCoreOptimizerConfig::new(
        SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
        0.05,
    );
    assert!(matches!(
        v2_eng.plan_and_execute_unelided_update(
            8,
            4,
            4,
            buckets,
            dma_q,
            EmbeddingMutationResidency::InPlaceDonatedHbm,
            &entries,
            &upstream_grad,
            2,
            &adagrad_cfg,
            &mut tbl,
            &mut s0,
            &mut s1,
            &mut s2,
            SyncFlagId(4),
        ),
        Err(LibTpuError::SparseCoreCooDmaQueueError(_))
    ));

    // 2. Validation errors: zero dims, bad SyncFlag, short upstream_grad, SPMEM overflow, OOB COO entry
    let v5p_eng = SparseCoreCooDmaQueueEngine::new(TpuGeneration::V5p, 0);
    for (rows, dim, bsz, sf, grad_len, tile_rows, oob_row) in [
        (
            0_usize,
            4_usize,
            2_usize,
            SyncFlagId(4),
            8_usize,
            4_usize,
            0_u32,
        ),
        (8, 0, 2, SyncFlagId(4), 8, 4, 0),
        (8, 4, 0, SyncFlagId(4), 8, 4, 0),
        (8, 4, 2, SyncFlagId(0), 8, 4, 0),
        (8, 4, 2, SyncFlagId(u32::from(u16::MAX)), 8, 4, 0),
        (8, 4, 2, SyncFlagId(4), 2, 4, 0),
        (8, 4, 2, SyncFlagId(4), 8, 50_000, 0),
        (8, 4, 2, SyncFlagId(4), 8, 4, 99),
    ] {
        let bad_entries = [CooSparseEntry {
            sample_id: 0,
            row_id: oob_row,
            weight: 1.0,
        }];
        let bad_grad = vec![0.1_f32; grad_len];
        assert!(matches!(
            v5p_eng.plan_and_execute_unelided_update(
                rows,
                dim,
                tile_rows,
                buckets,
                dma_q,
                EmbeddingMutationResidency::PhysicalSparseCoreDma,
                &bad_entries,
                &bad_grad,
                bsz,
                &adagrad_cfg,
                &mut tbl,
                &mut s0,
                &mut s1,
                &mut s2,
                sf,
            ),
            Err(LibTpuError::SparseCoreCooDmaQueueError(_))
        ));
    }

    // OOB sample_id branch
    let oob_sample = [CooSparseEntry {
        sample_id: 5,
        row_id: 0,
        weight: 1.0,
    }];
    assert!(matches!(
        v5p_eng.plan_and_execute_unelided_update(
            8,
            4,
            4,
            buckets,
            dma_q,
            EmbeddingMutationResidency::PhysicalSparseCoreDma,
            &oob_sample,
            &upstream_grad,
            2,
            &adagrad_cfg,
            &mut tbl,
            &mut s0,
            &mut s1,
            &mut s2,
            SyncFlagId(4),
        ),
        Err(LibTpuError::SparseCoreCooDmaQueueError(_))
    ));

    // 3. Execute V2 (4-subcore V5p & 2-subcore V5e) and V3 (2-subcore V6e & 4-subcore V7x) across all 19 optimizers
    for (tpu_gen, expected_subcores, bundle_bytes, res_mode) in [
        (
            TpuGeneration::V5p,
            4_usize,
            16_usize,
            EmbeddingMutationResidency::PhysicalSparseCoreDma,
        ),
        (
            TpuGeneration::V5e,
            2_usize,
            16_usize,
            EmbeddingMutationResidency::ProbedDeltaElided,
        ),
        (
            TpuGeneration::V6e,
            2_usize,
            24_usize,
            EmbeddingMutationResidency::InPlaceDonatedHbm,
        ),
        (
            TpuGeneration::V7x,
            4_usize,
            24_usize,
            EmbeddingMutationResidency::PhysicalSparseCoreDma,
        ),
    ] {
        let eng = SparseCoreCooDmaQueueEngine::new(tpu_gen, 0);
        let all_19 = [
            SparseCoreGradientOptimizer::Sgd,
            SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
            SparseCoreGradientOptimizer::AdagradMomentum {
                momentum: 0.9,
                use_nesterov: true,
                exponent: 2.0,
                beta2: 0.99,
                epsilon: 1.0e-8,
            },
            SparseCoreGradientOptimizer::BoundedAdagrad {
                update_accumulator_first: true,
                max_var_update: 1.0,
                max_accumulator: 10.0,
            },
            SparseCoreGradientOptimizer::MdlAdagradLight {
                l2: 1.0e-4,
                lr_power: -0.5,
                min_servable_mdl_benefit: 0.01,
                mdl_benefit_rampup_coeff: 0.5,
            },
            SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
                l1_regularization_strength: 1.0e-4,
                l2_regularization_strength: 1.0e-4,
                probability_exponent: 0.5,
                max_lr_multiplier: 4.0,
                accumulator_decay: 0.99,
            },
            SparseCoreGradientOptimizer::ProximalAdagrad {
                l1: 1.0e-4,
                l2: 1.0e-4,
            },
            SparseCoreGradientOptimizer::Adam {
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1.0e-8,
                use_non_lazy_adam: false,
                use_sum_inside_sqrt: true,
            },
            SparseCoreGradientOptimizer::Ftrl {
                l1: 1.0e-4,
                l2: 1.0e-4,
                lr_power: -0.5,
                beta: 1.0,
                multiply_linear_by_lr: false,
            },
            SparseCoreGradientOptimizer::Lion {
                beta1: 0.9,
                beta2: 0.99,
            },
            SparseCoreGradientOptimizer::Momentum {
                momentum: 0.9,
                use_nesterov: true,
            },
            SparseCoreGradientOptimizer::RmsProp {
                rho: 0.9,
                momentum: 0.0,
                epsilon: 1.0e-8,
            },
            SparseCoreGradientOptimizer::CenteredRmsProp {
                rho: 0.9,
                momentum: 0.0,
                epsilon: 1.0e-8,
            },
            SparseCoreGradientOptimizer::OnlineYogi {
                l1: 1.0e-4,
                l2: 1.0e-4,
                beta2: 0.999,
            },
            SparseCoreGradientOptimizer::ProximalYogi {
                l1: 1.0e-4,
                l2: 1.0e-4,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1.0e-8,
            },
            SparseCoreGradientOptimizer::Assign,
            SparseCoreGradientOptimizer::FrequencyEstimator {
                tau: 10.0,
                max_delta: 5.0,
                outlier_threshold: 100.0,
                weight_exponent: 0.5,
            },
            SparseCoreGradientOptimizer::UserDefinedProgram {
                program: Box::default(),
            },
            SparseCoreGradientOptimizer::Adadelta {
                rho: 0.95,
                epsilon: 1.0e-6,
            },
        ];
        for opt in all_19 {
            let cfg = SparseCoreOptimizerConfig::new(opt, 0.01);
            let mut w_buf = vec![1.0_f32; 8 * 4];
            let mut a_buf = vec![0.1_f32; 8 * 4];
            let mut b_buf = vec![0.1_f32; 8 * 4];
            let mut c_buf = vec![0.1_f32; 8 * 4];
            let plan = eng.plan_and_execute_unelided_update(
                8,
                4,
                4,
                buckets,
                dma_q,
                res_mode,
                &entries,
                &upstream_grad,
                2,
                &cfg,
                &mut w_buf,
                &mut a_buf,
                &mut b_buf,
                &mut c_buf,
                SyncFlagId(10),
            )?;
            assert_eq!(plan.cloned_table_bytes, 0);
            assert_eq!(plan.subcore_descriptors.len(), expected_subcores);
            assert_eq!(
                plan.active_subcore_mask.active_subcore_count() as usize,
                expected_subcores
            );
            for desc in &plan.subcore_descriptors {
                assert_eq!(desc.encoded_bitstream.len() % bundle_bytes, 0);
                assert_ne!(desc.spmem_pong_window.0, desc.spmem_ping_window.0);
            }
        }
    }
    Ok(())
}

/// Exercises `execute_parallel_4subcore_radix_scatter_update` dimension, buffer, and `sample_id` bounds guards.
#[test]
fn test_parallel_4subcore_radix_scatter_validation_guards() -> LibTpuResult<()> {
    let eng = SparseCoreCooDmaQueueEngine::new(TpuGeneration::V6e, 0);
    let buckets = CooDedupBucketCount::new(16)?;
    let dma_q = SparseCoreDmaQueueId(0);
    let sem_pair = TcScOverlapSemaphorePair::new(SyncFlagId(2), SyncFlagId(3))?;
    let opt_cfg = SparseCoreOptimizerConfig::new(SparseCoreGradientOptimizer::Sgd, 0.05);
    let mut tbl = vec![1.0_f32; 16];

    for (rows, dim, batch, grad_len) in [
        (0_usize, 2_usize, 2_usize, 4_usize),
        (8, 0, 2, 4),
        (8, 2, 0, 4),
        (8, 2, 2, 2),
    ] {
        let grad = vec![0.5_f32; grad_len];
        assert!(matches!(
            eng.execute_parallel_4subcore_radix_scatter_update(
                rows,
                dim,
                4,
                SpmemByteOffset(0),
                buckets,
                dma_q,
                sem_pair,
                &[],
                &grad,
                batch,
                &opt_cfg,
                &mut tbl,
                &mut [],
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
    }

    let oob_sample_entry = [CooSparseEntry {
        sample_id: 2,
        row_id: 0,
        weight: 1.0,
    }];
    assert!(matches!(
        eng.execute_parallel_4subcore_radix_scatter_update(
            8,
            2,
            4,
            SpmemByteOffset(0),
            buckets,
            dma_q,
            sem_pair,
            &oob_sample_entry,
            &[0.5_f32; 4],
            2,
            &opt_cfg,
            &mut tbl,
            &mut [],
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    Ok(())
}

/// Exercises multi-entry per-bank radix sorting (`sort_unstable_by_key` closure) across `> 65,536` rows.
#[test]
fn test_parallel_4subcore_radix_scatter_multi_entry_bank_sort() -> LibTpuResult<()> {
    let eng = SparseCoreCooDmaQueueEngine::new(TpuGeneration::V6e, 0);
    let buckets = CooDedupBucketCount::new(16)?;
    let dma_q = SparseCoreDmaQueueId(0);
    let sem_pair = TcScOverlapSemaphorePair::new(SyncFlagId(2), SyncFlagId(3))?;
    let opt_cfg = SparseCoreOptimizerConfig::new(SparseCoreGradientOptimizer::Sgd, 0.05);
    let same_bank_entries = [
        CooSparseEntry {
            sample_id: 1,
            row_id: 65_544,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 0,
            weight: 0.5,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 4,
            weight: 1.5,
        },
    ];
    let mut large_tbl = vec![1.0_f32; 70_000 * 2];
    let plan = eng.execute_parallel_4subcore_radix_scatter_update(
        70_000,
        2,
        8,
        SpmemByteOffset(0),
        buckets,
        dma_q,
        sem_pair,
        &same_bank_entries,
        &[0.25_f32; 4],
        2,
        &opt_cfg,
        &mut large_tbl,
        &mut [],
        &mut [],
        &mut [],
    )?;
    assert_eq!(plan.subcore_descriptors.len(), 4);
    assert_eq!(
        plan.subcore_descriptors
            .first()
            .map(|d| d.unique_row_ids.as_slice()),
        Some([0_u32, 4, 65_544].as_slice())
    );
    Ok(())
}

/// Exercises `EightBankSpmemPingPongScheduler` across `16M`–`64M`-row vocabulary tables, `V2`/`V3` descriptor versions, `0x0F`/`0xF0` bank alternation,
///
/// full (`10_000` bps) and partial `TC0`/`TC1` hiding, and all validation error branches.
#[test]
fn test_eight_bank_spmem_ping_pong_scheduler_16m_to_64m_rows() -> LibTpuResult<()> {
    let sem = TcScOverlapSemaphorePair::new(SyncFlagId(8), SyncFlagId(9))?;
    let trillium_sched = EightBankSpmemPingPongScheduler::new(TpuGeneration::V6e, 0);
    let plan_64m =
        trillium_sched.plan_eight_bank_ping_pong_overlap(67_108_864, 16_384, 32, sem, 1_000_000)?;
    assert_eq!(plan_64m.descriptor_version, 3);
    assert_eq!(plan_64m.hidden_behind_tc_bps, 10_000);
    assert!(plan_64m.stages.len() >= 2);
    assert_eq!(
        plan_64m.stages.first().map(|s| s.spmem_bank_mask),
        Some(0x0F)
    );
    assert_eq!(
        plan_64m.stages.get(1).map(|s| s.spmem_bank_mask),
        Some(0xF0)
    );

    let viper_sched = EightBankSpmemPingPongScheduler::new(TpuGeneration::V5p, 1);
    let partial = viper_sched.plan_eight_bank_ping_pong_overlap(16_777_216, 4096, 16, sem, 512)?;
    assert_eq!(partial.descriptor_version, 2);
    assert!(partial.hidden_behind_tc_bps < 10_000);

    // Non-SparseCore generation and invalid bounds -> `SparseCoreHardwareDoorbellError`
    assert!(matches!(
        EightBankSpmemPingPongScheduler::new(TpuGeneration::V2, 0)
            .plan_eight_bank_ping_pong_overlap(16_777_216, 64, 16, sem, 100),
        Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
    ));
    for (vocab, uniq, dim) in [
        (0_u64, 16_u32, 8_u32),
        (1024, 0, 8),
        (1024, 16, 0),
        (8, 16, 8),
    ] {
        assert!(matches!(
            trillium_sched.plan_eight_bank_ping_pong_overlap(vocab, uniq, dim, sem, 100),
            Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
        ));
    }
    Ok(())
}
