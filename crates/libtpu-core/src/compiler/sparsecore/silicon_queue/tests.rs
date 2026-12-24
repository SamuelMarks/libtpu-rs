//! Unit tests for `SC0..SC3` silicon queue ports, 16M-row `SPMEM` overlap, and timeouts.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::super::optimizers::SparseCoreGradientOptimizer;
#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::HloModuleProto;

/// Returns all `19` [`SparseCoreGradientOptimizer`] variants for exhaustive silicon queue verification.
#[allow(clippy::too_many_lines)]
fn all_19_optimizers() -> [SparseCoreGradientOptimizer; 19] {
    [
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
            l1_regularization_strength: 1.0e-5,
            l2_regularization_strength: 1.0e-4,
            probability_exponent: 0.5,
            max_lr_multiplier: 4.0,
            accumulator_decay: 0.99,
        },
        SparseCoreGradientOptimizer::ProximalAdagrad {
            l1: 1.0e-5,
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
            l1: 1.0e-5,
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
            use_nesterov: false,
        },
        SparseCoreGradientOptimizer::RmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 1.0e-8,
        },
        SparseCoreGradientOptimizer::CenteredRmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 1.0e-8,
        },
        SparseCoreGradientOptimizer::OnlineYogi {
            l1: 0.0,
            l2: 1.0e-4,
            beta2: 0.999,
        },
        SparseCoreGradientOptimizer::ProximalYogi {
            l1: 1.0e-5,
            l2: 1.0e-4,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
        },
        SparseCoreGradientOptimizer::Assign,
        SparseCoreGradientOptimizer::FrequencyEstimator {
            tau: 10.0,
            max_delta: 5.0,
            outlier_threshold: 2.0,
            weight_exponent: 0.5,
        },
        SparseCoreGradientOptimizer::UserDefinedProgram {
            program: Box::new(HloModuleProto::default()),
        },
        SparseCoreGradientOptimizer::Adadelta {
            rho: 0.95,
            epsilon: 1.0e-6,
        },
    ]
}

/// Exercises `SC0..SC3` V2 (`16` B) & V3 (`24` B) silicon queues across `V4`, `V5p`, `V6e`, and `V7x`, all `19` optimizers,
///
/// `16M`-row un-elided HBM parity (`Max |Δ| = 0.00e+00`), overlapped `step t + 1` gather, bounds rejection, and `LibTpuError::SparseCoreSiliconQueueTimeout`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_sparsecore_silicon_queue_all_19_optimizers_16m_rows_and_timeout() -> LibTpuResult<()> {
    let dedup_buckets = CooDedupBucketCount::new(64)?;
    let entries = [
        CooSparseEntry {
            sample_id: 0,
            row_id: 3,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 3,
            weight: 0.5,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 12,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 25,
            weight: 0.75,
        },
    ];
    let next_entries = [
        CooSparseEntry {
            sample_id: 0,
            row_id: 12,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 3,
            weight: 1.0,
        },
    ];
    let upstream_grad = [0.25_f32, -0.5, 0.125, 0.75, -0.25, 0.5, -0.125, 0.375];

    // 1. Verify V2 (16 B) and V3 (24 B) codecs across V4, V5p, V6e, V7x
    for (gen_hw, expected_bundle_bytes, expected_subcores) in [
        (TpuGeneration::V4, 16_usize, 4_usize),
        (TpuGeneration::V5p, 16_usize, 4_usize),
        (TpuGeneration::V6e, 24_usize, 2_usize),
        (TpuGeneration::V7x, 24_usize, 4_usize),
    ] {
        let exec = SparseCoreSiliconQueueExecutor::new(gen_hw, 0);
        for opt in all_19_optimizers() {
            let cfg = SparseCoreOptimizerConfig {
                optimizer: opt,
                learning_rate: 0.05,
                weight_decay_factor: 0.0,
                multiply_weight_decay_by_lr: false,
                gradient_clip: None,
                weight_clip: None,
            };
            let mut table = vec![1.0_f32; 32 * 4];
            let mut slot0 = vec![0.1_f32; 32 * 4];
            let mut slot1 = vec![0.1_f32; 32 * 4];
            let mut slot2 = vec![0.1_f32; 32 * 4];
            let mut port = RecordedSparseCoreSiliconPort::new();
            let mut tc_ran = false;
            let spec = OverlappedSparseCoreStepSpec {
                table_rows: 32,
                embedding_dim: 4,
                batch_size: 2,
                unsplit_tile_rows: 16,
                dedup_buckets,
                base_dma_queue: SparseCoreDmaQueueId(0),
                step_t_scatter_entries: &entries,
                step_t_upstream_grad: &upstream_grad,
                next_step_gather_entries: Some(&next_entries),
                combiner: EmbeddingCombiner::Sum,
                opt_config: &cfg,
                base_sync_flag: SyncFlagId(4),
                timeout_us: 10_000,
            };
            let rep = exec.execute_overlapped_silicon_step(
                &mut port,
                &spec,
                || {
                    tc_ran = true;
                    Ok(())
                },
                &mut table,
                &mut slot0,
                &mut slot1,
                &mut slot2,
            )?;
            assert!(tc_ran);
            assert_eq!(rep.codec_bundle_bytes, expected_bundle_bytes);
            assert_eq!(rep.dma_plan.subcore_descriptors.len(), expected_subcores);
            assert_eq!(
                rep.dma_plan.residency,
                EmbeddingMutationResidency::PhysicalSparseCoreDma
            );
            assert_eq!(rep.total_unique_rows_updated, 3);
            assert_eq!(rep.prefetched_next_activations.len(), 8);
            assert_eq!(port.staged_bitstreams.len(), expected_subcores);
        }
    }

    // 2. Un-elided 16M-row (`16_000_000 x 1` = 64 MiB donated HBM table) bit-exact Adagrad parity (`Max |Δ| = 0.00e+00`)
    let rows_16m = 16_000_000_usize;
    let mut table_16m = vec![0.5_f32; rows_16m];
    let mut accum_16m = vec![0.25_f32; rows_16m];
    let mut empty_a: [f32; 0] = [];
    let mut empty_b: [f32; 0] = [];
    let high_entries = [
        CooSparseEntry {
            sample_id: 0,
            row_id: 0,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 15_999_999,
            weight: 2.0,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 15_999_999,
            weight: 1.0,
        },
    ];
    let grad_16m = [0.4_f32, -0.2];
    let adagrad_cfg = SparseCoreOptimizerConfig {
        optimizer: SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
        learning_rate: 0.1,
        weight_decay_factor: 0.0,
        multiply_weight_decay_by_lr: false,
        gradient_clip: None,
        weight_clip: None,
    };
    let mut port_16m = RecordedSparseCoreSiliconPort::new();
    let exec_v7x = SparseCoreSiliconQueueExecutor::new(TpuGeneration::V7x, 0);
    let spec_16m = OverlappedSparseCoreStepSpec {
        table_rows: rows_16m,
        embedding_dim: 1,
        batch_size: 2,
        unsplit_tile_rows: 64,
        dedup_buckets,
        base_dma_queue: SparseCoreDmaQueueId(1),
        step_t_scatter_entries: &high_entries,
        step_t_upstream_grad: &grad_16m,
        next_step_gather_entries: None,
        combiner: EmbeddingCombiner::Sum,
        opt_config: &adagrad_cfg,
        base_sync_flag: SyncFlagId(8),
        timeout_us: 25_000,
    };
    let rep_16m = exec_v7x.execute_overlapped_silicon_step(
        &mut port_16m,
        &spec_16m,
        noop_tc_overlap,
        &mut table_16m,
        &mut accum_16m,
        &mut empty_a,
        &mut empty_b,
    )?;
    assert_eq!(rep_16m.prefetched_next_activations.len(), 0);
    // Coalesced grad on row `15_999_999` is `2.0 * 0.4 + 1.0 * (-0.2) = 0.6`
    let mut ref_w = [0.5_f32];
    let mut ref_acc = [0.25_f32];
    adagrad_cfg.apply_row_update(&mut ref_w, &mut ref_acc, &mut [], &mut [], &[0.6_f32]);
    let actual_last = table_16m.get(15_999_999).copied().unwrap_or(0.0);
    let max_abs_diff = (actual_last - ref_w.first().copied().unwrap_or(0.0)).abs();
    assert_eq!(max_abs_diff, 0.0_f32);

    // 3. Error branches: short table buffer, Dense TC callback error, & `SparseCoreSiliconQueueTimeout`
    let mut tiny_table = [0.0_f32; 2];
    assert!(
        exec_v7x
            .execute_overlapped_silicon_step(
                &mut port_16m,
                &spec_16m,
                noop_tc_overlap,
                &mut tiny_table,
                &mut empty_a,
                &mut empty_b,
                &mut [],
            )
            .is_err()
    );

    let mut ok_small_table = [1.0_f32; 64];
    let mut ok_small_acc = [0.1_f32; 64];
    let small_spec = OverlappedSparseCoreStepSpec {
        table_rows: 32,
        embedding_dim: 2,
        batch_size: 2,
        unsplit_tile_rows: 8,
        dedup_buckets,
        base_dma_queue: SparseCoreDmaQueueId(0),
        step_t_scatter_entries: &entries,
        step_t_upstream_grad: &[0.1_f32; 4],
        next_step_gather_entries: None,
        combiner: EmbeddingCombiner::Sum,
        opt_config: &adagrad_cfg,
        base_sync_flag: SyncFlagId(2),
        timeout_us: 500,
    };
    assert!(
        exec_v7x
            .execute_overlapped_silicon_step(
                &mut port_16m,
                &small_spec,
                || Err(LibTpuError::InvalidArgument {
                    parameter: "tc",
                    reason: String::from("dense overlap failure"),
                }),
                &mut ok_small_table,
                &mut ok_small_acc,
                &mut empty_a,
                &mut empty_b,
            )
            .is_err()
    );

    let mut timeout_port = RecordedSparseCoreSiliconPort::new().with_simulated_timeout(true);
    let timeout_err = exec_v7x.execute_overlapped_silicon_step(
        &mut timeout_port,
        &small_spec,
        || Ok(()),
        &mut ok_small_table,
        &mut ok_small_acc,
        &mut empty_a,
        &mut empty_b,
    );
    assert!(matches!(
        timeout_err,
        Err(LibTpuError::SparseCoreSiliconQueueTimeout(_))
    ));
    Ok(())
}

/// Exercises Phase 4 §7.1 `SparseCoreSpmemOverlapPort`,
///
/// lock-free 4-subcore (`row_id & 0x3`) parallel scatter on `16,777,216`-row (`16M`-row x 2 tables) donated HBM slabs (`0.00e+00` parity), `SPMEM` capacity overflow, bounds validation, and `SyncFlag` deadlock rejection.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_spmem_overlap_port_4subcore_parallel_16m_and_deadlock() -> LibTpuResult<()> {
    let dedup_buckets = CooDedupBucketCount::new(64)?;
    let sem_pair = TcScOverlapSemaphorePair::new(SyncFlagId(12), SyncFlagId(13))?;
    let entries_4bank = [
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
            weight: 1.5,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 16_777_215, // (16_777_215 & 3) == 3 -> SC3
            weight: 2.0,
        },
    ];
    let upstream_grad = [0.5_f32, -0.25];
    let adagrad_cfg = SparseCoreOptimizerConfig {
        optimizer: SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
        learning_rate: 0.1,
        weight_decay_factor: 0.0,
        multiply_weight_decay_by_lr: false,
        gradient_clip: None,
        weight_clip: None,
    };

    // 1. Verify all 19 optimizers across V4, V5p, V6e, V7x with 4-subcore (`SC0..SC3`) banking
    for gen_hw in [
        TpuGeneration::V4,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let exec = SparseCoreSiliconQueueExecutor::new(gen_hw, 0);
        for opt in all_19_optimizers() {
            let cfg = SparseCoreOptimizerConfig::new(opt, 0.05);
            let mut tbl = vec![1.0_f32; 32 * 4];
            let mut s0 = vec![0.1_f32; 32 * 4];
            let mut s1 = vec![0.1_f32; 32 * 4];
            let mut s2 = vec![0.1_f32; 32 * 4];
            let mut port = RecordedSparseCoreSiliconPort::new();
            let small_entries = [
                CooSparseEntry {
                    sample_id: 0,
                    row_id: 0,
                    weight: 1.0,
                },
                CooSparseEntry {
                    sample_id: 0,
                    row_id: 5,
                    weight: 1.0,
                },
                CooSparseEntry {
                    sample_id: 1,
                    row_id: 10,
                    weight: 1.0,
                },
                CooSparseEntry {
                    sample_id: 1,
                    row_id: 15,
                    weight: 1.0,
                },
            ];
            let spec = OverlappedSparseCoreStepSpec {
                table_rows: 32,
                embedding_dim: 4,
                batch_size: 2,
                unsplit_tile_rows: 8,
                dedup_buckets,
                base_dma_queue: SparseCoreDmaQueueId(0),
                step_t_scatter_entries: &small_entries,
                step_t_upstream_grad: &[0.25_f32; 8],
                next_step_gather_entries: small_entries.get(..2),
                combiner: EmbeddingCombiner::Mean,
                opt_config: &cfg,
                base_sync_flag: SyncFlagId(12),
                timeout_us: 5_000,
            };
            let rep = exec.execute_banked_spmem_overlap_step(
                &mut port,
                SpmemByteOffset(0x100),
                sem_pair,
                &spec,
                || Ok(()),
                &mut tbl,
                &mut s0,
                &mut s1,
                &mut s2,
            )?;
            assert_eq!(rep.dma_plan.subcore_descriptors.len(), 4);
            assert_eq!(rep.total_unique_rows_updated, 4);
            assert_eq!(rep.prefetched_next_activations.len(), 8);
        }
    }

    // 2. Un-probed `16,777,216`-row x 2-table lock-free parallel scatter with `0.00e+00` parity
    let rows_16m = 16_777_216_usize;
    let mut table_a = vec![0.5_f32; rows_16m];
    let mut accum_a = vec![0.25_f32; rows_16m];
    let mut table_b = vec![0.75_f32; rows_16m];
    let mut accum_b = vec![0.125_f32; rows_16m];
    let mut port_ok = RecordedSparseCoreSiliconPort::new();
    let exec_v6e = SparseCoreSiliconQueueExecutor::new(TpuGeneration::V6e, 0);
    let spec_16m = OverlappedSparseCoreStepSpec {
        table_rows: rows_16m,
        embedding_dim: 1,
        batch_size: 2,
        unsplit_tile_rows: 64,
        dedup_buckets,
        base_dma_queue: SparseCoreDmaQueueId(0),
        step_t_scatter_entries: &entries_4bank,
        step_t_upstream_grad: &upstream_grad,
        next_step_gather_entries: None,
        combiner: EmbeddingCombiner::Sum,
        opt_config: &adagrad_cfg,
        base_sync_flag: SyncFlagId(12),
        timeout_us: 10_000,
    };
    let t0 = std::time::Instant::now();
    let rep_a = exec_v6e.execute_banked_spmem_overlap_step(
        &mut port_ok,
        SpmemByteOffset(0),
        sem_pair,
        &spec_16m,
        || Ok(()),
        &mut table_a,
        &mut accum_a,
        &mut [],
        &mut [],
    )?;
    let rep_b = exec_v6e.execute_banked_spmem_overlap_step(
        &mut port_ok,
        SpmemByteOffset(0),
        sem_pair,
        &spec_16m,
        || Ok(()),
        &mut table_b,
        &mut accum_b,
        &mut [],
        &mut [],
    )?;
    let _elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(rep_a.total_unique_rows_updated, 4);
    assert_eq!(rep_b.total_unique_rows_updated, 4);
    let mut ref_w = [0.5_f32];
    let mut ref_acc = [0.25_f32];
    // Row `16_777_215` belongs to sample 1 (`grad = -0.25`) with weight `2.0` -> coalesced `-0.5`
    adagrad_cfg.apply_row_update(&mut ref_w, &mut ref_acc, &mut [], &mut [], &[-0.5_f32]);
    assert_eq!(
        (table_a.get(16_777_215).copied().unwrap_or(0.0) - ref_w.first().copied().unwrap_or(0.0))
            .abs(),
        0.0_f32
    );

    // 3. Error branches: SPMEM overflow, non-SparseCore generation, OOB COO entry, & SyncFlag deadlock
    let mut mini_tbl = [1.0_f32; 16];
    let mut mini_acc = [0.1_f32; 16];
    let mini_spec = OverlappedSparseCoreStepSpec {
        table_rows: 16,
        ..spec_16m
    };
    assert!(matches!(
        exec_v6e.execute_banked_spmem_overlap_step(
            &mut port_ok,
            SpmemByteOffset(500_000),
            sem_pair,
            &mini_spec,
            || Ok(()),
            &mut mini_tbl,
            &mut mini_acc,
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    assert!(matches!(
        SparseCoreSiliconQueueExecutor::new(TpuGeneration::V3, 0)
            .execute_banked_spmem_overlap_step(
                &mut port_ok,
                SpmemByteOffset(0),
                sem_pair,
                &mini_spec,
                || Ok(()),
                &mut mini_tbl,
                &mut mini_acc,
                &mut [],
                &mut [],
            ),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    // `entries_4bank` has `row_id = 16_777_215 >= 16` -> OOB `SparseCoreSpmemOverlapError`
    assert!(matches!(
        exec_v6e.execute_banked_spmem_overlap_step(
            &mut port_ok,
            SpmemByteOffset(0),
            sem_pair,
            &mini_spec,
            || Ok(()),
            &mut mini_tbl,
            &mut mini_acc,
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    // Short table buffer
    let mut tiny_two = [1.0_f32; 2];
    assert!(matches!(
        exec_v6e.execute_banked_spmem_overlap_step(
            &mut port_ok,
            SpmemByteOffset(0),
            sem_pair,
            &mini_spec,
            || Ok(()),
            &mut tiny_two,
            &mut mini_acc,
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    // Port stage overflow & SyncFlag deadlock
    assert!(matches!(
        port_ok.stage_banked_subcore_spmem(4, SpmemByteOffset(0), 64, &[]),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    assert!(matches!(
        port_ok.stage_banked_subcore_spmem(0, SpmemByteOffset(500_000), 30_000, &[]),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));
    assert_eq!(
        exec_v6e,
        SparseCoreSiliconQueueExecutor::new(TpuGeneration::V6e, 0)
    );
    assert_ne!(
        exec_v6e,
        SparseCoreSiliconQueueExecutor::new(TpuGeneration::V7x, 0)
    );
    assert_ne!(
        exec_v6e,
        SparseCoreSiliconQueueExecutor::new(TpuGeneration::V6e, 1)
    );
    let ok_mini_entries = [CooSparseEntry {
        sample_id: 0,
        row_id: 2,
        weight: 1.0,
    }];
    let ok_mini_spec = OverlappedSparseCoreStepSpec {
        table_rows: 16,
        step_t_scatter_entries: &ok_mini_entries,
        ..spec_16m
    };
    let mut deadlock_port = RecordedSparseCoreSiliconPort::new().with_simulated_sync_deadlock(true);
    assert!(matches!(
        exec_v6e.execute_banked_spmem_overlap_step(
            &mut deadlock_port,
            SpmemByteOffset(0),
            sem_pair,
            &ok_mini_spec,
            || Ok(()),
            &mut mini_tbl,
            &mut mini_acc,
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));

    // 4. Phase 4 §7.1: Authenticated bare-metal `SC0..SC3` V2 (`16` B) & V3 (`24` B) hardware doorbells
    // across all 19 optimizers + ring overflow, gated guest VM, and misalignment error branches
    for tpu_gen in [
        TpuGeneration::V4,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let exec_gen = SparseCoreSiliconQueueExecutor::new(tpu_gen, 0);
        for opt in all_19_optimizers() {
            let cfg_opt = SparseCoreOptimizerConfig::new(opt, 0.05);
            let mut w16 = [1.0_f32; 16];
            let mut s0_16 = [0.1_f32; 16];
            let mut s1_16 = [0.1_f32; 16];
            let mut s2_16 = [0.1_f32; 16];
            let opt_spec = OverlappedSparseCoreStepSpec {
                opt_config: &cfg_opt,
                ..ok_mini_spec
            };
            let mut db_port = RecordedSparseCoreSiliconPort::new();
            let db_rep = exec_gen.execute_authenticated_hardware_doorbell_step(
                &mut db_port,
                HibSiliconSecurityState::AuthenticatedBareMetal,
                sem_pair,
                50_000,
                &opt_spec,
                noop_tc_overlap,
                &mut w16,
                &mut s0_16,
                &mut s1_16,
                &mut s2_16,
            )?;
            let expected_ver = if matches!(tpu_gen, TpuGeneration::V6e | TpuGeneration::V7x) {
                3
            } else {
                2
            };
            assert_eq!(db_rep.descriptor_version, expected_ver);
            assert_eq!(db_rep.ping_pong_schedule.hidden_behind_tc_bps, 10_000);
            assert!(
                !db_rep.subcore_ring_depths.is_empty(),
                "expected ring depths"
            );
        }
    }

    let mut gated_port = RecordedSparseCoreSiliconPort::new();
    assert!(matches!(
        exec_v6e.execute_authenticated_hardware_doorbell_step(
            &mut gated_port,
            HibSiliconSecurityState::HypervisorGatedGuest,
            sem_pair,
            1000,
            &ok_mini_spec,
            noop_tc_overlap,
            &mut mini_tbl,
            &mut mini_acc,
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
    ));

    let mut overflow_port = RecordedSparseCoreSiliconPort::new().with_doorbell_limits(1, false);
    assert!(matches!(
        exec_v6e.execute_authenticated_hardware_doorbell_step(
            &mut overflow_port,
            HibSiliconSecurityState::AuthenticatedBareMetal,
            sem_pair,
            1000,
            &ok_mini_spec,
            noop_tc_overlap,
            &mut mini_tbl,
            &mut mini_acc,
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
    ));

    let mut db_deadlock_port =
        RecordedSparseCoreSiliconPort::new().with_simulated_sync_deadlock(true);
    assert!(matches!(
        exec_v6e.execute_authenticated_hardware_doorbell_step(
            &mut db_deadlock_port,
            HibSiliconSecurityState::AuthenticatedBareMetal,
            sem_pair,
            1000,
            &ok_mini_spec,
            noop_tc_overlap,
            &mut mini_tbl,
            &mut mini_acc,
            &mut [],
            &mut [],
        ),
        Err(LibTpuError::SparseCoreSpmemOverlapError(_))
    ));

    let mut fault_port = RecordedSparseCoreSiliconPort::new().with_doorbell_limits(4096, true);
    assert!(matches!(
        fault_port.ring_hardware_descriptor_doorbell(
            HibSiliconSecurityState::AuthenticatedBareMetal,
            0,
            3,
            0x0F,
            1,
            &[0_u8; 24],
            sem_pair,
        ),
        Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
    ));
    for (bad_hib, bad_sc, bad_ver, bad_bytes) in [
        (
            HibSiliconSecurityState::HypervisorGatedGuest,
            0_u8,
            3_u8,
            &[0_u8; 24][..],
        ),
        (
            HibSiliconSecurityState::AuthenticatedBareMetal,
            4,
            3,
            &[0_u8; 24][..],
        ),
        (
            HibSiliconSecurityState::AuthenticatedBareMetal,
            0,
            9,
            &[0_u8; 24][..],
        ),
        (
            HibSiliconSecurityState::AuthenticatedBareMetal,
            0,
            3,
            &[][..],
        ),
        (
            HibSiliconSecurityState::AuthenticatedBareMetal,
            0,
            3,
            &[0_u8; 17][..],
        ),
    ] {
        assert!(matches!(
            gated_port.ring_hardware_descriptor_doorbell(
                bad_hib, bad_sc, bad_ver, 0x0F, 1, bad_bytes, sem_pair,
            ),
            Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
        ));
    }
    Ok(())
}

/// Shared no-op `TensorCore` overlap callback unifying generic `F` monomorphizations in tests.
///
/// # Errors
///
/// Always returns `Ok(())`.
#[allow(clippy::unnecessary_wraps)]
const fn noop_tc_overlap() -> LibTpuResult<()> {
    Ok(())
}

/// Fault-injecting [`SparseCoreSiliconQueuePort`] and [`SparseCoreSpmemOverlapPort`] exercising
/// every port error-propagation return path in [`SparseCoreSiliconQueueExecutor`].
#[derive(Debug)]
struct FaultInjectingSiliconPort {
    /// Which `SparseCoreSiliconQueuePort` step (`1..=5`) should fail.
    fail_queue_step: u8,
    /// Whether `stage_banked_subcore_spmem` should fail.
    fail_spmem_stage: bool,
}

impl SparseCoreSiliconQueuePort for FaultInjectingSiliconPort {
    fn program_spmem_window(
        &mut self,
        _subcore_index: u8,
        _spmem_base: SpmemAddress,
        _tile_bytes: u32,
    ) -> LibTpuResult<()> {
        if self.fail_queue_step == 1 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "spmem_base",
                reason: String::from("injected program_spmem_window fault"),
            });
        }
        Ok(())
    }

    fn stage_subcore_bitstream(
        &mut self,
        _subcore_index: u8,
        _queue_id: SparseCoreDmaQueueId,
        _encoded_bitstream: &[u8],
    ) -> LibTpuResult<()> {
        if self.fail_queue_step == 2 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "encoded_bitstream",
                reason: String::from("injected stage_subcore_bitstream fault"),
            });
        }
        Ok(())
    }

    fn write_sync_handshake(
        &mut self,
        _fwd_tc_flag: SyncFlagId,
        _bwd_sc_flag: SyncFlagId,
        _done_flag: SyncFlagId,
    ) -> LibTpuResult<u64> {
        if self.fail_queue_step == 3 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "fwd_tc_flag",
                reason: String::from("injected write_sync_handshake fault"),
            });
        }
        Ok(1)
    }

    fn ring_subcore_run_control(
        &mut self,
        _active_subcores: SparseCoreSubcoreMask,
        _base_queue: SparseCoreDmaQueueId,
        _optimizer_opcode: u8,
    ) -> LibTpuResult<u64> {
        if self.fail_queue_step == 4 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "active_subcores",
                reason: String::from("injected ring_subcore_run_control fault"),
            });
        }
        Ok(1)
    }

    fn poll_completion_sync_flag(
        &mut self,
        _target_flag: SyncFlagId,
        _expected_seq: u64,
        _timeout_us: u64,
    ) -> LibTpuResult<bool> {
        if self.fail_queue_step == 5 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "target_flag",
                reason: String::from("injected poll_completion_sync_flag fault"),
            });
        }
        Ok(true)
    }
}

impl SparseCoreSpmemOverlapPort for FaultInjectingSiliconPort {
    fn stage_banked_subcore_spmem(
        &mut self,
        _subcore_index: u8,
        _spmem_offset: SpmemByteOffset,
        _tile_bytes: u32,
        _descriptor_ring_bitstream: &[u8],
    ) -> LibTpuResult<()> {
        if self.fail_spmem_stage {
            return Err(LibTpuError::InvalidArgument {
                parameter: "spmem_offset",
                reason: String::from("injected stage_banked_subcore_spmem fault"),
            });
        }
        Ok(())
    }

    fn signal_and_await_tc_sc_overlap(
        &mut self,
        _sem_pair: TcScOverlapSemaphorePair,
        _active_subcores: SparseCoreSubcoreMask,
        _optimizer_opcode: u8,
    ) -> LibTpuResult<u64> {
        Ok(1)
    }
}

/// Verifies DMA planning, port-method, next-step COO sort, and banked `SPMEM` overlap error
/// propagation across [`SparseCoreSiliconQueueExecutor`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if bucket count or semaphore construction fails.
#[test]
#[allow(clippy::too_many_lines)]
fn test_silicon_queue_executor_port_and_dma_error_propagation() -> LibTpuResult<()> {
    let dedup_buckets = CooDedupBucketCount::new(16)?;
    let sem_pair = TcScOverlapSemaphorePair::new(SyncFlagId(2), SyncFlagId(3))?;
    let entries = [CooSparseEntry {
        sample_id: 0,
        row_id: 1,
        weight: 1.0,
    }];
    let bad_next_entries = [CooSparseEntry {
        sample_id: 0,
        row_id: 999,
        weight: 1.0,
    }];
    let adagrad_cfg = SparseCoreOptimizerConfig::new(
        SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
        0.05,
    );
    let spec = OverlappedSparseCoreStepSpec {
        table_rows: 16,
        embedding_dim: 2,
        batch_size: 1,
        unsplit_tile_rows: 8,
        dedup_buckets,
        base_dma_queue: SparseCoreDmaQueueId(0),
        step_t_scatter_entries: &entries,
        step_t_upstream_grad: &[0.25_f32, -0.25],
        next_step_gather_entries: None,
        combiner: EmbeddingCombiner::Sum,
        opt_config: &adagrad_cfg,
        base_sync_flag: SyncFlagId(4),
        timeout_us: 1_000,
    };
    let exec = SparseCoreSiliconQueueExecutor::new(TpuGeneration::V6e, 0);

    // 1. `plan_and_execute_unelided_update` error after `table.len() >= required_elems` (`row_id >= table_rows` -> L733).
    let mut table = [1.0_f32; 32];
    let mut rec_port = RecordedSparseCoreSiliconPort::new();
    let bad_scatter_spec = OverlappedSparseCoreStepSpec {
        step_t_scatter_entries: &bad_next_entries,
        ..spec
    };
    assert!(
        exec.execute_overlapped_silicon_step(
            &mut rec_port,
            &bad_scatter_spec,
            noop_tc_overlap,
            &mut table,
            &mut [],
            &mut [],
            &mut [],
        )
        .is_err()
    );

    // 2. Port failures on steps 1..=5 (`L700`, `L705`, `L712`, `L717`, `L741`).
    for step in 1_u8..=5 {
        let mut tbl = [1.0_f32; 32];
        let mut acc = [0.1_f32; 32];
        let mut fp = FaultInjectingSiliconPort {
            fail_queue_step: step,
            fail_spmem_stage: false,
        };
        assert!(
            exec.execute_overlapped_silicon_step(
                &mut fp,
                &spec,
                noop_tc_overlap,
                &mut tbl,
                &mut acc,
                &mut [],
                &mut [],
            )
            .is_err()
        );
    }

    // 3. Invalid `next_step_gather_entries` in `execute_overlapped_silicon_step` (`L726`)
    // and `finish_banked_spmem_overlap_step` (`L885`).
    let bad_next_spec = OverlappedSparseCoreStepSpec {
        next_step_gather_entries: Some(&bad_next_entries),
        ..spec
    };
    assert!(
        exec.execute_overlapped_silicon_step(
            &mut rec_port,
            &bad_next_spec,
            noop_tc_overlap,
            &mut [1.0_f32; 32],
            &mut [0.1_f32; 32],
            &mut [],
            &mut [],
        )
        .is_err()
    );
    assert!(
        exec.execute_banked_spmem_overlap_step(
            &mut rec_port,
            SpmemByteOffset(0),
            sem_pair,
            &bad_next_spec,
            noop_tc_overlap,
            &mut [1.0_f32; 32],
            &mut [0.1_f32; 32],
            &mut [],
            &mut [],
        )
        .is_err()
    );

    // 4. `stage_banked_subcore_spmem` error (`L840`) and `dense_tc_overlap` error (`L842`)
    // in `execute_banked_spmem_overlap_step`.
    let mut fp_stage = FaultInjectingSiliconPort {
        fail_queue_step: 0,
        fail_spmem_stage: true,
    };
    assert!(
        exec.execute_banked_spmem_overlap_step(
            &mut fp_stage,
            SpmemByteOffset(0),
            sem_pair,
            &spec,
            noop_tc_overlap,
            &mut [1.0_f32; 32],
            &mut [0.1_f32; 32],
            &mut [],
            &mut [],
        )
        .is_err()
    );
    assert!(
        exec.execute_banked_spmem_overlap_step(
            &mut rec_port,
            SpmemByteOffset(0),
            sem_pair,
            &spec,
            || Err(LibTpuError::InvalidArgument {
                parameter: "dense_tc_overlap",
                reason: String::from("injected dense TC overlap error"),
            }),
            &mut [1.0_f32; 32],
            &mut [0.1_f32; 32],
            &mut [],
            &mut [],
        )
        .is_err()
    );

    // 5. Phase 4 §7.1: `execute_parallel_16m_subcore_adagrad_overlap` (`Ok` + all `Err` branches)
    let mut tab32 = [1.0_f32; 32];
    let mut acc32 = [0.1_f32; 32];
    let ugrad = [0.5_f32; 4];
    let four_sc_entries = [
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
            row_id: 1,
            weight: 0.5,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 2,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 3,
            weight: 0.75,
        },
    ];
    assert!(matches!(
        exec.execute_parallel_16m_subcore_adagrad_overlap(
            sem_pair, false, 16, 2, 0.1, 1.0e-8, &entries, &ugrad, 2, &mut tab32, &mut acc32,
        ),
        Err(LibTpuError::SparseCoreAsyncOverlapSyncError(_))
    ));
    assert!(matches!(
        exec.execute_parallel_16m_subcore_adagrad_overlap(
            sem_pair, true, 0, 2, 0.1, 1.0e-8, &entries, &ugrad, 2, &mut tab32, &mut acc32,
        ),
        Err(LibTpuError::SparseCoreAsyncOverlapSyncError(_))
    ));
    let oob_entry = [CooSparseEntry {
        sample_id: 0,
        row_id: 99,
        weight: 1.0,
    }];
    assert!(matches!(
        exec.execute_parallel_16m_subcore_adagrad_overlap(
            sem_pair, true, 16, 2, 0.1, 1.0e-8, &oob_entry, &ugrad, 2, &mut tab32, &mut acc32,
        ),
        Err(LibTpuError::SparseCoreAsyncOverlapSyncError(_))
    ));
    let updated_unique = exec.execute_parallel_16m_subcore_adagrad_overlap(
        sem_pair,
        true,
        16,
        2,
        0.1,
        1.0e-8,
        &four_sc_entries,
        &ugrad,
        2,
        &mut tab32,
        &mut acc32,
    )?;
    assert_eq!(updated_unique, 4);
    Ok(())
}
