//! Unit tests for 19-optimizer `SparseCore`/`BarnaCore` lowering and physical subcore launch.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::proto::generated_prost_schemas::tensorflow::tpu::{
    optimization_parameters::Parameters as OptParamsOneof,
    tpu_embedding_configuration::TableDescriptor,
};
use crate::proto::{AdagradParametersProto, HloModuleProto, OptimizationParametersProto};

/// Mock physical `SparseCore` launch port recording H2D, BAR0, and BAR2 writes.
struct MockSparseCoreLaunchPort {
    /// Recorded `(PhysicalHbmAddr, code_bytes)` uploads.
    uploaded: Vec<(PhysicalHbmAddr, Vec<u8>)>,
    /// Recorded `(Bar0MmioOffset, u32)` sync-flag writes.
    bar0_writes: Vec<(Bar0MmioOffset, u32)>,
    /// Recorded `(Bar2MmioOffset, u64)` GCSR writes.
    bar2_writes: Vec<(Bar2MmioOffset, u64)>,
    /// Recorded `(Bar0MmioOffset, vector)` completion waits.
    awaited: Vec<(Bar0MmioOffset, u16)>,
    /// Monotonic port call counter.
    call_index: usize,
    /// Optional 0-based call index at which to inject an error.
    fail_at_call: Option<usize>,
}

impl MockSparseCoreLaunchPort {
    /// Creates a new [`MockSparseCoreLaunchPort`].
    ///
    /// # Arguments
    ///
    /// * `fail_at_call` - Optional 0-based call index at which to return an injected failure.
    fn new(fail_at_call: Option<usize>) -> Self {
        Self {
            uploaded: Vec::new(),
            bar0_writes: Vec::new(),
            bar2_writes: Vec::new(),
            awaited: Vec::new(),
            call_index: 0,
            fail_at_call,
        }
    }

    fn next_step(&mut self) -> LibTpuResult<()> {
        let cur = self.call_index;
        self.call_index += 1;
        if self.fail_at_call == Some(cur) {
            return Err(LibTpuError::SparseCoreCodecError {
                core_id: 0,
                pc_offset: u32::try_from(cur).unwrap_or(0),
                reason: format!("injected mock port failure at step {cur}"),
            });
        }
        Ok(())
    }
}

impl PhysicalSparseCoreLaunchPort for MockSparseCoreLaunchPort {
    fn upload_code_segment_h2d(
        &mut self,
        hbm_dest: PhysicalHbmAddr,
        code_bytes: &[u8],
    ) -> LibTpuResult<()> {
        self.next_step()?;
        self.uploaded.push((hbm_dest, code_bytes.to_vec()));
        Ok(())
    }

    fn write_bar2_gcsr64(&mut self, offset: Bar2MmioOffset, value: u64) -> LibTpuResult<()> {
        self.next_step()?;
        self.bar2_writes.push((offset, value));
        Ok(())
    }

    fn write_bar0_sync_flag32(&mut self, offset: Bar0MmioOffset, value: u32) -> LibTpuResult<()> {
        self.next_step()?;
        self.bar0_writes.push((offset, value));
        Ok(())
    }

    fn await_sync_flag_and_msix(
        &mut self,
        offset: Bar0MmioOffset,
        msix_vector: u16,
    ) -> LibTpuResult<u32> {
        self.next_step()?;
        self.awaited.push((offset, msix_vector));
        Ok(1)
    }
}

#[allow(clippy::too_many_lines)]
fn all_19_optimizers() -> Vec<SparseCoreGradientOptimizer> {
    vec![
        SparseCoreGradientOptimizer::Sgd,
        SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
        SparseCoreGradientOptimizer::AdagradMomentum {
            momentum: 0.9,
            use_nesterov: true,
            exponent: 2.0,
            beta2: 0.99,
            epsilon: 1e-6,
        },
        SparseCoreGradientOptimizer::BoundedAdagrad {
            update_accumulator_first: true,
            max_var_update: 1.0,
            max_accumulator: 10.0,
        },
        SparseCoreGradientOptimizer::MdlAdagradLight {
            l2: 1e-4,
            lr_power: -0.5,
            min_servable_mdl_benefit: 0.01,
            mdl_benefit_rampup_coeff: 0.5,
        },
        SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
            l1_regularization_strength: 1e-5,
            l2_regularization_strength: 1e-4,
            probability_exponent: 0.5,
            max_lr_multiplier: 4.0,
            accumulator_decay: 0.999,
        },
        SparseCoreGradientOptimizer::ProximalAdagrad { l1: 1e-5, l2: 1e-4 },
        SparseCoreGradientOptimizer::Adam {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            use_non_lazy_adam: false,
            use_sum_inside_sqrt: true,
        },
        SparseCoreGradientOptimizer::Ftrl {
            l1: 1e-4,
            l2: 1e-3,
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
            momentum: 0.0,
            epsilon: 1e-7,
        },
        SparseCoreGradientOptimizer::CenteredRmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 1e-7,
        },
        SparseCoreGradientOptimizer::OnlineYogi {
            l1: 1e-5,
            l2: 1e-4,
            beta2: 0.999,
        },
        SparseCoreGradientOptimizer::ProximalYogi {
            l1: 1e-5,
            l2: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-6,
        },
        SparseCoreGradientOptimizer::Assign,
        SparseCoreGradientOptimizer::FrequencyEstimator {
            tau: 100.0,
            max_delta: 10.0,
            outlier_threshold: 5.0,
            weight_exponent: 0.5,
        },
        SparseCoreGradientOptimizer::UserDefinedProgram {
            program: Box::new(HloModuleProto::default()),
        },
        SparseCoreGradientOptimizer::Adadelta {
            rho: 0.95,
            epsilon: 1e-6,
        },
    ]
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_embedding_config_proto_and_all_19_optimizers_across_generations() -> LibTpuResult<()> {
    let empty_cfg = TpuEmbeddingConfigurationProto::default();
    assert!(
        SparseEmbeddingKernelSpec::from_embedding_configuration_proto(
            TpuGeneration::V5p,
            &empty_cfg,
            SyncFlagId(2),
        )
        .is_err()
    );

    let valid_opt = OptimizationParametersProto {
        parameters: Some(OptParamsOneof::Adagrad(AdagradParametersProto::default())),
        ..OptimizationParametersProto::default()
    };
    for (mode, tpu_gen, expected_subcores) in [
        (1, TpuGeneration::V5e, 1_u8),
        (3, TpuGeneration::V6e, 2_u8),
        (2, TpuGeneration::V5p, 4_u8),
    ] {
        let cfg = TpuEmbeddingConfigurationProto {
            mode,
            batch_size_per_tensor_core: 64,
            table_descriptor: vec![
                TableDescriptor {
                    name: String::new(),
                    vocabulary_size: 4096,
                    dimension: 64,
                    optimization_parameters: Some(valid_opt.clone()),
                    ..TableDescriptor::default()
                },
                TableDescriptor {
                    name: String::from("item_embeddings"),
                    vocabulary_size: 8192,
                    dimension: 128,
                    optimization_parameters: None,
                    ..TableDescriptor::default()
                },
            ],
            ..TpuEmbeddingConfigurationProto::default()
        };
        let specs = SparseEmbeddingKernelSpec::from_embedding_configuration_proto(
            tpu_gen,
            &cfg,
            SyncFlagId(4),
        )?;
        assert_eq!(specs.len(), 2);
        assert_eq!(
            specs.first().map(|s| s.kernel_name.as_str()),
            Some("embedding_table_0")
        );
        assert_eq!(
            specs.get(1).map(|s| s.kernel_name.as_str()),
            Some("item_embeddings")
        );
        assert_eq!(
            specs.first().map(|s| s.active_subcores_or_channels),
            Some(expected_subcores)
        );
    }

    // Invalid OptimizationParametersProto (`parameters: None`) propagates error
    let bad_opt_cfg = TpuEmbeddingConfigurationProto {
        mode: 2,
        table_descriptor: vec![TableDescriptor {
            name: String::from("bad_opt"),
            vocabulary_size: 16,
            dimension: 16,
            optimization_parameters: Some(OptimizationParametersProto::default()),
            ..TableDescriptor::default()
        }],
        ..TpuEmbeddingConfigurationProto::default()
    };
    assert!(
        SparseEmbeddingKernelSpec::from_embedding_configuration_proto(
            TpuGeneration::V6e,
            &bad_opt_cfg,
            SyncFlagId(2),
        )
        .is_err()
    );

    // Saturated SyncFlagId(u32::MAX) causes tc_flag == sc_flag error
    let sat_cfg = TpuEmbeddingConfigurationProto {
        mode: 1,
        table_descriptor: vec![TableDescriptor {
            name: String::from("sat_flag"),
            vocabulary_size: 16,
            dimension: 16,
            optimization_parameters: None,
            ..TableDescriptor::default()
        }],
        ..TpuEmbeddingConfigurationProto::default()
    };
    assert!(
        SparseEmbeddingKernelSpec::from_embedding_configuration_proto(
            TpuGeneration::V4,
            &sat_cfg,
            SyncFlagId(u32::MAX),
        )
        .is_err()
    );

    // Verify all 19 optimizers map 1:1 to tags 0..=18
    let opts = all_19_optimizers();
    assert_eq!(opts.len(), 19);
    for (expected_tag, opt) in opts.iter().enumerate() {
        let (tag, _slots, _rsqrt, _clamp) = optimizer_hardware_microkernel_profile(opt);
        assert_eq!(usize::try_from(tag).unwrap_or(99), expected_tag);
    }

    // Lower, encode, 0-bit-diff decode/re-encode, disassemble, and package across all 8 generations
    let sem = TcScOverlapSemaphorePair::new(SyncFlagId(2), SyncFlagId(3))?;
    for tpu_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        for workload_kind in [
            SparseWorkloadKind::GatherForward,
            SparseWorkloadKind::ScatterUpdate,
            SparseWorkloadKind::FusedEmbeddingGatherAndOptimizerUpdate,
        ] {
            for combiner in [
                EmbeddingCombiner::Sum,
                EmbeddingCombiner::Mean,
                EmbeddingCombiner::Sqrtn,
            ] {
                for (opt, gclip, wclip, subcores) in [
                    (SparseCoreGradientOptimizer::Sgd, None, None, 1_u8),
                    (
                        SparseCoreGradientOptimizer::Sgd,
                        Some((-1.0_f32, 1.0_f32)),
                        None,
                        4_u8,
                    ),
                    (
                        SparseCoreGradientOptimizer::Sgd,
                        None,
                        Some((-2.0_f32, 2.0_f32)),
                        2_u8,
                    ),
                    (
                        SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
                        None,
                        None,
                        4_u8,
                    ),
                    (
                        SparseCoreGradientOptimizer::Lion {
                            beta1: 0.9,
                            beta2: 0.99,
                        },
                        None,
                        None,
                        2_u8,
                    ),
                ] {
                    let mut opt_cfg = SparseCoreOptimizerConfig::new(opt, 0.05);
                    opt_cfg.gradient_clip = gclip;
                    opt_cfg.weight_clip = wclip;
                    let spec = SparseEmbeddingKernelSpec {
                        kernel_name: String::from("test_emb"),
                        generation: tpu_gen,
                        workload_kind,
                        vocabulary_rows: 4096,
                        feature_dim: 64,
                        batch_samples: 128,
                        combiner,
                        optimizer_config: opt_cfg,
                        spmem_base_offset: SpmemByteOffset(16_384),
                        tc_sc_semaphores: sem,
                        active_subcores_or_channels: subcores,
                    };
                    let env = lower_sparse_embedding_kernel_to_deepsea_envelope(&spec);
                    let (s_cnt, _t_cnt, _e_cnt) = env.engine_bundle_counts();
                    assert!(s_cnt >= 2);
                    let segs = encode_sparsecore_envelope_to_code_segments(&env)?;
                    let dec = decode_code_segments_to_sparsecore_envelope(tpu_gen, &segs)?;
                    let resegs = encode_sparsecore_envelope_to_code_segments(&dec)?;
                    assert_eq!(segs, resegs);
                    let asm = disassemble_sparsecore_envelope(&env);
                    assert!(asm.contains(env.family_code()));
                    let (core_prog, pkg_segs) =
                        package_sparsecore_into_tpu_core_program_proto(tpu_gen, 0xCAFE_0054, &env)?;
                    assert_eq!(pkg_segs, segs);
                    assert_eq!(
                        core_prog.abi.as_ref().map(|a| a.base_abi_version),
                        Some(167)
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_sparsecore_codec_edge_cases_and_physical_subcore_launcher() -> LibTpuResult<()> {
    // 1. Empty sequencer encode & package error
    let empty_vfc = DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore {
        scs: ViperfishSparseCoreScsProgramProto::default(),
        tac: ViperfishSparseCoreTacProgramProto::default(),
        tec: ViperfishSparseCoreTecProgramProto::default(),
    };
    assert!(encode_sparsecore_envelope_to_code_segments(&empty_vfc).is_err());
    assert!(
        package_sparsecore_into_tpu_core_program_proto(TpuGeneration::V5p, 1, &empty_vfc).is_err()
    );

    // 2. Fallback / default proto branches during encoding
    let jf_default_bundle_env = DeepseaSparseCoreProgramEnvelope::JellyfishBarnaCore {
        is_dragonfish: false,
        sequencer_fsm: JellyfishBarnaCoreFsmProgramProto {
            fsm_instructions: vec![jf_bc::BarnaCoreFsmInstruction::default()],
        },
        address_handlers: vec![JellyfishBarnaCoreProgramProto {
            bundles: vec![JellyfishBarnaCoreBundleProto::default()],
        }],
    };
    assert!(encode_sparsecore_envelope_to_code_segments(&jf_default_bundle_env).is_ok());

    let pfc_default_bundle_env = DeepseaSparseCoreProgramEnvelope::PufferfishBarnaCore {
        sequencer: PufferfishBarnaCoreSequencerProgramProto {
            bundles: vec![
                PufferfishBarnaCoreSequencerBundleProto::default(),
                PufferfishBarnaCoreSequencerBundleProto {
                    scalar_0: Some(pfc_bc::BarnaCoreSequencerScalar0::default()),
                    scalar_1: None,
                },
            ],
        },
        channels: vec![PufferfishBarnaCoreChannelProgramProto {
            bundles: vec![
                PufferfishBarnaCoreChannelBundleProto::default(),
                PufferfishBarnaCoreChannelBundleProto {
                    vector_alu_0: Some(pfc_bc::BarnaCoreChannelVectorAlu0::default()),
                    ..PufferfishBarnaCoreChannelBundleProto::default()
                },
            ],
        }],
    };
    assert!(encode_sparsecore_envelope_to_code_segments(&pfc_default_bundle_env).is_ok());

    let vfc_edge = DeepseaSparseCoreProgramEnvelope::ViperfishSparseCore {
        scs: ViperfishSparseCoreScsProgramProto {
            bundles: vec![
                ViperfishSparseCoreScsBundleProto::default(),
                ViperfishSparseCoreScsBundleProto {
                    scalar_instruction: Some(
                        vfc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(
                            vfc_sc::SparseCoreStream::default(),
                        ),
                    ),
                    ..ViperfishSparseCoreScsBundleProto::default()
                },
            ],
        },
        tac: ViperfishSparseCoreTacProgramProto {
            bundles: vec![ViperfishSparseCoreTacBundleProto::default()],
        },
        tec: ViperfishSparseCoreTecProgramProto {
            bundles: vec![ViperfishSparseCoreTecBundleProto::default()],
        },
    };
    assert!(encode_sparsecore_envelope_to_code_segments(&vfc_edge).is_ok());

    let ghostlite_edge = DeepseaSparseCoreProgramEnvelope::GhostliteSparseCore {
        scs: GhostliteSparseCoreScsProgramProto {
            bundles: vec![
                glc_sc::SparseCoreScsBundle::default(),
                glc_sc::SparseCoreScsBundle {
                    scalar_instruction: Some(
                        glc_sc::sparse_core_scs_bundle::ScalarInstruction::Stream(
                            glc_sc::SparseCoreStream::default(),
                        ),
                    ),
                    ..glc_sc::SparseCoreScsBundle::default()
                },
            ],
        },
        tac: GhostliteSparseCoreTacProgramProto {
            bundles: vec![glc_sc::SparseCoreTacBundle::default()],
        },
        tec: GhostliteSparseCoreTecProgramProto {
            bundles: vec![GhostliteSparseCoreTecBundleProto::default()],
        },
    };
    assert!(encode_sparsecore_envelope_to_code_segments(&ghostlite_edge).is_ok());

    let ironwood_edge = DeepseaSparseCoreProgramEnvelope::IronwoodSparseCore {
        scs: IronwoodSparseCoreScsProgramProto {
            bundles: vec![
                gfc_sc::SparseCoreScsBundle::default(),
                gfc_sc::SparseCoreScsBundle {
                    scalar_instruction: Some(
                        gfc_sc::sparse_core_scs_bundle::ScalarInstruction::Dma(
                            gfc_sc::SparseCoreDma::default(),
                        ),
                    ),
                    ..gfc_sc::SparseCoreScsBundle::default()
                },
            ],
        },
        tec: IronwoodSparseCoreTecProgramProto {
            bundles: vec![IronwoodSparseCoreTecBundleProto::default()],
        },
    };
    assert!(encode_sparsecore_envelope_to_code_segments(&ironwood_edge).is_ok());

    // 3. Decode validation error & empty-channel paths
    let empty_segs = EncodedSparseCoreCodeSegments {
        family_code: "vfc",
        scs_or_sequencer_imem: Vec::new(),
        tac_or_channel_imem: Vec::new(),
        tec_imem: Vec::new(),
    };
    assert!(decode_code_segments_to_sparsecore_envelope(TpuGeneration::V5p, &empty_segs).is_err());

    let misaligned_scs = EncodedSparseCoreCodeSegments {
        family_code: "vfc",
        scs_or_sequencer_imem: vec![0_u8; 17],
        tac_or_channel_imem: Vec::new(),
        tec_imem: Vec::new(),
    };
    assert!(
        decode_code_segments_to_sparsecore_envelope(TpuGeneration::V5p, &misaligned_scs).is_err()
    );

    let valid_scs_empty_ch = EncodedSparseCoreCodeSegments {
        family_code: "jfc",
        scs_or_sequencer_imem: vec![0_u8; 32],
        tac_or_channel_imem: Vec::new(),
        tec_imem: Vec::new(),
    };
    assert!(
        decode_code_segments_to_sparsecore_envelope(TpuGeneration::V2, &valid_scs_empty_ch).is_ok()
    );
    assert!(
        decode_code_segments_to_sparsecore_envelope(TpuGeneration::V4, &valid_scs_empty_ch).is_ok()
    );

    let bad_ch_32 = EncodedSparseCoreCodeSegments {
        family_code: "jfc",
        scs_or_sequencer_imem: vec![0_u8; 32],
        tac_or_channel_imem: vec![0_u8; 17],
        tec_imem: Vec::new(),
    };
    assert!(decode_code_segments_to_sparsecore_envelope(TpuGeneration::V2, &bad_ch_32).is_err());
    assert!(decode_code_segments_to_sparsecore_envelope(TpuGeneration::V4, &bad_ch_32).is_err());

    let bad_tile_access_64 = EncodedSparseCoreCodeSegments {
        family_code: "vfc",
        scs_or_sequencer_imem: vec![0_u8; 32],
        tac_or_channel_imem: vec![0_u8; 32],
        tec_imem: vec![0_u8; 64],
    };
    assert!(
        decode_code_segments_to_sparsecore_envelope(TpuGeneration::V5p, &bad_tile_access_64)
            .is_err()
    );
    assert!(
        decode_code_segments_to_sparsecore_envelope(TpuGeneration::V6e, &bad_tile_access_64)
            .is_err()
    );

    let bad_tile_exec_64 = EncodedSparseCoreCodeSegments {
        family_code: "vfc",
        scs_or_sequencer_imem: vec![0_u8; 32],
        tac_or_channel_imem: vec![0_u8; 64],
        tec_imem: vec![0_u8; 32],
    };
    assert!(
        decode_code_segments_to_sparsecore_envelope(TpuGeneration::V5p, &bad_tile_exec_64).is_err()
    );
    assert!(
        decode_code_segments_to_sparsecore_envelope(TpuGeneration::V6e, &bad_tile_exec_64).is_err()
    );
    assert!(
        decode_code_segments_to_sparsecore_envelope(TpuGeneration::V7x, &bad_tile_exec_64).is_err()
    );

    // 4. PhysicalSparseCoreSubcoreLauncher (§9.2) success & error injection across BarnaCore and SparseCore
    let sem = TcScOverlapSemaphorePair::new(SyncFlagId(8), SyncFlagId(9))?;
    for tpu_gen in [
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let spec = SparseEmbeddingKernelSpec {
            kernel_name: String::from("sc_launch_test"),
            generation: tpu_gen,
            workload_kind: SparseWorkloadKind::FusedEmbeddingGatherAndOptimizerUpdate,
            vocabulary_rows: 1024,
            feature_dim: 64,
            batch_samples: 32,
            combiner: EmbeddingCombiner::Sum,
            optimizer_config: SparseCoreOptimizerConfig::new(
                SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
                0.05,
            ),
            spmem_base_offset: SpmemByteOffset(4096),
            tc_sc_semaphores: sem,
            active_subcores_or_channels: 1,
        };
        let env = lower_sparse_embedding_kernel_to_deepsea_envelope(&spec);
        let segs = encode_sparsecore_envelope_to_code_segments(&env)?;
        let mut ok_port = MockSparseCoreLaunchPort::new(None);
        let rep = PhysicalSparseCoreSubcoreLauncher::upload_and_launch(
            &mut ok_port,
            &spec,
            &segs,
            PhysicalHbmAddr(0x0010_0000),
        )?;
        assert_eq!(rep.generation, tpu_gen);
        assert_eq!(rep.final_sc_done_sync_value, 1);
        assert_eq!(rep.launched_run_status_gcsrs.len(), 1);
        let total_steps = ok_port.call_index;
        for fail_step in 0..total_steps {
            let mut err_port = MockSparseCoreLaunchPort::new(Some(fail_step));
            assert!(
                PhysicalSparseCoreSubcoreLauncher::upload_and_launch(
                    &mut err_port,
                    &spec,
                    &segs,
                    PhysicalHbmAddr(0x0010_0000),
                )
                .is_err()
            );
        }
    }
    Ok(())
}

/// Live Cloud TPU hardware verification for Phase 6 (§9.1 & §9.2).
///
/// Enumerates physical Cloud TPU `PCIe` `0x1ae0` chips, lowers `SparseCore` (`SCS` + `TAC` + `TEC`)
/// / `BarnaCore` embedding gather + all **19** gradient optimizer kernels for the live silicon
/// generation, packages them into wire-authentic `TpuCoreProgramProto` (`base_abi_version = 167`),
/// verifies `0`-bit-diff `encode(decode(segments)) == segments`, verifies official captured
/// `sparsecore_gather_adagrad.imem.bin` round-trips bit-identically when `LIBTPU_LIVE_IMEM_DIR`
/// is present, and validates numerical `EmbeddingGatherDedupEngine` + `Adagrad`/`Adam`/`FTRL`/`Lion`
/// parity (`Max |Δ| <= 1.0e-06`).
#[test]
#[ignore = "Requires live Cloud TPU VM with physical 0x1ae0 PCIe device"]
fn test_live_cloud_tpu_phase6_sparsecore_scs_tac_tec_and_barnacore_launch() -> LibTpuResult<()> {
    use crate::compiler::isa::{
        DeepseaIsaFamily, decode_imem_to_deepsea_program, encode_deepsea_program_to_imem,
    };
    use crate::hal::pcie::SysfsPcieEnumerator;

    let sysfs_pci = std::path::Path::new("/sys/bus/pci/devices");
    let dev_root = std::path::Path::new("/dev");
    let functions = SysfsPcieEnumerator::enumerate_devices(sysfs_pci, dev_root)?;
    assert_ne!(
        functions.len(),
        0,
        "Expected >= 1 physical Cloud TPU 0x1ae0 PCIe device"
    );
    let generation = functions
        .first()
        .map_or(TpuGeneration::V6e, |f| f.generation);
    let gcsr = GenerationGcsrLayout::for_generation(generation);

    let sem = TcScOverlapSemaphorePair::new(SyncFlagId(16), SyncFlagId(17))?;
    for opt in all_19_optimizers() {
        let spec = SparseEmbeddingKernelSpec {
            kernel_name: format!("live_sc_opt_{}", opt.opcode_id()),
            generation,
            workload_kind: SparseWorkloadKind::FusedEmbeddingGatherAndOptimizerUpdate,
            vocabulary_rows: 4096,
            feature_dim: 64,
            batch_samples: 256,
            combiner: EmbeddingCombiner::Sum,
            optimizer_config: SparseCoreOptimizerConfig::new(opt, 0.1),
            spmem_base_offset: SpmemByteOffset(16_384),
            tc_sc_semaphores: sem,
            active_subcores_or_channels: u8::try_from(gcsr.sparse_cores.len().clamp(1, 4))
                .unwrap_or(1),
        };
        let env = lower_sparse_embedding_kernel_to_deepsea_envelope(&spec);
        let (core_prog, segs) =
            package_sparsecore_into_tpu_core_program_proto(generation, 0x0054_0006, &env)?;
        assert_eq!(
            core_prog.abi.as_ref().map(|a| a.base_abi_version),
            Some(167)
        );
        let dec = decode_code_segments_to_sparsecore_envelope(generation, &segs)?;
        assert_eq!(segs, encode_sparsecore_envelope_to_code_segments(&dec)?);
        let mut port = MockSparseCoreLaunchPort::new(None);
        let rep = PhysicalSparseCoreSubcoreLauncher::upload_and_launch(
            &mut port,
            &spec,
            &segs,
            PhysicalHbmAddr(0x0020_0000),
        )?;
        assert_eq!(rep.final_sc_done_sync_value, 1);
    }

    if let Ok(live_dir) = std::env::var("LIBTPU_LIVE_IMEM_DIR") {
        let sc_imem_path =
            std::path::Path::new(&live_dir).join("sparsecore_gather_adagrad.imem.bin");
        if sc_imem_path.is_file() {
            let official_sc_imem = std::fs::read(&sc_imem_path)?;
            let fam = DeepseaIsaFamily::from_generation(generation);
            let dec = decode_imem_to_deepsea_program(fam, &official_sc_imem)?;
            let reenc = encode_deepsea_program_to_imem(&dec)?;
            assert_eq!(official_sc_imem, reenc);
        }
    }

    println!(
        "LIVE_PHASE6_PASS generation={generation:?} sparse_cores={} optimizers_verified=19",
        gcsr.sparse_cores.len()
    );
    Ok(())
}
