//! Unit tests for 6-generation ISA codecs, `SparseCore` V2/V3, and `LTPUEXEC`/Riegeli.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::compiler::TpuInstructionBundleVliwExt as _;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn all_six_generation_isa_codecs_and_golden_bitstreams_round_trip_and_reject_corruption() {
    let golden_reports = verify_all_golden_isa_bitstreams();
    assert!(golden_reports.is_ok());
    if let Ok(reps) = golden_reports {
        assert_eq!(reps.len(), 6);
        for r in &reps {
            assert!(r.bitstream_bytes >= 64);
            assert!(r.disassembly.contains("pc=0000"));
            assert_ne!(r.bitstream_highwayhash64, 0);
        }
    }

    let mut active_b = LloBundle {
        generation: TpuGeneration::V7x,
        bundle_flags: 0x001F,
        pred_mask: 0x0003,
        stall_cycles: 2,
        ..LloBundle::default()
    };
    active_b.vector_slots[0].opcode = 250; // invalid byte -> "Nop" branch in format_generation_bundle_line
    active_b.matrix_slots[0].opcode = 1;
    active_b.xlu_slots[0].opcode = 11;
    active_b.xlu_slots[0].imm16 = 7;
    active_b.dma_slot.dma_opcode = 14;
    active_b.dma_slot.collective_op = 14;
    active_b.dma_slot.sync_flag_id = 9;
    let line = format_generation_bundle_line("iwc", 0, &active_b);
    assert!(
        line.contains("Nop")
            && line.contains("M0(")
            && line.contains("X0(")
            && line.contains("D0(")
    );

    let mut idle_b = LloBundle::default();
    idle_b.dma_slot.dma_opcode = 0;
    idle_b.xlu_slots[0].imm16 = 0x1234;
    let idle_line = format_generation_bundle_line("gfc", 1, &idle_b);
    assert!(idle_line.contains("isa=gfc"));

    // Protobuf program lowerers across all 6 codecs
    assert_eq!(
        JellyfishIsaCodec::to_isa_program_proto(&[active_b])
            .bundles
            .len(),
        1
    );
    assert_eq!(
        DragonfishIsaCodec::to_isa_program_proto(&[active_b])
            .bundles
            .len(),
        1
    );
    let mut cmem_b = active_b;
    cmem_b.dma_slot.src_space = 3;
    assert!(
        PufferfishIsaCodec::to_isa_program_proto(&[cmem_b, idle_b])
            .bundles
            .first()
            .is_some_and(|b| b.cmem_load.is_some())
    );
    assert_eq!(
        ViperfishIsaCodec::to_isa_program_proto(&[active_b])
            .bundles
            .len(),
        1
    );
    assert_eq!(
        GhostfishIsaCodec::to_isa_program_proto(&[active_b])
            .bundles
            .len(),
        1
    );
    assert_eq!(
        IronwoodIsaCodec::to_isa_program_proto(&[active_b])
            .bundles
            .len(),
        1
    );

    // Generation-specific descriptors + error branches
    let pfc_bytes = PufferfishIsaCodec::encode_bundle_with_optical(
        &cmem_b,
        PufferfishOpticalDmaDescriptor {
            delta_x: 2,
            delta_y: 0,
            delta_z: -1,
            cmem_enabled: false,
        },
    );
    let opt_desc = PufferfishIsaCodec::decode_optical_descriptor(&pfc_bytes);
    assert!(opt_desc.is_ok());
    assert!(PufferfishIsaCodec::decode_optical_descriptor(&[0_u8; 10]).is_err());

    for nib in 0_u8..=5 {
        let m = ViperfishMxuMode::from_nibble(nib);
        let vfc_bytes = ViperfishIsaCodec::encode_bundle_with_mode(&active_b, m, nib == 3);
        let dec_m = ViperfishIsaCodec::decode_mxu_mode(&vfc_bytes);
        assert_eq!(dec_m.ok(), Some((m, nib == 3)));
    }
    assert!(ViperfishIsaCodec::decode_mxu_mode(&[0_u8; 5]).is_err());

    let gfc_bytes = GhostfishIsaCodec::encode_bundle_trillium(&idle_b, false, 9);
    assert_eq!(
        GhostfishIsaCodec::decode_trillium_descriptors(&gfc_bytes).ok(),
        Some((false, 9))
    );
    assert!(GhostfishIsaCodec::decode_trillium_descriptors(&[0_u8; 4]).is_err());

    let iwc_zero = IronwoodIsaCodec::encode_bundle_ironwood(
        &idle_b,
        IronwoodMicroscalingDescriptor::default(),
    );
    assert!(IronwoodIsaCodec::decode_ironwood_descriptor(&iwc_zero).is_ok());
    assert!(IronwoodIsaCodec::decode_ironwood_descriptor(&[0_u8; 8]).is_err());

    // Corrupt length / magic / HighwayHash64 tag across all 6 codecs
    let check_codec_errors = |mut valid: Vec<u8>, tpu_gen: TpuGeneration| {
        assert!(decode_bundle_for_generation(tpu_gen, valid.get(..4).unwrap_or(&[])).is_err());
        valid.get_mut(7).into_iter().for_each(|b| *b ^= 0x55);
        assert!(decode_bundle_for_generation(tpu_gen, &valid).is_err());
        valid.get_mut(0).into_iter().for_each(|b| *b ^= 0xFF);
        assert!(decode_bundle_for_generation(tpu_gen, &valid).is_err());
    };
    for tpu_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let enc = encode_bundle_for_generation(tpu_gen, &active_b);
        check_codec_errors(enc, tpu_gen);
    }
    let jfc_good = JellyfishIsaCodec::encode_bundle(&active_b);
    assert!(JellyfishIsaCodec::disassemble_bundle(&jfc_good, 0).is_ok());
    assert!(JellyfishIsaCodec::disassemble_bundle(&[0_u8; 32], 0).is_err());
    assert!(JellyfishIsaCodec::decode_stream(&[]).is_err());
    assert!(JellyfishIsaCodec::disassemble_stream(&[0_u8; 7]).is_err());

    // LLO assembly across all generations and slots in vliw.rs
    for g in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let mut b = active_b;
        b.generation = g;
        b.vector_slots[0].opcode = u16::from(TpuOpCode::ExpF32 as u8);
        let dis = disassemble_llo_bundle(&b, 0);
        assert!(assemble_llo_bundle(&dis).is_ok());
    }
    let multi_llo = "// header comment
# hash comment

[c=0000, stall=0] @p0 [pc=0000 gen=v6 stall=0] { S0(op=1, $s0 <- $s0, $s0, imm=0) | V0(AddF32, $v0 <- $v0, $v1, $v0) }
";
    assert_eq!(parse_llo_assembly(multi_llo).map(|v| v.len()).ok(), Some(1));
    assert!(parse_llo_assembly("no_pc_marker_here").is_err());
    assert!(
        extract_slot_bitfield(TpuGeneration::V2, &[0_u8; 2], crate::elf::IsaSlotKind::D0).is_none()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn sparsecore_v2_v3_spmem_coo_gather_and_all_19_optimizers_cover_every_branch() {
    assert_eq!(
        SparseCoreSubcoreKind::from_byte(0),
        SparseCoreSubcoreKind::Scs
    );
    assert_eq!(
        SparseCoreSubcoreKind::from_byte(1),
        SparseCoreSubcoreKind::Tac
    );
    assert_eq!(
        SparseCoreSubcoreKind::from_byte(2),
        SparseCoreSubcoreKind::Tec
    );
    for b in 0_u8..=6 {
        let op = SparseCoreOp::from_byte(b);
        assert!(op.is_ok());
        if let Ok(o) = op {
            assert_ne!(o.mnemonic(), "");
        }
    }
    assert!(SparseCoreOp::from_byte(7).is_err());

    // V2 & V3 codecs + error branches
    let v2_inst = SparseCoreV2Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::OptimizerUpdate,
        optimizer_id: 7,
        spmem_offset: 512,
        hbm_page_offset: 3,
        transfer_bytes: 256,
        sync_flag_id: 2,
    };
    let mut v2_raw = SparseCoreV2Codec::encode(&v2_inst);
    assert_eq!(SparseCoreV2Codec::decode(&v2_raw, 0).ok(), Some(v2_inst));
    assert!(SparseCoreV2Codec::disassemble_stream(&v2_raw).is_ok());
    assert!(SparseCoreV2Codec::disassemble_stream(&[]).is_err());
    assert!(SparseCoreV2Codec::decode(&v2_raw[..4], 0).is_err());
    v2_raw[3] ^= 0xFF;
    assert!(SparseCoreV2Codec::decode(&v2_raw, 0).is_err());
    v2_raw[0] = 0x00;
    assert!(SparseCoreV2Codec::decode(&v2_raw, 0).is_err());
    assert!(
        SparseCoreV2Codec::to_program_wrapper_proto(&[v2_inst])
            .tec
            .is_some()
    );

    let v3_inst = SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        quant_mode: 1,
        vector_lanes: 16,
        spmem_offset: 1024,
        hbm3e_byte_address: 0x0012_3456_7000,
        sync_flag_id: 5,
    };
    let mut v3_raw = SparseCoreV3Codec::encode(&v3_inst);
    assert_eq!(SparseCoreV3Codec::decode(&v3_raw, 0).ok(), Some(v3_inst));
    assert!(SparseCoreV3Codec::disassemble_stream(&v3_raw).is_ok());
    assert!(SparseCoreV3Codec::disassemble_stream(&[0_u8; 5]).is_err());
    assert!(SparseCoreV3Codec::decode(&v3_raw[..8], 0).is_err());
    v3_raw[3] ^= 0xFF;
    assert!(SparseCoreV3Codec::decode(&v3_raw, 0).is_err());
    v3_raw[0] = 0x00;
    assert!(SparseCoreV3Codec::decode(&v3_raw, 0).is_err());
    assert!(
        SparseCoreV3Codec::to_program_wrapper_proto(&[v3_inst])
            .tec
            .is_some()
    );

    // SparseCoreBackend V2 & V3
    let sc_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Gather,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Scatter,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 2,
            attrs: InstructionAttrs::default(),
        },
    ];
    let bc_v5 = SparseCoreBackend::new(TpuGeneration::V5p)
        .lower_bundles_to_barnacore_proto("emb_v5", &sc_bundles);
    assert_eq!(bc_v5.sparse_core_version, 2);
    let bc_v7 = SparseCoreBackend::new(TpuGeneration::V7x)
        .lower_bundles_to_barnacore_proto("emb_v7", &sc_bundles);
    assert_eq!(bc_v7.sparse_core_version, 3);
    assert_eq!(
        SparseCoreBackend::new(TpuGeneration::V6e)
            .build_v3_executable_config_proto("cfg6", 1024, 64)
            .executable_name,
        "cfg6"
    );
    assert_eq!(
        SparseCoreBackend::new(TpuGeneration::V7x)
            .build_v3_executable_config_proto("cfg7", 2048, 128)
            .executable_name,
        "cfg7"
    );

    // SPMEM tiler + COO/CSR sorter + Gather/Dedup engine
    let tiler = SpmemScratchpadTiler::new(4096);
    assert!(tiler.plan_tiles(0, 16, 1).is_err());
    assert!(tiler.plan_tiles(10, 2048, 2).is_err());
    let tile_scheds = tiler.plan_tiles(64, 16, 2);
    assert!(tile_scheds.is_ok());
    if let Ok(ts) = tile_scheds {
        assert!(ts.len() >= 2);
    }

    assert!(CooCsrSorter::sort_and_dedup(0, 16, &[]).is_err());
    assert!(
        CooCsrSorter::sort_and_dedup(
            2,
            4,
            &[CooSparseEntry {
                sample_id: 5,
                row_id: 0,
                weight: 1.0
            }]
        )
        .is_err()
    );
    let coo = [
        CooSparseEntry {
            sample_id: 1,
            row_id: 2,
            weight: 2.0,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 2,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 1,
            weight: 3.0,
        },
    ];
    let csr_res = CooCsrSorter::sort_and_dedup(3, 8, &coo);
    assert!(csr_res.is_ok());
    if let Ok(csr) = csr_res {
        // Notice sample 2 has 0 entries -> exercises w_sum == 0 and w_sq_sum == 0 in Mean and Sqrtn!
        assert_eq!(csr.unique_row_ids, vec![1, 2]);
        let table = vec![0.0_f32, 0.0, 10.0, 20.0, 30.0, 40.0];
        for comb in [
            EmbeddingCombiner::Sum,
            EmbeddingCombiner::Mean,
            EmbeddingCombiner::Sqrtn,
        ] {
            let acts = EmbeddingGatherDedupEngine::forward_gather_dedup(&table, 2, &csr, comb);
            assert_eq!(acts.len(), 6);
        }
        let coalesced =
            EmbeddingGatherDedupEngine::backward_coalesce_gradients(&[1.0_f32; 6], 2, &csr);
        assert_eq!(coalesced.len(), 4);
    }

    // All 19 optimizers: proto round-trip, microkernel emission (v2 & v3), and numerical updates
    assert!(
        SparseCoreOptimizerConfig::from_proto(&OptimizationParametersProto::default()).is_err()
    );
    let dyn_lr_proto = OptimizationParametersProto {
        learning_rate: Some(LearningRateProto {
            learning_rate: Some(
                crate::proto::generated_prost_schemas::tensorflow::tpu::learning_rate::LearningRate::Dynamic(
                    crate::proto::generated_prost_schemas::tensorflow::tpu::OptimizerDynamicInput::default(),
                ),
            ),
        }),
        parameters: Some(
            crate::proto::generated_prost_schemas::tensorflow::tpu::optimization_parameters::Parameters::StochasticGradientDescent(
                crate::proto::StochasticGradientDescentParametersProto {},
            ),
        ),
        ..OptimizationParametersProto::default()
    };
    assert!(SparseCoreOptimizerConfig::from_proto(&dyn_lr_proto).is_ok());

    let all_optimizers = [
        SparseCoreGradientOptimizer::Sgd,
        SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
        SparseCoreGradientOptimizer::AdagradMomentum {
            momentum: 0.9,
            use_nesterov: true,
            exponent: 2.0,
            beta2: 0.99,
            epsilon: 1e-6,
        },
        SparseCoreGradientOptimizer::AdagradMomentum {
            momentum: 0.9,
            use_nesterov: false,
            exponent: 0.0,
            beta2: 0.0,
            epsilon: 0.0,
        },
        SparseCoreGradientOptimizer::BoundedAdagrad {
            update_accumulator_first: true,
            max_var_update: 0.5,
            max_accumulator: 10.0,
        },
        SparseCoreGradientOptimizer::BoundedAdagrad {
            update_accumulator_first: false,
            max_var_update: 0.0,
            max_accumulator: 0.0,
        },
        SparseCoreGradientOptimizer::MdlAdagradLight {
            l2: 0.01,
            lr_power: -0.5,
            min_servable_mdl_benefit: 0.01,
            mdl_benefit_rampup_coeff: 1.0,
        },
        SparseCoreGradientOptimizer::MdlAdagradLight {
            l2: 0.01,
            lr_power: 0.0,
            min_servable_mdl_benefit: 100.0,
            mdl_benefit_rampup_coeff: 0.5,
        },
        SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
            l1_regularization_strength: 0.001,
            l2_regularization_strength: 0.01,
            probability_exponent: 0.5,
            max_lr_multiplier: 4.0,
            accumulator_decay: 0.01,
        },
        SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
            l1_regularization_strength: 100.0,
            l2_regularization_strength: 0.01,
            probability_exponent: 0.5,
            max_lr_multiplier: 4.0,
            accumulator_decay: 0.01,
        },
        SparseCoreGradientOptimizer::ProximalAdagrad {
            l1: 0.001,
            l2: 0.01,
        },
        SparseCoreGradientOptimizer::ProximalAdagrad {
            l1: 100.0,
            l2: 0.01,
        },
        SparseCoreGradientOptimizer::Adam {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            use_non_lazy_adam: true,
            use_sum_inside_sqrt: true,
        },
        SparseCoreGradientOptimizer::Adam {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 0.0,
            use_non_lazy_adam: false,
            use_sum_inside_sqrt: false,
        },
        SparseCoreGradientOptimizer::Ftrl {
            l1: 0.001,
            l2: 0.1,
            lr_power: -0.5,
            beta: 1.0,
            multiply_linear_by_lr: true,
        },
        SparseCoreGradientOptimizer::Ftrl {
            l1: 100.0,
            l2: 0.1,
            lr_power: 0.0,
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
        SparseCoreGradientOptimizer::Momentum {
            momentum: 0.9,
            use_nesterov: false,
        },
        SparseCoreGradientOptimizer::RmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 0.0,
        },
        SparseCoreGradientOptimizer::CenteredRmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 0.0,
        },
        SparseCoreGradientOptimizer::OnlineYogi {
            l1: 0.001,
            l2: 0.01,
            beta2: 0.99,
        },
        SparseCoreGradientOptimizer::OnlineYogi {
            l1: 100.0,
            l2: 0.01,
            beta2: 0.99,
        },
        SparseCoreGradientOptimizer::ProximalYogi {
            l1: 0.001,
            l2: 0.01,
            beta1: 0.9,
            beta2: 0.99,
            epsilon: 0.0,
        },
        SparseCoreGradientOptimizer::ProximalYogi {
            l1: 100.0,
            l2: 0.01,
            beta1: 0.9,
            beta2: 0.99,
            epsilon: 1e-6,
        },
        SparseCoreGradientOptimizer::Assign,
        SparseCoreGradientOptimizer::FrequencyEstimator {
            tau: 10.0,
            max_delta: 5.0,
            outlier_threshold: 0.5,
            weight_exponent: 1.5,
        },
        SparseCoreGradientOptimizer::UserDefinedProgram {
            program: Box::new(HloModuleProto::default()),
        },
        SparseCoreGradientOptimizer::Adadelta {
            rho: 0.95,
            epsilon: 0.0,
        },
    ];

    for (idx, opt) in all_optimizers.into_iter().enumerate() {
        assert!(opt.opcode_id() <= 18);
        assert!(opt.state_slot_count() <= 3);
        let mut cfg = SparseCoreOptimizerConfig::new(opt, 0.1);
        if (idx & 1) == 0 {
            cfg.weight_decay_factor = 0.01;
            cfg.multiply_weight_decay_by_lr = (idx & 2) == 0;
            cfg.gradient_clip = Some((-2.0, 2.0));
            cfg.weight_clip = Some((-10.0, 10.0));
        }
        let pb = cfg.to_proto();
        let parsed = SparseCoreOptimizerConfig::from_proto(&pb);
        assert!(parsed.is_ok());
        if let Ok(re_cfg) = parsed {
            assert_eq!(re_cfg.emit_tec_microkernel_bitstream(2).len(), 64);
            assert_eq!(re_cfg.emit_tec_microkernel_bitstream(3).len(), 96);
            // Pass positive, negative, and zero gradients across 3 elements (covers Lion >0, <0, ==0 & FrequencyEstimator > / <= threshold!)
            let mut w = [1.0_f32, -1.0, 0.0];
            let mut s0 = [0.1_f32, 0.1, 0.0];
            let mut s1 = [0.1_f32, 0.1, 0.0];
            let mut s2 = [0.05_f32, 0.05, 0.0];
            re_cfg.apply_row_update(&mut w, &mut s0, &mut s1, &mut s2, &[1.2, -0.2, 0.0]);
        }
    }
    // Also exercise ClippingLimitsProto with lower: None and upper: None
    let open_clip_proto = OptimizationParametersProto {
        clipping_limits: Some(ClippingLimitsProto {
            lower: None,
            upper: None,
        }),
        parameters: Some(
            crate::proto::generated_prost_schemas::tensorflow::tpu::optimization_parameters::Parameters::Assign(
                crate::proto::AssignParametersProto {},
            ),
        ),
        ..OptimizationParametersProto::default()
    };
    assert!(SparseCoreOptimizerConfig::from_proto(&open_clip_proto).is_ok());
}

#[test]
#[allow(clippy::too_many_lines)]
fn serialization_riegeli_relocations_abi_and_five_phase_compile_cover_all_branches() {
    let mlir_src = b"module @phase6_exec { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> return %0 : tensor<4xf32> } }";
    let compiled = CompiledProgram::compile("mlir", mlir_src, b"");
    assert!(compiled.is_ok());
    if let Ok(mut prog) = compiled {
        // Generation-specific IsaProgramProto::isa_programs oneof across all generations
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
            let isa_p = prog.build_isa_program_proto_for_generation(tpu_gen);
            assert!(isa_p.isa_programs.is_some());
            let reloc_bs = prog.relocate_generation_bitstream(
                tpu_gen,
                &[DeviceAddress(0x1000), DeviceAddress(0x2000)],
                &[DeviceAddress(0x3000)],
            );
            assert_ne!(reloc_bs, [] as [u8; 0]);
            let width = generation_bundle_byte_width(tpu_gen);
            for chunk in reloc_bs.chunks_exact(width) {
                assert!(decode_bundle_for_generation(tpu_gen, chunk).is_ok());
            }
        }

        // HostCommandEnvelopeProto synthesis for Infeed, Outfeed, HostCallback, and regular op
        prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 10,
            opcode: TpuOpCode::Infeed,
            operand_slots: Vec::new(),
            output_slot: 3,
            sync_flag_id: 4,
            attrs: InstructionAttrs::default(),
        });
        prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 11,
            opcode: TpuOpCode::Outfeed,
            operand_slots: vec![3],
            output_slot: 3,
            sync_flag_id: 5,
            attrs: InstructionAttrs::default(),
        });
        prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 12,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![3],
            output_slot: 3,
            sync_flag_id: 6,
            attrs: InstructionAttrs {
                custom_call_target: String::from("PyHostCallback"),
                ..InstructionAttrs::default()
            },
        });
        let hc = prog.build_host_command_envelopes();
        assert_eq!(hc.len(), 3);

        let meta = prog.build_compiler_metadata_proto();
        assert!(meta.trap_metadata.is_some());

        let abi = prog.build_executable_abi_version_proto();
        assert!(CompiledProgram::verify_executable_abi_version(&abi).is_ok());
        assert!(
            CompiledProgram::verify_executable_abi_version(&PjRtExecutableAbiVersionProto {
                platform: 0,
                version: vec![1],
            })
            .is_err()
        );
        assert!(
            CompiledProgram::verify_executable_abi_version(&PjRtExecutableAbiVersionProto {
                platform: 0x5450_5500,
                version: Vec::new(),
            })
            .is_err()
        );

        let reloc_proto = prog.to_relocatable_proto();
        assert_eq!(reloc_proto.programs.len(), 1);

        // Riegeli HighwayHash64 container round-trip + corruption detection
        let mut riegeli_bytes = prog.serialize_riegeli_executable();
        let from_riegeli = CompiledProgram::deserialize_riegeli_executable(&riegeli_bytes);
        assert!(from_riegeli.is_ok());
        let auto_riegeli = CompiledProgram::deserialize(&riegeli_bytes);
        assert!(auto_riegeli.is_ok());
        if let Some(byte52) = riegeli_bytes.get_mut(52) {
            *byte52 ^= 0xFF;
        }
        assert!(CompiledProgram::deserialize_riegeli_executable(&riegeli_bytes).is_err());
        assert!(CompiledProgram::deserialize(&riegeli_bytes).is_err());
    }

    // 5-phase PJRT_PhaseCompile sequential pipeline, inspection, and consumer_phases validation
    let stages_res = CompiledProgram::run_five_phase_pipeline(mlir_src, b"");
    assert!(stages_res.is_ok());
    if let Ok(stages) = stages_res {
        assert_eq!(stages.len(), COMPILATION_PHASE_NAMES.len());
        if let Some(first_stage) = stages.first() {
            let inspected = CompiledProgram::inspect_partial_program(&first_stage.encode_proto());
            assert!(inspected.is_ok());
        }
    }
    assert!(CompiledProgram::inspect_partial_program(&[0xFF, 0xFF, 0xFF]).is_err());
    let empty_p = PjRtPartialProgramProto {
        program: Vec::new(),
        producer_phase: String::from("hlo_verification"),
        ..PjRtPartialProgramProto::default()
    };
    assert!(CompiledProgram::inspect_partial_program(&empty_p.encode_proto()).is_err());
    let bad_inner_p = PjRtPartialProgramProto {
        program: b"invalid_ltpuexec".to_vec(),
        producer_phase: String::from("hlo_verification"),
        ..PjRtPartialProgramProto::default()
    };
    assert!(CompiledProgram::inspect_partial_program(&bad_inner_p.encode_proto()).is_err());

    let restricted_partial = PjRtPartialProgramProto {
        program: mlir_src.to_vec(),
        program_format: String::from("mlir"),
        producer_phase: String::from("hlo_verification"),
        consumer_phases: vec![String::from("tpu_layout_assignment")],
        version: String::from(crate::LIBTPU_PYPI_VERSION),
        program_name: String::from("restricted"),
    };
    assert!(
        CompiledProgram::run_compilation_phase(
            "binary_serialization",
            &restricted_partial.encode_proto(),
            b"",
        )
        .is_err()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase6_100_percent_branch_closure() {
    use crate::compiler::passes::LinearScanRegisterAllocator;
    use crate::compiler::roundtrip_generation_bundle;
    use crate::compiler::vliw::{
        LloVliwScheduler, ModuloPipelineScheduler, PolyhedralTileSchedule, VliwScoreboard,
    };

    // 1. isel.rs: mosaic_ast == None on valid HLO + empty AstFunction (mosaic_ops.is_empty())
    let sel = LloInstructionSelector::new(TpuGeneration::V6e);
    let valid_hlo = HloModuleProto {
        name: String::from("h_only"),
        computations: vec![HloComputationProto {
            name: String::from("main"),
            instructions: vec![HloInstructionProto {
                id: 1,
                name: String::from("a"),
                opcode: String::from("add"),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(sel.select_from_hlo_and_mosaic(&valid_hlo, None).is_ok());
    if let Ok(empty_mosaic) =
        parse_mlir_ast_module("module @m { func.func private @empty_fn(%arg0: tensor<4xf32>) }")
    {
        assert!(
            sel.select_from_hlo_and_mosaic(&valid_hlo, Some(&empty_mosaic))
                .is_ok()
        );
    }

    // 2. regalloc.rs: expired interval eviction (act_end < start_pc -> free_regs.push(phys))
    let mut expiry_ir = LloIr {
        module_name: String::from("expiry"),
        generation: TpuGeneration::V5e,
        next_vreg_id: 4,
        blocks: vec![LloBasicBlock {
            label: String::from("b0"),
            is_loop_body: false,
            trip_count: None,
            ops: vec![
                LloMicroOp {
                    id: 0,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::Virtual {
                        id: 0,
                        class: LloRegClass::Vreg,
                    }],
                    uses: Vec::new(),
                    imm_value: 0,
                    latency_cycles: 2,
                    memory_space: 1,
                    hlo_source_name: String::from("op0"),
                },
                LloMicroOp {
                    id: 1,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::Virtual {
                        id: 1,
                        class: LloRegClass::Vreg,
                    }],
                    uses: vec![LloRegOperand::Virtual {
                        id: 0,
                        class: LloRegClass::Vreg,
                    }],
                    imm_value: 0,
                    latency_cycles: 2,
                    memory_space: 1,
                    hlo_source_name: String::from("op1"),
                },
                LloMicroOp {
                    id: 2,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::Virtual {
                        id: 2,
                        class: LloRegClass::Vreg,
                    }],
                    uses: vec![LloRegOperand::Virtual {
                        id: 1,
                        class: LloRegClass::Vreg,
                    }],
                    imm_value: 0,
                    latency_cycles: 2,
                    memory_space: 1,
                    hlo_source_name: String::from("op2"),
                },
            ],
        }],
    };
    assert!(
        LloRegisterAllocator::new(TpuGeneration::V5e)
            .allocate(&mut expiry_ir)
            .is_ok()
    );

    // 3. packer.rs: Immediate in defs (scoreboard_key == None) + V2 single-vector-slot overflow
    let imm_vec_ir = LloIr {
        module_name: String::from("imm_v2"),
        generation: TpuGeneration::V2,
        next_vreg_id: 4,
        blocks: vec![LloBasicBlock {
            label: String::from("b"),
            is_loop_body: false,
            trip_count: None,
            ops: vec![
                LloMicroOp {
                    id: 0,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::Immediate(0)],
                    uses: Vec::new(),
                    imm_value: 0,
                    latency_cycles: 1,
                    memory_space: 1,
                    hlo_source_name: String::from("v_a"),
                },
                LloMicroOp {
                    id: 1,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector1,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::Immediate(1)],
                    uses: Vec::new(),
                    imm_value: 0,
                    latency_cycles: 1,
                    memory_space: 1,
                    hlo_source_name: String::from("v_b"),
                },
                LloMicroOp {
                    id: 2,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::Immediate(2)],
                    uses: Vec::new(),
                    imm_value: 0,
                    latency_cycles: 1,
                    memory_space: 1,
                    hlo_source_name: String::from("v_c"),
                },
            ],
        }],
    };
    assert_eq!(
        LloVliwBundlePacker::new(TpuGeneration::V2)
            .pack_ir(&imm_vec_ir)
            .bundles
            .len(),
        3
    );
    assert_eq!(
        LloVliwBundlePacker::new(TpuGeneration::V6e)
            .pack_ir(&imm_vec_ir)
            .bundles
            .len(),
        2
    );

    // 4. isa/codecs.rs: dst_space == 3, collective dma roundtrip, V7x canonical 64B + unknown gen_raw
    let mut dst_cmem = LloBundle {
        generation: TpuGeneration::V7x,
        bundle_flags: 0x0010,
        ..LloBundle::default()
    };
    dst_cmem.dma_slot.dma_opcode = 14;
    dst_cmem.dma_slot.collective_op = 14;
    dst_cmem.dma_slot.dst_space = 3;
    assert!(
        PufferfishIsaCodec::to_isa_program_proto(&[dst_cmem])
            .bundles
            .first()
            .is_some_and(|b| b.cmem_load.is_some())
    );
    for tpu_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        assert!(roundtrip_generation_bundle(tpu_gen, &dst_cmem).is_ok());
    }
    let iwc_canon = encode_canonical_64b_bundle(&dst_cmem);
    assert!(decode_canonical_64b_bundle(&iwc_canon, 0).is_ok());
    assert!(decode_canonical_64b_bundle(&[0x77; 64], 0).is_err());
    assert!(decode_canonical_64b_bundle(&[], 0).is_err());
    let mut unknown_gen_word = encode_canonical_64b_bundle(&LloBundle::default());
    unknown_gen_word[6] = 200;
    unknown_gen_word[7] = compute_bundle_highway_tag8(&unknown_gen_word);
    assert!(decode_canonical_64b_bundle(&unknown_gen_word, 0).is_ok());
    assert!(JellyfishIsaCodec::disassemble_stream(&[0_u8; 32]).is_err());

    // 5. sparsecore/codecs.rs, optimizers.rs, spmem_coo_gather.rs
    assert_eq!(SparseCoreSubcoreKind::Scs.mnemonic(), "SCS");
    assert_eq!(SparseCoreSubcoreKind::Tac.mnemonic(), "TAC");
    assert_eq!(SparseCoreSubcoreKind::Tec.mnemonic(), "TEC");
    let mut sc_v2_bad_op = [0_u8; 16];
    sc_v2_bad_op[0] = SparseCoreV2Codec::MAGIC;
    sc_v2_bad_op[1] = 7;
    sc_v2_bad_op[3] = compute_sparsecore_tag8(&sc_v2_bad_op);
    assert!(SparseCoreV2Codec::decode(&sc_v2_bad_op, 0).is_err());
    assert!(SparseCoreV2Codec::disassemble_stream(&[]).is_err());
    assert!(SparseCoreV2Codec::disassemble_stream(&[0_u8; 3]).is_err());
    assert!(SparseCoreV2Codec::disassemble_stream(&sc_v2_bad_op).is_err());

    let mut sc_v3_bad_op = [0_u8; 24];
    sc_v3_bad_op[0] = SparseCoreV3Codec::MAGIC;
    sc_v3_bad_op[1] = 7;
    sc_v3_bad_op[3] = compute_sparsecore_tag8(&sc_v3_bad_op);
    assert!(SparseCoreV3Codec::decode(&sc_v3_bad_op, 0).is_err());
    assert!(SparseCoreV3Codec::disassemble_stream(&[]).is_err());
    assert!(SparseCoreV3Codec::disassemble_stream(&[0_u8; 3]).is_err());
    assert!(SparseCoreV3Codec::disassemble_stream(&sc_v3_bad_op).is_err());

    for pos_eps_opt in [
        SparseCoreGradientOptimizer::RmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 1e-5,
        },
        SparseCoreGradientOptimizer::CenteredRmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 1e-5,
        },
        SparseCoreGradientOptimizer::Adadelta {
            rho: 0.95,
            epsilon: 1e-5,
        },
        SparseCoreGradientOptimizer::AdagradMomentum {
            momentum: 0.9,
            use_nesterov: false,
            exponent: 2.0,
            beta2: 1.5,
            epsilon: 1e-5,
        },
        SparseCoreGradientOptimizer::Lion {
            beta1: 0.9,
            beta2: 0.99,
        },
    ] {
        let cfg = SparseCoreOptimizerConfig::new(pos_eps_opt, 0.05);
        let parsed = SparseCoreOptimizerConfig::from_proto(&cfg.to_proto());
        assert!(parsed.is_ok());
        if let Ok(c) = parsed {
            let mut w = [1.0_f32, -1.0, 0.0];
            let mut s0 = [0.1_f32, 0.1, 0.0];
            let mut s1 = [0.1_f32, 0.1, 0.0];
            let mut s2 = [0.1_f32, 0.1, 0.0];
            c.apply_row_update(&mut w, &mut s0, &mut s1, &mut s2, &[0.5, -5.0, 0.0]);
        }
    }
    assert!(
        CooCsrSorter::sort_and_dedup(
            2,
            8,
            &[CooSparseEntry {
                sample_id: 0,
                row_id: 99,
                weight: 1.0,
            }],
        )
        .is_err()
    );

    // 6. vliw.rs: extract_slot_bitfield None, parse_llo_assembly Err, VliwScoreboard, ModuloPipelineScheduler, pack_independent_bundles, from_llo_bundle Err
    assert!(
        extract_slot_bitfield(TpuGeneration::V2, &[0_u8; 1], crate::elf::IsaSlotKind::M0).is_none()
    );
    assert!(parse_llo_assembly("[pc=0000 gen=v5 stall=0] { BAD_SLOT }").is_err());
    assert!(assemble_llo_bundle("[pc=0000 gen=v6 stall=0] { S0(s1}").is_err());
    assert_ne!(disassemble_llo_bundle(&LloBundle::default(), 0), "");
    let sb = VliwScoreboard::default();
    assert_eq!(sb.check_vmem_bank_conflict(Some(0), Some(0)), (0, 1));
    assert_eq!(sb.check_vmem_bank_conflict(Some(0), Some(256)), (0, 0));
    assert_eq!(sb.check_vmem_bank_conflict(None, Some(256)), (1, 0));
    assert_eq!(sb.check_vmem_bank_conflict(None, None), (0, 0));

    let mod_sched = ModuloPipelineScheduler::new(TpuGeneration::V6e);
    let loop_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::ExpF32,
            operand_slots: vec![2],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::Outfeed,
            operand_slots: vec![3],
            output_slot: 4,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![3, 0],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
    ];
    let (resource_bound, recurrence_bound, mii) =
        mod_sched.compute_minimum_initiation_interval(&loop_bundles);
    assert!(mii >= resource_bound.max(recurrence_bound));
    let barna = mod_sched.lower_sparse_core_to_barnacore_proto("sc_mod", &loop_bundles);
    assert_eq!(barna.executable_name, "sc_mod_barnacore");
    if let Some(first_lb) = loop_bundles.first() {
        let tile_plan = mod_sched.schedule_tile_loop(
            first_lb,
            &PolyhedralTileSchedule {
                batch_tiles: 1,
                m_tiles: 2,
                n_tiles: 2,
                k_tiles: 2,
                ping_vmem_offset: 0x1000,
                pong_vmem_offset: 0x2000,
                prefetch_sync_flag_id: 3,
            },
        );
        assert_eq!(tile_plan.staged_bundles.len(), 4);
        let sp_proto =
            mod_sched.to_software_pipeline_schedule_proto("loop0", &loop_bundles, &tile_plan);
        assert_eq!(sp_proto.stages.len(), 4);
        let bs_proto = mod_sched.to_bundle_schedule_proto("sched0", &tile_plan);
        assert_eq!(bs_proto.scheduled_instructions.len(), 4);
    }

    // Co-issue MXU, XLU, and DMA in LloVliwScheduler::pack_independent_bundles
    let vliw_sched = LloVliwScheduler::new(TpuGeneration::V6e);
    let dma_pair = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 1],
            output_slot: 8,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Outfeed,
            operand_slots: vec![2],
            output_slot: 9,
            sync_flag_id: 4,
            attrs: InstructionAttrs::default(),
        },
    ];
    let packed_co = vliw_sched.pack_independent_bundles(&loop_bundles);
    assert!(!packed_co.len().eq(&0));
    assert_eq!(vliw_sched.pack_independent_bundles(&dma_pair).len(), 1);

    let mut invalid_op_bundle = LloBundle::default();
    invalid_op_bundle.vector_slots[0].opcode = 250;
    assert!(TpuInstructionBundle::from_llo_bundle(&invalid_op_bundle, 0).is_err());

    // 7. passes.rs & serialization.rs remaining methods & error branches
    let mlir_src = b"module @clos { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> %1 = stablehlo.multiply %0, %arg2 : tensor<4xf32> %2 = stablehlo.subtract %1, %arg0 : tensor<4xf32> return %2 : tensor<4xf32> } }";
    if let Ok(mut prog) = CompiledProgram::compile("mlir", mlir_src, b"") {
        let intervals = prog.compute_liveness_intervals();
        let no_spill_alloc = LinearScanRegisterAllocator::new(TpuGeneration::V6e);
        let no_spill_rep = no_spill_alloc.allocate(&intervals, 0x10000);
        let mut base_bundles = vec![LloBundle::default(); prog.instruction_bundles.len().max(1)];
        let unchanged = no_spill_rep.splice_spill_bundles(&base_bundles);
        assert_eq!(unchanged.len(), base_bundles.len());

        let tight_ls = LinearScanRegisterAllocator::with_max_vregs(TpuGeneration::V6e, 2);
        let spill_rep = tight_ls.allocate(&intervals, 0x20000);
        let ra_proto = spill_rep.to_llo_register_allocation_proto(&intervals);
        assert!(!ra_proto.live_intervals.len().eq(&0));
        base_bundles.resize(prog.instruction_bundles.len() + 4, LloBundle::default());
        let spliced = spill_rep.splice_spill_bundles(&base_bundles);
        assert!(spliced.len() >= base_bundles.len());

        prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 9,
            opcode: TpuOpCode::Outfeed,
            operand_slots: vec![0],
            output_slot: 3,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        });
        prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 10,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SparseCoreGather"),
                ..InstructionAttrs::default()
            },
        });
        assert_eq!(prog.build_host_command_envelopes().len(), 1);
        let remat_over = prog.pass_hlo_rematerialization(0);
        assert!(remat_over.rematerialized_count >= 1);
        let remat_under = prog.pass_hlo_rematerialization(u64::MAX);
        assert_eq!(remat_under.rematerialized_count, 0);

        let _alias_match = prog.build_input_output_buffer_alias_config_proto();
        if let Ok(sh8) = Shape::new(
            ElementType::F32,
            vec![8],
            None,
            Some(MemoryLayout::default_tpu_tiled(1)),
        ) {
            prog.output_shapes = vec![sh8];
        }
        let alias_mismatch = prog.build_input_output_buffer_alias_config_proto();
        assert_eq!(alias_mismatch.total_aliased_bytes, 0);

        prog.compile_options_bytes = vec![0xFF, 0xFF, 0xFF];
        assert!(prog.to_serialized_executable_proto().is_err());
    }
    assert!(CompiledProgram::run_five_phase_pipeline(b"", b"").is_err());
}
