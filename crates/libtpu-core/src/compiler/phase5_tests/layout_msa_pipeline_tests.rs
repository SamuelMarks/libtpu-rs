//! Unit tests for layout/MXU tiling, fusion, rematerialization, MSA prefetch, and pipeline.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn test_layout_mxu_tiling_fusion_and_rematerialization_passes() -> LibTpuResult<()> {
    // Test sub-32-bit packing tiles (BF16=16b, F8E4M3FN=8b, S4=4b, F64=64b, C128=128b) + (2,128)/(4,128)/(8,128)
    let bf16_2x128 = ShapeProto {
        element_type: PrimitiveType::Bf16 as i32,
        dimensions: vec![2, 129],
        is_dynamic_dimension: vec![false, false],
        layout: Some(Box::new(LayoutProto {
            minor_to_major: vec![0, 1], // non-canonical -> triggers XLU transpose relayout!
            ..LayoutProto::default()
        })),
        ..ShapeProto::default()
    };
    let fp8_4x128 = ShapeProto {
        element_type: PrimitiveType::F8e4m3fn as i32,
        dimensions: vec![4, 128],
        is_dynamic_dimension: vec![false, false],
        ..ShapeProto::default()
    };
    let int4_8x128 = ShapeProto {
        element_type: PrimitiveType::S4 as i32,
        dimensions: vec![8, 128],
        is_dynamic_dimension: vec![false, false],
        ..ShapeProto::default()
    };
    let mut lay_mod = HloModuleProto {
        entry_computation_id: 1,
        host_program_shape: Some(ProgramShapeProto {
            parameters: vec![bf16_2x128.clone(), fp8_4x128.clone()],
            result: Some(int4_8x128.clone()),
            parameter_names: vec![String::from("a"), String::from("b")],
        }),
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("a"),
                    opcode: String::from("parameter"),
                    constrain_layout: true,
                    shape: Some(bf16_2x128),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("b"),
                    opcode: String::from("parameter"),
                    shape: Some(fp8_4x128),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("dot_pack"),
                    opcode: String::from("dot"),
                    shape: Some(int4_8x128),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let lay_rep = TpuLayoutAssignmentPass::new(true, true).run(&mut lay_mod)?;
    assert_eq!(lay_rep.inserted_transposes, 1);
    assert_eq!(lay_rep.inserted_pads, 1);
    assert_eq!(lay_rep.inserted_bitcast_packs, 2);
    assert_eq!(primitive_type_bit_width(PrimitiveType::F64 as i32), 64);
    assert_eq!(primitive_type_bit_width(PrimitiveType::C128 as i32), 128);

    // Invalid constrain_layout error path
    let mut bad_lay = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![HloInstructionProto {
                id: 1,
                opcode: String::from("parameter"),
                constrain_layout: true,
                shape: Some(ShapeProto {
                    element_type: PrimitiveType::F32 as i32,
                    dimensions: vec![4, 4],
                    layout: Some(Box::new(LayoutProto {
                        minor_to_major: vec![0, 0],
                        ..LayoutProto::default()
                    })),
                    ..ShapeProto::default()
                }),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(
        TpuLayoutAssignmentPass::default()
            .run(&mut bad_lay)
            .is_err()
    );

    // MxuTilingPass across V2 (128, 1 MXU), V3 (128, 2 MXUs), V5p (128, 4 MXUs), V6e/V7x (256, 4 MXUs)
    for (tpu_gen, expected_dim, expected_mxus) in [
        (TpuGeneration::V2, 128, 1),
        (TpuGeneration::V3, 128, 2),
        (TpuGeneration::V5p, 128, 4),
        (TpuGeneration::V6e, 256, 4),
        (TpuGeneration::V7x, 256, 4),
    ] {
        let mut tile_mod = HloModuleProto {
            computations: vec![HloComputationProto {
                id: 1,
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[512, 512])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[512, 512])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("dot"),
                        shape: Some(f32_shape(&[512, 512])),
                        operand_ids: vec![1, 2],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let mxu_rep = MxuTilingPass::new(tpu_gen).run(&mut tile_mod);
        assert_eq!(mxu_rep.systolic_dim, expected_dim);
        assert_eq!(mxu_rep.mxus_per_core, expected_mxus);
        assert_eq!(mxu_rep.schedules.len(), 1);
        assert!(
            mxu_rep
                .schedules
                .first()
                .is_some_and(|s| s.accumulator_chaining)
        );
    }

    // Producer-Consumer Fusion + Budget rejection + Multi-Output Fusion
    let mut fus_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 5,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[64, 64])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[64, 64])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("exponential"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![3, 4],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    // First test tight budget rejection
    let rej_rep = TpuProducerConsumerFusionPass::new(128, 1).run(&mut fus_mod);
    assert_eq!(rej_rep.rejected_for_budget, 1);
    // Now fuse with V6e hardware budget
    let pc_rep =
        TpuProducerConsumerFusionPass::for_generation(TpuGeneration::V6e).run(&mut fus_mod);
    assert_eq!(pc_rep.fused_producers, 2);
    assert_eq!(pc_rep.created_fusion_computations, 1);

    // MultiOutputFusionPass on sibling ops sharing parameter 1
    let mut mof_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 4,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[32, 32])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[32, 32])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[32, 32])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[32, 32])),
                    operand_ids: vec![2, 3],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let mof_rep = MultiOutputFusionPass::new(1024 * 1024).run(&mut mof_mod);
    assert_eq!(mof_rep.multi_output_fusions, 1);

    // HloRematerializationPass shrinking peak memory across long live range
    let mut remat_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("remat_entry"),
            root_id: 6,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[256, 256])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("cheap_exp"),
                    opcode: String::from("exponential"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("mid1"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("mid2"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![3, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    name: String::from("mid3"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![4, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    name: String::from("late_add"),
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![5, 2],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let remat_summary = HloRematerializationPass::new(512 * 1024).run(&mut remat_mod);
    assert!(remat_summary.rematerialized_count >= 1);
    assert!(remat_summary.peak_memory_after_bytes <= remat_summary.peak_memory_before_bytes);

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_msa_double_buffered_prefetch_heap_simulator_donation_and_cost_model() -> LibTpuResult<()> {
    for ms in [
        TpuMsaMemorySpace::Hbm,
        TpuMsaMemorySpace::Vmem,
        TpuMsaMemorySpace::Smem,
        TpuMsaMemorySpace::Cmem,
    ] {
        assert_ne!(
            ms.to_jellyfish_proto(),
            JellyfishMemorySpaceProto::MemorySpaceNone
        );
        assert!(ms.alignment_bytes() >= 64);
    }

    // Build TPU v4 module with scalar constant (SMEM=2), multi-use tensor (CMEM=3),
    // intermediate tensor (VMEM=1), HBM parameters (HBM=0), ping/pong prefetched dot, and buffer_donor!
    let mut v4_mod = HloModuleProto {
        id: 1,
        name: String::from("v4_msa_mod"),
        entry_computation_id: 1,
        buffer_donor: Some(HloBufferDonorProto {
            entries: vec![HloBufferDonorEntryProto {
                parameter_number: 0,
                parameter_shape_index: Vec::new(),
            }],
        }),
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 7,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    parameter_number: 0,
                    shape: Some(f32_shape(&[128, 128])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("p1"),
                    opcode: String::from("parameter"),
                    parameter_number: 1,
                    shape: Some(f32_shape(&[128, 128])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("scalar_c"),
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[])),
                    literal: Some(LiteralProto {
                        f32s: vec![1.0],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("cmem_shared"),
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[128, 128])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    name: String::from("vmem_tmp"),
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[128, 128])),
                    operand_ids: vec![4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    name: String::from("dot_ab"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[128, 128])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    name: String::from("out_add"),
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[128, 128])),
                    operand_ids: vec![6, 4],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let mut msa = MemorySpaceAssignmentPass::for_generation(TpuGeneration::V4, 256);
    msa.expanded_scoped_vmem_mode = 2; // Enabled
    msa.sliced_prefetch_options = SlicedPrefetchOptionsProto {
        max_slices: 2,
        min_bytes: 1024,
        fail_on_non_alignment_boundary_slice_proposal: false,
        all_slice_time_permutations_threshold: 4,
        preferred_slice_size: 4 * 1024 * 1024,
    };
    msa.loop_optimizer_options = MemoryBoundLoopOptimizerOptionsProto {
        enabled: Some(true),
        desired_copy_ratio: Some(0.75),
        allow_unsatisfied_fully_pipelined_prefetch: Some(true),
        min_num_iterations: Some(2.0),
    };
    msa.sort_order_overrides = MsaSortOrderOverridesProto {
        overrides: vec![MsaSortOrderOverrideProto {
            hlo_position_matcher: Some(MsaHloPositionMatcherProto {
                instruction_name_regex: Some(String::from("vmem_tmp")),
                size_gte: Some(256),
                size_lte: Some(10 * 1024 * 1024),
                ..MsaHloPositionMatcherProto::default()
            }),
            override_options: Some(MsaSortOrderOverrideOptionsProto {
                options: Some(msa_sort_order_override_options::Options::AssignFirst(true)),
            }),
            apply_to_cross_program_prefetches: Some(false),
        }],
    };
    msa.tensor_overrides = MsaTensorOverridesProto {
        overrides: vec![
            MsaTensorOverrideProto {
                hlo_position_matcher: Some(MsaHloPositionMatcherProto {
                    instruction_name_regex: Some(String::from("vmem_tmp")),
                    ..MsaHloPositionMatcherProto::default()
                }),
                hlo_operand_filter: None,
                action: Some(msa_tensor_override::Action::PinInAlternateMemory(
                    MsaPinInAlternateMemoryActionProto {},
                )),
            },
            MsaTensorOverrideProto {
                hlo_position_matcher: Some(MsaHloPositionMatcherProto {
                    instruction_name_regex: Some(String::from("p1")),
                    ..MsaHloPositionMatcherProto::default()
                }),
                hlo_operand_filter: None,
                action: Some(msa_tensor_override::Action::KeepInDefaultMemory(
                    MsaKeepInDefaultMemoryActionProto {},
                )),
            },
        ],
    };
    msa.preferred_prefetch_overrides = PreferredPrefetchOverridesProto {
        fail_on_unsatisfied_override: Some(true),
        overrides: vec![PreferredPrefetchOverrideProto {
            hlo_operand_filter: Some(MsaHloOperandFilterProto {
                instruction_name_regex: Some(String::from("dot_ab")),
                operand_number: Some(0),
                ..MsaHloOperandFilterProto::default()
            }),
            override_options: Some(PreferredPrefetchOverrideOptionsProto {
                options: Some(preferred_prefetch_override_options::Options::PrefetchEagerness(0.8)),
                strict_timing: Some(true),
            }),
            fail_on_unsatisfied_override: Some(true),
        }],
    };

    let msa_rep = msa.run(&mut v4_mod)?;
    assert!(msa_rep.hbm_count >= 2);
    assert!(msa_rep.vmem_count >= 1);
    assert_eq!(msa_rep.smem_count, 1);
    assert_eq!(msa_rep.cmem_count, 1);
    assert_eq!(msa_rep.scheduled_prefetches, 2);
    assert_eq!(msa_rep.ping_buffers, 1);
    assert_eq!(msa_rep.pong_buffers, 1);

    // Run GlobalDecreasingSizeBestFitHeapSimulator and verify donation + serialized BufferAssignmentProto
    let heap_res = GlobalDecreasingSizeBestFitHeapSimulator::new(8192).run(&mut v4_mod);
    assert!(heap_res.alias_config.total_aliased_bytes > 0);
    assert_eq!(heap_res.buffer_assignment.buffer_aliases.len(), 1);
    assert_ne!(
        heap_res
            .compiled_memory_stats
            .serialized_buffer_assignment
            .len(),
        0
    );
    assert_ne!(
        heap_res
            .memory_usage_report
            .memory_space_allocation_entries
            .len(),
        0
    );

    // Also test explicit HloInputOutputAliasProto (kind=2 must_alias) + spacetime reuse across 3 sequential VMEM temps
    let mut seq_mod = HloModuleProto {
        name: String::from("seq_heap"),
        entry_computation_id: 1,
        input_output_alias: Some(HloInputOutputAliasProto {
            entries: vec![HloAliasEntryProto {
                output_shape_index: Vec::new(),
                parameter_number: 0,
                parameter_shape_index: Vec::new(),
                kind: 2,
            }],
        }),
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 5,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    parameter_number: 0,
                    shape: Some(f32_shape(&[64, 64])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("t1"),
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("t2"),
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("t3"),
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    name: String::from("out"),
                    opcode: String::from("exponential"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![4],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = MemorySpaceAssignmentPass::for_generation(TpuGeneration::V5e, 0).run(&mut seq_mod)?;
    let seq_heap = GlobalDecreasingSizeBestFitHeapSimulator::new(4096).run(&mut seq_mod);
    assert!(
        seq_heap
            .alias_config
            .alias_entries
            .first()
            .is_some_and(|e| e.must_alias)
    );

    // MSA OOM error paths: scoped_vmem_limit_kib > total_vmem & pinned tensor > remaining_vmem & strict override miss
    let oom_scoped = MemorySpaceAssignmentPass::for_generation(TpuGeneration::V2, 64 * 1024);
    assert!(oom_scoped.run(&mut seq_mod).is_err());

    let mut pin_oom = MemorySpaceAssignmentPass::for_generation(TpuGeneration::V2, 15 * 1024 + 512);
    pin_oom.tensor_overrides = MsaTensorOverridesProto {
        overrides: vec![MsaTensorOverrideProto {
            hlo_position_matcher: None,
            hlo_operand_filter: None,
            action: Some(msa_tensor_override::Action::PinInAlternateMemory(
                MsaPinInAlternateMemoryActionProto {},
            )),
        }],
    };
    let mut big_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 2,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[1024, 1024])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[1024, 1024])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(pin_oom.run(&mut big_mod).is_err());

    let mut strict_miss = MemorySpaceAssignmentPass::for_generation(TpuGeneration::V6e, 0);
    strict_miss.preferred_prefetch_overrides = PreferredPrefetchOverridesProto {
        fail_on_unsatisfied_override: Some(true),
        overrides: vec![PreferredPrefetchOverrideProto {
            hlo_operand_filter: Some(MsaHloOperandFilterProto {
                instruction_name_regex: Some(String::from("nonexistent_op_xyz")),
                ..MsaHloOperandFilterProto::default()
            }),
            override_options: None,
            fail_on_unsatisfied_override: None,
        }],
    };
    assert!(strict_miss.run(&mut big_mod).is_err());

    // MiddleEndCostModelEvaluator across all generations, modes, and validation strategies
    for tpu_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4Lite,
        TpuGeneration::V4,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        for mode in [
            JellyfishLearnedCostModelModeProto::Invalid,
            JellyfishLearnedCostModelModeProto::OnlyMlPrediction,
            JellyfishLearnedCostModelModeProto::OnlyDb,
            JellyfishLearnedCostModelModeProto::DbWithFallbackToMlPrediction,
            JellyfishLearnedCostModelModeProto::OnlyDataCollection,
        ] {
            for strat in [
                JellyfishMlOutputValidationStrategyProto::None,
                JellyfishMlOutputValidationStrategyProto::NeverTrust,
                JellyfishMlOutputValidationStrategyProto::AlwaysTrust,
                JellyfishMlOutputValidationStrategyProto::NoNegativeCycles,
            ] {
                let mut eval = MiddleEndCostModelEvaluator::new(
                    tpu_gen,
                    EmitterLearnedCostModelOptionsProto {
                        cost_model_mode: mode as i32,
                        ml_output_validation_strategy: strat as i32,
                        ..EmitterLearnedCostModelOptionsProto::default()
                    },
                );
                let mut db = BTreeMap::new();
                db.insert(String::from("v4_msa_mod"), 1234.0);
                eval.profile_db_ns = db;
                let cost = eval.evaluate_module(&v4_mod);
                assert!(cost.computation_stats.flop_count > 0.0);
                assert!(cost.computation_stats.transcendental_count > 0.0);
                assert!(cost.estimated_time_ns >= 0.0);
            }
        }
    }

    Ok(())
}

#[test]
fn test_end_to_end_xla_tpu_middle_end_pipeline() -> LibTpuResult<()> {
    let mut module = HloModuleProto {
        id: 1,
        name: String::from("e2e_middle_end"),
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 4,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("x"),
                    opcode: String::from("parameter"),
                    parameter_number: 0,
                    shape: Some(f32_shape(&[128, 128])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("w"),
                    opcode: String::from("parameter"),
                    parameter_number: 1,
                    shape: Some(f32_shape(&[128, 128])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("mm"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[128, 128])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("act"),
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[128, 128])),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let pipeline = XlaTpuMiddleEndPipeline::for_generation(TpuGeneration::V6e, 2);
    let artifacts = pipeline.run(&mut module)?;
    assert_eq!(artifacts.mxu_tiling_report.systolic_dim, 256);
    assert_ne!(
        artifacts
            .heap_simulation
            .buffer_assignment
            .buffer_allocations
            .len(),
        0
    );
    assert!(artifacts.cost_report.estimated_time_ns > 0.0);

    // Non-power-of-two (`3`) and `> 256` (`512`) partition counts skip Megatron TP block fusion cleanly
    let mut mod_np2 = module.clone();
    let art_3 = XlaTpuMiddleEndPipeline::for_generation(TpuGeneration::V5e, 3).run(&mut mod_np2)?;
    assert_eq!(art_3.megatron_tp_report.fused_swiglu_projections, 0);
    let mut mod_512 = module.clone();
    let art_512 =
        XlaTpuMiddleEndPipeline::for_generation(TpuGeneration::V5e, 512).run(&mut mod_512)?;
    assert_eq!(art_512.megatron_tp_report.fused_swiglu_projections, 0);
    let mut empty_m = HloModuleProto::default();
    let art_empty =
        XlaTpuMiddleEndPipeline::for_generation(TpuGeneration::V5e, 2).run(&mut empty_m)?;
    assert_eq!(art_empty.megatron_tp_report.fused_swiglu_projections, 0);
    Ok(())
}
