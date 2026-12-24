//! 100% branch-closure tests for `spmd`, `memory_space_assignment`, and `layout_and_fusion`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase5_100_percent_branch_closure() -> LibTpuResult<()> {
    // --- A. spmd.rs branch closure ---
    // 1. GspmdPartitionerPass on empty module + invalid mesh error + malformed JSON error
    let mut g_empty = HloModuleProto::default();
    assert_eq!(
        GspmdPartitionerPass::new(ShardyMeshProto::default(), 2)
            .run(&mut g_empty)?
            .partitioned_instructions,
        0
    );
    let bad_mesh = ShardyMeshProto {
        name: String::from("bad"),
        axes: vec![ShardyMeshAxisProto {
            name: String::from("x"),
            size: -1,
        }],
        device_ids: Vec::new(),
    };
    assert!(
        GspmdPartitionerPass::new(bad_mesh, 2)
            .run(&mut g_empty)
            .is_err()
    );
    let mut bad_json_fa = FrontendAttributes::default();
    bad_json_fa
        .map
        .insert(String::from(SDY_SHARDING_ATTR_KEY), String::from("invalid"));
    let mut g_bad_json = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![HloInstructionProto {
                id: 1,
                opcode: String::from("parameter"),
                frontend_attributes: Some(bad_json_fa),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(
        GspmdPartitionerPass::new(ShardyMeshProto::default(), 2)
            .run(&mut g_bad_json)
            .is_err()
    );

    // 2. GspmdPartitionerPass: halo_shift on exact root_id AND ragged_reshard on non-root instruction
    let mut rag_nonroot_fa = FrontendAttributes::default();
    rag_nonroot_fa.map.insert(
        String::from(SPMD_RAGGED_RESHARD_ATTR_KEY),
        String::from("1"),
    );
    let mut halo_exact_root_fa = FrontendAttributes::default();
    halo_exact_root_fa
        .map
        .insert(String::from(SPMD_HALO_SHIFT_ATTR_KEY), String::from("1"));
    let mut g_root_cases = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 2,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4])),
                    frontend_attributes: Some(rag_nonroot_fa),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![1],
                    frontend_attributes: Some(halo_exact_root_fa),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let gr_rep = GspmdPartitionerPass::new(ShardyMeshProto::default(), 2).run(&mut g_root_cases)?;
    assert_eq!(gr_rep.collective_permute_count, 1);
    assert_eq!(gr_rep.ragged_all_to_all_count, 1);

    // 3. ShardyPropagationPass: empty mesh with instructions + OpSharding type=3 with empty axis_sizes,
    //    sub.pre_size == 0 error, dot & transpose with 0 operands, transpose with 2 operands & negative dim,
    //    compatible_axes empty, dst_ds.is_closed, axes_overlap lhs.name != rhs.name, shared_contract false & not_recorded false
    let mut empty_mesh_with_inst = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 4])),
                    sharding: Some(OpShardingProto {
                        r#type: 3,
                        tile_assignment_dimensions: vec![2, 1],
                        tile_assignment_devices: vec![0, 1],
                        ..OpShardingProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: Vec::new(),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("transpose"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: Vec::new(),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(
        ShardyPropagationPass::new(ShardyMeshProto::default())
            .run(&mut empty_mesh_with_inst)
            .is_ok()
    );

    let pre_zero_sdy = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![ShardyDimensionShardingProto {
            axes: vec![ShardyAxisRefProto {
                name: String::from("data"),
                sub_axis_info: Some(ShardySubAxisInfoProto {
                    pre_size: 0,
                    size: 2,
                }),
            }],
            is_closed: false,
            priority: 0,
        }],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let mut pre_zero_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![HloInstructionProto {
                id: 1,
                opcode: String::from("parameter"),
                shape: Some(f32_shape(&[4])),
                frontend_attributes: Some(sdy_front_attrs(&pre_zero_sdy)),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(
        ShardyPropagationPass::with_linear_mesh(4)
            .run(&mut pre_zero_mod)
            .is_err()
    );

    let mesh_xy = ShardyMeshProto {
        name: String::from("xy"),
        axes: vec![
            ShardyMeshAxisProto {
                name: String::from("x"),
                size: 2,
            },
            ShardyMeshAxisProto {
                name: String::from("y"),
                size: 2,
            },
        ],
        device_ids: vec![0, 1, 2, 3],
    };
    let sdy_x0_y1 = ShardyTensorShardingProto {
        mesh_name: String::from("xy"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("x"),
                    sub_axis_info: None,
                }],
                is_closed: false,
                priority: 0,
            },
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("y"),
                    sub_axis_info: None,
                }],
                is_closed: false,
                priority: 0,
            },
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let sdy_closed_x1 = ShardyTensorShardingProto {
        mesh_name: String::from("xy"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: Vec::new(),
                is_closed: true, // closed -> dst_ds.is_closed true branch!
                priority: 0,
            },
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("x"),
                    sub_axis_info: None,
                }],
                is_closed: false,
                priority: 0,
            },
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: vec![ShardyAxisRefProto {
            name: String::from("x"),
            sub_axis_info: None,
        }],
    };
    let mut sdy_complex = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 4,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 4])),
                    frontend_attributes: Some(sdy_front_attrs(&sdy_x0_y1)),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 4])),
                    frontend_attributes: Some(sdy_front_attrs(&sdy_closed_x1)),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1, 2],
                    frontend_attributes: Some(sdy_front_attrs(&sdy_closed_x1)), // already has unreduced "x" + mismatched contract!
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("transpose"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![3, 1], // op_pos == 1 exercises consumer.opcode == "transpose" && op_pos == 0 false!
                    dimensions: vec![-1, 0], // -1 exercises usize::try_from(src_dim) Err!
                    frontend_attributes: Some(sdy_front_attrs(&sdy_x0_y1)),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(
        ShardyPropagationPass::new(mesh_xy)
            .run(&mut sdy_complex)
            .is_ok()
    );

    // --- B. memory_space_assignment.rs branch closure ---
    // 1. Strict prefetch override with filter=None, smem_limit_bytes=Some(0), sort override with options=None,
    //    tuple instruction in MSA, dot at idx=1 (target_pos == idx), dot with 0 operands in CostModel,
    //    empty computation in HeapSimulator, and 2-gap best-fit slack comparison!
    let mut msa_edge = MemorySpaceAssignmentPass::for_generation(TpuGeneration::V5e, 0);
    msa_edge.smem_limit_bytes = Some(0);
    msa_edge.preferred_prefetch_overrides = PreferredPrefetchOverridesProto {
        fail_on_unsatisfied_override: Some(true),
        overrides: vec![PreferredPrefetchOverrideProto {
            hlo_operand_filter: None,
            override_options: None,
            fail_on_unsatisfied_override: Some(true),
        }],
    };
    msa_edge.sort_order_overrides = MsaSortOrderOverridesProto {
        overrides: vec![MsaSortOrderOverrideProto {
            hlo_position_matcher: None,
            override_options: None,
            apply_to_cross_program_prefetches: None,
        }],
    };

    let mut msa_edge_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 5,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[32, 32])),
                    ..HloInstructionProto::default()
                },
                // Dot right after parameter -> copy-start inserted right after param so target_pos == idx!
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[32, 32])),
                    operand_ids: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("tuple"),
                    shape: Some(ShapeProto {
                        element_type: PrimitiveType::Tuple as i32,
                        tuple_shapes: vec![f32_shape(&[32, 32])],
                        ..ShapeProto::default()
                    }),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[32, 32])),
                    operand_ids: Vec::new(),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = msa_edge.run(&mut msa_edge_mod)?;
    let _ = MiddleEndCostModelEvaluator::new(
        TpuGeneration::V5e,
        EmitterLearnedCostModelOptionsProto::default(),
    )
    .evaluate_module(&msa_edge_mod);

    // Empty instructions computation in HeapSimulator
    let mut empty_comp_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 99,
            instructions: Vec::new(),
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = GlobalDecreasingSizeBestFitHeapSimulator::default().run(&mut empty_comp_mod);

    // 2-gap best-fit slack test: create large/medium/small overlapping & sequential VMEM buffers so 2 distinct free gaps appear!
    let vmem_lay = || {
        Some(Box::new(LayoutProto {
            minor_to_major: vec![0],
            memory_space: 1,
            ..LayoutProto::default()
        }))
    };
    let vmem_vec = |n: i64| ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: vec![n],
        layout: vmem_lay(),
        ..ShapeProto::default()
    };
    // Sizes sorted decreasing:
    // b_big1 (step 1..2, 1024B) -> offset 0..1024
    // b_big2 (step 1..5, 768B)  -> offset 1024..1792
    // b_big3 (step 1..2, 512B)  -> offset 1792..2304
    // b_big4 (step 1..5, 512B)  -> offset 2304..2816
    // Now at step 3..4, b_big2 [1024..1792] and b_big4 [2304..2816] are STILL LIVE, leaving TWO gaps:
    // Gap 1: [0..1024] (1024B), Gap 2: [1792..2304] (512B)!
    // Candidate b_small1 (step 3..4, 512B): checks Gap 1 (slack=512) -> best=Some(512), then Gap 2 (slack=0 < 512 -> tighter!)!
    // Candidate b_small2 (step 3..4, 256B): Gap 2 is now full, Gap 1 [0..1024] has slack=768, and if another gap [2816..] has larger slack -> tests slack < best_slack false too!
    let mut gap_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 9,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("big1"),
                    opcode: String::from("iota"),
                    shape: Some(vmem_vec(256)),
                    ..HloInstructionProto::default()
                }, // 1024B, dies step 2
                HloInstructionProto {
                    id: 3,
                    name: String::from("big2"),
                    opcode: String::from("iota"),
                    shape: Some(vmem_vec(192)),
                    ..HloInstructionProto::default()
                }, // 768B, dies step 8
                HloInstructionProto {
                    id: 4,
                    name: String::from("big3"),
                    opcode: String::from("iota"),
                    shape: Some(vmem_vec(128)),
                    ..HloInstructionProto::default()
                }, // 512B, dies step 3
                HloInstructionProto {
                    id: 5,
                    name: String::from("big4"),
                    opcode: String::from("iota"),
                    shape: Some(vmem_vec(128)),
                    ..HloInstructionProto::default()
                }, // 512B, dies step 8
                HloInstructionProto {
                    id: 6,
                    name: String::from("use13"),
                    opcode: String::from("add"),
                    shape: Some(vmem_vec(64)),
                    operand_ids: vec![2, 4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    name: String::from("small_tight"),
                    opcode: String::from("iota"),
                    shape: Some(vmem_vec(128)),
                    ..HloInstructionProto::default()
                }, // 512B -> picks Gap 2!
                HloInstructionProto {
                    id: 8,
                    name: String::from("small_wide"),
                    opcode: String::from("iota"),
                    shape: Some(vmem_vec(64)),
                    ..HloInstructionProto::default()
                }, // 256B -> compares remaining gaps!
                HloInstructionProto {
                    id: 9,
                    name: String::from("root"),
                    opcode: String::from("tuple"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![3, 5, 6, 7, 8],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    // Add one more long-lived block at high offset with a wider middle gap so slack < best_slack is ALSO false!
    if let Some(c) = gap_mod.computations.first_mut() {
        c.instructions.insert(
            5,
            HloInstructionProto {
                id: 50,
                name: String::from("big5_dead"),
                opcode: String::from("iota"),
                shape: Some(vmem_vec(384)), // 1536B -> dies early, creating a wider gap than 1024B!
                ..HloInstructionProto::default()
            },
        );
        c.instructions.insert(
            6,
            HloInstructionProto {
                id: 51,
                name: String::from("big6_live"),
                opcode: String::from("iota"),
                shape: Some(vmem_vec(128)),
                ..HloInstructionProto::default()
            },
        );
        if let Some(r) = c.instructions.last_mut() {
            r.operand_ids.push(51);
        }
    }
    let _ = GlobalDecreasingSizeBestFitHeapSimulator::default().run(&mut gap_mod);

    // --- C. layout_and_fusion.rs branch closure ---
    // 1. shape=None, dot with 1D/F32/aligned/missing-shape operands, negative minor_to_major error, batched 3D MxuTilingPass
    let mut lay_edge = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("after-all"),
                    shape: None,
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[16])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[8, 128])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[16])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![3, 3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 8, 8])),
                    operand_ids: vec![3, 3],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_batch_dimensions: vec![0],
                        rhs_batch_dimensions: vec![0],
                        lhs_contracting_dimensions: vec![2],
                        rhs_contracting_dimensions: vec![1],
                    }),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = TpuLayoutAssignmentPass::new(true, true).run(&mut lay_edge)?;
    let _ = MxuTilingPass::new(TpuGeneration::V4Lite).run(&mut lay_edge);

    let mut neg_m2m = HloModuleProto {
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
                        minor_to_major: vec![-1, 0],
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
            .run(&mut neg_m2m)
            .is_err()
    );

    // 2. ProducerConsumerFusion: root_id=0, duplicate operand [2, 2], already-absorbed producer
    let mut pcf_edge = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 0,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[8, 8])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![2, 1],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = TpuProducerConsumerFusionPass::new(1024 * 1024, 32).run(&mut pcf_edge);

    // 3. MultiOutputFusion: paired j, non-fusable op, direct & transitive dependency, disjoint inputs, budget exceeded, downstream remap
    let mut mof_edge = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 10,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[8, 8])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[8, 8])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![3, 1],
                    ..HloInstructionProto::default()
                }, // non-fusable + mid dep!
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![4, 1],
                    ..HloInstructionProto::default()
                }, // depends transitively via 4!
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                }, // disjoint input!
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("exponential"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                }, // pairs with 3!
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("log"),
                    shape: Some(f32_shape(&[8, 8])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                }, // pairs with 6 (hits paired.contains(&7)!)
                HloInstructionProto {
                    id: 9,
                    opcode: String::from("sqrt"),
                    shape: Some(f32_shape(&[1024, 1024])),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                }, // uses remapped 3 + over budget!
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("rsqrt"),
                    shape: Some(f32_shape(&[1024, 1024])),
                    operand_ids: vec![7],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        MultiOutputFusionPass::new(64 * 1024)
            .run(&mut mof_edge)
            .multi_output_fusions,
        2
    );

    // 4. HloRematerializationPass: early break once peak drops <= limit!
    let mut remat_break = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 5,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[256, 256])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![3, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[256, 256])),
                    operand_ids: vec![4, 2],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    // Peak before is 4 * 256KB = 1048576; set limit to 1048576 - 256 so 1 remat drops below or meets limit on next step!
    let _ = HloRematerializationPass::new(786_432).run(&mut remat_break);
    Ok(())
}
