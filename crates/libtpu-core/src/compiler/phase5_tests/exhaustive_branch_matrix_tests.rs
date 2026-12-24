//! Exhaustive Phase 5 edge-case and defensive guard matrix.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase5_exhaustive_edge_cases_and_branch_matrix() -> LibTpuResult<()> {
    // 1. Empty HloModuleProto handling across all passes
    let mut empty_mod = HloModuleProto::default();
    assert_eq!(
        TpuProducerConsumerFusionPass::for_generation(TpuGeneration::V2)
            .run(&mut empty_mod)
            .fused_producers,
        0
    );
    assert_eq!(
        TpuProducerConsumerFusionPass::for_generation(TpuGeneration::V4)
            .run(&mut empty_mod)
            .fused_producers,
        0
    );
    assert_eq!(
        TpuProducerConsumerFusionPass::for_generation(TpuGeneration::V7x)
            .run(&mut empty_mod)
            .fused_producers,
        0
    );
    assert_eq!(
        MultiOutputFusionPass::default()
            .run(&mut empty_mod)
            .multi_output_fusions,
        0
    );
    assert_eq!(
        HloRematerializationPass::new(1024)
            .run(&mut empty_mod)
            .rematerialized_count,
        0
    );
    assert_eq!(
        GlobalDecreasingSizeBestFitHeapSimulator::default()
            .run(&mut empty_mod)
            .buffer_assignment
            .logical_buffers
            .len(),
        0
    );
    assert_eq!(HloDcePass.run(&mut empty_mod), 0);

    // 2. Shardy: overlapping vs non-overlapping sub-axes, multi-axis open dim merge, unreduced propagation through elementwise,
    //    dangling operand IDs, OpSharding factor without exact size match, single-partition GSPMD, root collective_permute
    let mesh2 = ShardyMeshProto {
        name: String::from("m"),
        axes: vec![ShardyMeshAxisProto {
            name: String::from("a"),
            size: 8,
        }],
        device_ids: (0..8).collect(),
    };
    let sdy_sub1 = ShardyTensorShardingProto {
        mesh_name: String::from("m"),
        dim_shardings: vec![ShardyDimensionShardingProto {
            axes: vec![ShardyAxisRefProto {
                name: String::from("a"),
                sub_axis_info: Some(ShardySubAxisInfoProto {
                    pre_size: 1,
                    size: 2,
                }),
            }],
            is_closed: false,
            priority: 0,
        }],
        replicated_axes: Vec::new(),
        unreduced_axes: vec![ShardyAxisRefProto {
            name: String::from("a"),
            sub_axis_info: None,
        }],
    };
    let sdy_sub2 = ShardyTensorShardingProto {
        mesh_name: String::from("m"),
        dim_shardings: vec![ShardyDimensionShardingProto {
            axes: vec![ShardyAxisRefProto {
                name: String::from("a"),
                sub_axis_info: Some(ShardySubAxisInfoProto {
                    pre_size: 2,
                    size: 2,
                }),
            }],
            is_closed: false,
            priority: 0,
        }],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let mut halo_root_fa = sdy_front_attrs(&sdy_sub2);
    halo_root_fa
        .map
        .insert(String::from(SPMD_HALO_SHIFT_ATTR_KEY), String::from("1"));

    let mut sdy_edge_mod = HloModuleProto {
        entry_computation_id: 999, // fallback to first computation
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 999, // fallback to last instruction
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[16])),
                    frontend_attributes: Some(sdy_front_attrs(&sdy_sub1)),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[16])),
                    sharding: Some(OpShardingProto {
                        r#type: 3,
                        tile_assignment_dimensions: vec![2], // != 8 -> fallback to first mesh axis
                        tile_assignment_devices: vec![0, 1],
                        ..OpShardingProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[16])),
                    operand_ids: vec![1, 2, 777], // 777 tests missing operand ID continue
                    frontend_attributes: Some(halo_root_fa),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = ShardyPropagationPass::new(mesh2.clone()).run(&mut sdy_edge_mod)?;
    let _ = GspmdPartitionerPass::new(mesh2.clone(), 1).run(&mut sdy_edge_mod)?;
    let g_rep = GspmdPartitionerPass::new(mesh2, 8).run(&mut sdy_edge_mod)?;
    assert!(g_rep.collective_permute_count >= 1);

    // Sub-axis size <= 0 error branch
    let zero_sub = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![ShardyDimensionShardingProto {
            axes: vec![ShardyAxisRefProto {
                name: String::from("data"),
                sub_axis_info: Some(ShardySubAxisInfoProto {
                    pre_size: 1,
                    size: 0,
                }),
            }],
            is_closed: false,
            priority: 0,
        }],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let mut zero_sub_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![HloInstructionProto {
                id: 1,
                opcode: String::from("parameter"),
                shape: Some(f32_shape(&[4])),
                frontend_attributes: Some(sdy_front_attrs(&zero_sub)),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(
        ShardyPropagationPass::with_linear_mesh(4)
            .run(&mut zero_sub_mod)
            .is_err()
    );

    // Batched dot forward propagation in Shardy
    let batch_dot_sdy = ShardyTensorShardingProto {
        mesh_name: String::from("mesh"),
        dim_shardings: vec![
            ShardyDimensionShardingProto {
                axes: vec![ShardyAxisRefProto {
                    name: String::from("data"),
                    sub_axis_info: None,
                }],
                is_closed: false,
                priority: 0,
            },
            ShardyDimensionShardingProto::default(),
            ShardyDimensionShardingProto::default(),
        ],
        replicated_axes: Vec::new(),
        unreduced_axes: Vec::new(),
    };
    let mut bdot_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 8, 8])),
                    frontend_attributes: Some(sdy_front_attrs(&batch_dot_sdy)),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 8, 8])),
                    frontend_attributes: Some(sdy_front_attrs(&batch_dot_sdy)),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[4, 8, 8])),
                    operand_ids: vec![1, 2],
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
    assert!(
        ShardyPropagationPass::with_linear_mesh(4)
            .run(&mut bdot_mod)
            .is_ok()
    );

    // 3. Legalize & Simplify remaining branches:
    //    - DotDecomposer output reshape when rank-4 non-contracting dims > 1, canonical dot without dnums, rhs invalid dnum
    //    - ConvolutionLegalizer without convolution_dimension_numbers (calls default_conv_dnums!) and without window
    //    - AlgebraicSimplifier: log(exp(x)), 0*x, x*0, non-const literal, identity reshape, dot_rewrite=false, unknown op
    //    - ConstantFolding: unknown unary/binary opcodes
    //    - TupleSimplifier: tuple(gte(t, 0), gte(t, 1)) -> t
    //    - LICM: self-recursive body skip, body without invariant candidates, body without parameter
    //    - CSE with s32 literal + DCE with custom-call side effect & control_predecessor_ids
    //    - AsyncCollectiveFusionPass over all 6 collective opcodes + diverse element types (Pred, BF16, F64, C128, Tuple)
    let mut dot4_out_reshape = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 4,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 3, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 5, 6])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("dot"),
                    shape: Some(ShapeProto {
                        element_type: 0,
                        dimensions: vec![4, 4],
                        ..ShapeProto::default()
                    }),
                    operand_ids: vec![1, 2],
                    dot_dimension_numbers: None,
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 3, 5, 6])),
                    operand_ids: vec![1, 2],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_batch_dimensions: Vec::new(),
                        rhs_batch_dimensions: Vec::new(),
                        lhs_contracting_dimensions: vec![2],
                        rhs_contracting_dimensions: vec![0],
                    }),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let d4_rep = DotDecomposerPass.run(&mut dot4_out_reshape)?;
    assert!(d4_rep.decomposed_dots >= 1);

    // Canonical dot with None dot_dimension_numbers + RHS out-of-bounds error
    let mut canon_none_dnums = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1, 1],
                    dot_dimension_numbers: None,
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        DotDecomposerPass
            .run(&mut canon_none_dnums)?
            .decomposed_dots,
        0
    );
    if let Some(c) = canon_none_dnums.computations.first_mut()
        && let Some(d) = c.instructions.get_mut(1)
    {
        d.dot_dimension_numbers = Some(DotDimensionNumbers {
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![7],
            lhs_batch_dimensions: Vec::new(),
            rhs_batch_dimensions: Vec::new(),
        });
    }
    assert!(DotDecomposerPass.run(&mut canon_none_dnums).is_err());

    // Convolution without dnums & without window
    let mut simple_conv = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[1, 4, 4, 2])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 2, 2, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("convolution"),
                    shape: None,
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        ConvolutionLegalizerPass::new(1)
            .run(&mut simple_conv)?
            .legalized_convolutions,
        1
    );

    // AlgebraicSimplifier, ConstantFolding unknown ops, TransposeFolding on RHS of dot, TupleSimplifier repack
    let tup2 = ShapeProto {
        element_type: PrimitiveType::Tuple as i32,
        tuple_shapes: vec![
            ShapeProto {
                element_type: PrimitiveType::Pred as i32,
                dimensions: vec![4],
                ..ShapeProto::default()
            },
            ShapeProto {
                element_type: PrimitiveType::C128 as i32,
                dimensions: vec![2],
                ..ShapeProto::default()
            },
        ],
        ..ShapeProto::default()
    };
    let mut misc_simp = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 17,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[4, 4])),
                    literal: None,
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[4, 4])),
                    literal: Some(LiteralProto::default()),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[4, 4])),
                    literal: Some(LiteralProto {
                        f32s: vec![0.0; 16],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("multiply"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![4, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("multiply"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1, 4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("multiply"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("subtract"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 9,
                    opcode: String::from("divide"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("exponential"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 11,
                    opcode: String::from("log"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![10],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 12,
                    opcode: String::from("reshape"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![11],
                    ..HloInstructionProto::default()
                },
                // Transpose on RHS of dot
                HloInstructionProto {
                    id: 13,
                    opcode: String::from("transpose"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1],
                    dimensions: vec![1, 0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 14,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![1, 13],
                    ..HloInstructionProto::default()
                },
                // Tuple repack: tuple(gte(p_tup, 0), gte(p_tup, 1)) -> p_tup
                HloInstructionProto {
                    id: 15,
                    opcode: String::from("parameter"),
                    parameter_number: 1,
                    shape: Some(tup2.clone()),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 16,
                    opcode: String::from("get-tuple-element"),
                    shape: tup2.tuple_shapes.first().cloned(),
                    operand_ids: vec![15],
                    tuple_index: 0,
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 160,
                    opcode: String::from("get-tuple-element"),
                    shape: tup2.tuple_shapes.get(1).cloned(),
                    operand_ids: vec![15],
                    tuple_index: 1,
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 17,
                    opcode: String::from("tuple"),
                    shape: Some(tup2),
                    operand_ids: vec![16, 160],
                    ..HloInstructionProto::default()
                },
                // ConstantFolding unsupported unary/binary opcodes
                HloInstructionProto {
                    id: 18,
                    opcode: String::from("sine"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 19,
                    opcode: String::from("atan2"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![4, 4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 20,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[2])),
                    literal: Some(LiteralProto {
                        s32s: vec![10, 20],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 21,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[2])),
                    literal: Some(LiteralProto {
                        s32s: vec![10, 20],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 22,
                    opcode: String::from("divide"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![20, 21],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 23,
                    opcode: String::from("custom-call"),
                    custom_call_has_side_effect: true,
                    control_predecessor_ids: vec![14],
                    shape: Some(f32_shape(&[4, 4])),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = ConstantFoldingPass.run(&mut misc_simp);
    let _ = AlgebraicSimplifierPass::new(AlgebraicSimplifierOptionsProto {
        run_to_fixed_point: Some(true),
        enable_dot_to_multiply_rewrite: Some(false),
        ..AlgebraicSimplifierOptionsProto::default()
    })
    .run(&mut misc_simp);
    assert!(TransposeFoldingPass.run(&mut misc_simp) >= 1);
    assert!(TupleSimplifierPass.run(&mut misc_simp) >= 1);
    assert!(HloCsePass.run(&mut misc_simp) >= 1);
    let _ = HloDcePass.run(&mut misc_simp);

    // ReshapeMoverPass where reshape is root and where operand shapes mismatch
    let mut rm_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 5,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 3])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[3, 2])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("reshape"),
                    shape: Some(f32_shape(&[6])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("reshape"),
                    shape: Some(f32_shape(&[6])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[6])),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[6])),
                    operand_ids: vec![3, 4],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(ReshapeMoverPass.run(&mut rm_mod), 1);

    // BroadcastSimplifier with empty dimensions identity + missing operand
    let mut bc_edge = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("broadcast"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: Vec::new(),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("broadcast"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![1],
                    dimensions: Vec::new(),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("broadcast"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![999],
                    dimensions: Vec::new(),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(BroadcastSimplifierPass.run(&mut bc_edge), 1);

    // LICM edge cases: self-call body, body without parameter, body with 0 hoistable candidates
    let mut licm_edge = HloModuleProto {
        computations: vec![
            HloComputationProto {
                id: 1,
                root_id: 2,
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[2])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("while"),
                        operand_ids: vec![1],
                        called_computation_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("while"),
                        operand_ids: vec![1],
                        called_computation_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            HloComputationProto {
                id: 2,
                root_id: 10,
                instructions: vec![HloInstructionProto {
                    id: 10,
                    opcode: String::from("constant"),
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            },
        ],
        ..HloModuleProto::default()
    };
    assert_eq!(WhileLoopInvariantCodeMotionPass.run(&mut licm_edge), 0);

    // AsyncCollectiveFusionPass over all 6 collective opcodes + diverse element types & tuple shape
    let mut all_colls = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 7,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(ShapeProto {
                        element_type: PrimitiveType::U8 as i32,
                        dimensions: vec![8],
                        ..ShapeProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("all-gather"),
                    shape: Some(ShapeProto {
                        element_type: PrimitiveType::Bf16 as i32,
                        dimensions: vec![8],
                        ..ShapeProto::default()
                    }),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("reduce-scatter"),
                    shape: Some(ShapeProto {
                        element_type: PrimitiveType::F64 as i32,
                        dimensions: vec![8],
                        ..ShapeProto::default()
                    }),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("all-to-all"),
                    shape: Some(ShapeProto {
                        element_type: PrimitiveType::C128 as i32,
                        dimensions: vec![8],
                        ..ShapeProto::default()
                    }),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("collective-permute"),
                    shape: Some(ShapeProto {
                        element_type: PrimitiveType::Tuple as i32,
                        tuple_shapes: vec![f32_shape(&[4])],
                        ..ShapeProto::default()
                    }),
                    operand_ids: vec![4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("ragged-all-to-all"),
                    shape: Some(f32_shape(&[8])),
                    operand_ids: vec![5],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("all-reduce"),
                    shape: Some(f32_shape(&[8])),
                    operand_ids: vec![6],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        AsyncCollectiveFusionPass::default()
            .run(&mut all_colls)
            .converted_pairs,
        6
    );

    // 4. Layout & Fusion edge cases:
    //    - minor_to_major length mismatch error
    //    - tuple ShapeProto & rank-1 ShapeProto in assign_shape_tpu_layout & shape_bytes_256_aligned
    //    - kLoop producer-consumer fusion + chained root_remap + VREG budget rejection
    //    - MultiOutputFusion where sibling is root
    let mut bad_len_lay = HloModuleProto {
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
                        minor_to_major: vec![0],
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
            .run(&mut bad_len_lay)
            .is_err()
    );

    let mut tup_and_1d = ShapeProto {
        element_type: PrimitiveType::Tuple as i32,
        tuple_shapes: vec![f32_shape(&[128]), f32_shape(&[])],
        ..ShapeProto::default()
    };
    assign_shape_tpu_layout(&mut tup_and_1d, None);
    assert!(shape_bytes_256_aligned(&tup_and_1d) >= 512);

    // kLoop fusion + chained fusion + VREG rejection (huge VMEM budget, 0 VREG budget)
    let mut kloop_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 4,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[16, 16])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![3, 1],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(
        TpuProducerConsumerFusionPass::new(1024 * 1024, 0)
            .run(&mut kloop_mod)
            .rejected_for_budget
            >= 1
    );
    let kl_rep = TpuProducerConsumerFusionPass::new(1024 * 1024, 32).run(&mut kloop_mod);
    assert!(kl_rep.created_fusion_computations >= 1);

    // MultiOutputFusion where sibling B is root + transitive mid dependency check
    let mut mof_root = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[16, 16])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        MultiOutputFusionPass::default()
            .run(&mut mof_root)
            .multi_output_fusions,
        1
    );

    // 5. MSA & HeapSimulator remaining branches:
    //    - V7x capacities, non-strict prefetch override skip, AssignLast & AssignValue &AssignFirst(false) sort overrides
    //    -BeforeInstruction prefetch option, loop_optimizer_options.enabled = Some(false)
    //    - instruction_regex in position matcher & operand filter, size_gte/size_lte false branches
    //    - SMEM non-constant temp buffer (color=2), HloScheduleProto sequence in HeapSimulator, best-fit middle gap, non-matching buffer_donor
    let mut v7x_msa = MemorySpaceAssignmentPass::for_generation(TpuGeneration::V7x, 0);
    assert_eq!(
        v7x_msa.hardware_scratchpad_capacities().0,
        128 * 1024 * 1024
    );
    v7x_msa.loop_optimizer_options.enabled = Some(false);
    v7x_msa.preferred_prefetch_overrides = PreferredPrefetchOverridesProto {
        fail_on_unsatisfied_override: Some(false),
        overrides: vec![PreferredPrefetchOverrideProto {
            hlo_operand_filter: Some(MsaHloOperandFilterProto {
                instruction_regex: Some(String::from("dot")),
                operand_number: Some(99), // out of bounds -> false branch!
                ..MsaHloOperandFilterProto::default()
            }),
            override_options: None,
            fail_on_unsatisfied_override: Some(false),
        }],
    };
    v7x_msa.sort_order_overrides = MsaSortOrderOverridesProto {
        overrides: vec![
            MsaSortOrderOverrideProto {
                hlo_position_matcher: Some(MsaHloPositionMatcherProto {
                    instruction_regex: Some(String::from("negate")),
                    size_gte: Some(999_999_999), // triggers min_ok = false
                    ..MsaHloPositionMatcherProto::default()
                }),
                override_options: Some(MsaSortOrderOverrideOptionsProto {
                    options: Some(msa_sort_order_override_options::Options::AssignLast(true)),
                }),
                apply_to_cross_program_prefetches: None,
            },
            MsaSortOrderOverrideProto {
                hlo_position_matcher: Some(MsaHloPositionMatcherProto {
                    instruction_regex: Some(String::from("negate")),
                    size_lte: Some(1), // triggers max_ok = false
                    ..MsaHloPositionMatcherProto::default()
                }),
                override_options: Some(MsaSortOrderOverrideOptionsProto {
                    options: Some(msa_sort_order_override_options::Options::AssignLast(false)),
                }),
                apply_to_cross_program_prefetches: None,
            },
            MsaSortOrderOverrideProto {
                hlo_position_matcher: Some(MsaHloPositionMatcherProto {
                    instruction_regex: Some(String::from("negate")),
                    ..MsaHloPositionMatcherProto::default()
                }),
                override_options: Some(MsaSortOrderOverrideOptionsProto {
                    options: Some(msa_sort_order_override_options::Options::AssignLast(true)),
                }),
                apply_to_cross_program_prefetches: None,
            },
            MsaSortOrderOverrideProto {
                hlo_position_matcher: Some(MsaHloPositionMatcherProto {
                    instruction_regex: Some(String::from("abs")),
                    ..MsaHloPositionMatcherProto::default()
                }),
                override_options: Some(MsaSortOrderOverrideOptionsProto {
                    options: Some(msa_sort_order_override_options::Options::AssignValue(42)),
                }),
                apply_to_cross_program_prefetches: None,
            },
            MsaSortOrderOverrideProto {
                hlo_position_matcher: Some(MsaHloPositionMatcherProto {
                    instruction_regex: Some(String::from("tanh")),
                    ..MsaHloPositionMatcherProto::default()
                }),
                override_options: Some(MsaSortOrderOverrideOptionsProto {
                    options: Some(msa_sort_order_override_options::Options::AssignFirst(false)),
                }),
                apply_to_cross_program_prefetches: None,
            },
        ],
    };
    v7x_msa.tensor_overrides = MsaTensorOverridesProto {
        overrides: vec![MsaTensorOverrideProto {
            hlo_position_matcher: None,
            hlo_operand_filter: Some(MsaHloOperandFilterProto {
                instruction_regex: Some(String::from("tanh")),
                ..MsaHloOperandFilterProto::default()
            }),
            action: None,
        }],
    };

    let mut v7_mod = HloModuleProto {
        entry_computation_id: 1,
        buffer_donor: Some(HloBufferDonorProto {
            entries: vec![HloBufferDonorEntryProto {
                parameter_number: 99, // non-matching donor -> exercises None return!
                parameter_shape_index: Vec::new(),
            }],
        }),
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 5,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    parameter_number: 0,
                    shape: Some(f32_shape(&[4096, 4096])),
                    ..HloInstructionProto::default()
                },
                // Huge intermediate > vmem_free/2 -> placed in HBM!
                HloInstructionProto {
                    id: 2,
                    name: String::from("big_hbm_neg"),
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[4096, 4096])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("abs_sm"),
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("tanh_sm"),
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    name: String::from("root_dot"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![3, 4],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = v7x_msa.run(&mut v7_mod)?;

    // Also test BeforeInstruction prefetch option + SMEM colored non-const instruction in HeapSimulator & CostModel
    v7x_msa.preferred_prefetch_overrides = PreferredPrefetchOverridesProto {
        fail_on_unsatisfied_override: Some(false),
        overrides: vec![PreferredPrefetchOverrideProto {
            hlo_operand_filter: None,
            override_options: Some(PreferredPrefetchOverrideOptionsProto {
                options: Some(
                    preferred_prefetch_override_options::Options::BeforeInstruction(
                        MsaHloPositionMatcherProto {
                            instruction_name_regex: Some(String::from("root_dot")),
                            ..MsaHloPositionMatcherProto::default()
                        },
                    ),
                ),
                strict_timing: None,
            }),
            fail_on_unsatisfied_override: None,
        }],
    };
    let _ = v7x_msa.run(&mut v7_mod)?;

    // Schedule + SMEM scratch + best-fit middle gap in HeapSimulator
    let smem_shape = ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: vec![16],
        layout: Some(Box::new(LayoutProto {
            minor_to_major: vec![0],
            memory_space: 2,
            ..LayoutProto::default()
        })),
        ..ShapeProto::default()
    };
    if let Some(c) = v7_mod.computations.first_mut() {
        c.instructions.insert(
            1,
            HloInstructionProto {
                id: 90,
                name: String::from("smem_iota"),
                opcode: String::from("iota"),
                shape: Some(smem_shape),
                ..HloInstructionProto::default()
            },
        );
    }
    let _ = LatencyHidingSchedulerPass.run(&mut v7_mod);
    let hs = GlobalDecreasingSizeBestFitHeapSimulator::new(1024).run(&mut v7_mod);
    assert_ne!(hs.buffer_assignment.buffer_allocations.len(), 0);
    let cost = MiddleEndCostModelEvaluator::new(
        TpuGeneration::V7x,
        EmitterLearnedCostModelOptionsProto::default(),
    )
    .evaluate_module(&v7_mod);
    assert!(cost.smem_bytes_accessed > 0);

    Ok(())
}
