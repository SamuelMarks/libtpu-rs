//! Unit tests for algebraic/const simplifiers, LICM, CSE, DCE, and async latency hiding.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn test_simplifiers_licm_cse_dce_and_async_collective_latency_scheduler() {
    // 1. ConstantFoldingPass (f32 unary/binary + s32 binary)
    let s32_shape = ShapeProto {
        element_type: PrimitiveType::S32 as i32,
        dimensions: vec![2],
        is_dynamic_dimension: vec![false],
        ..ShapeProto::default()
    };
    let mut cf_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 19,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[2])),
                    literal: Some(LiteralProto {
                        f32s: vec![4.0, 9.0],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[2])),
                    literal: Some(LiteralProto {
                        f32s: vec![2.0, 3.0],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("sqrt"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("exponential"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![5],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("log"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![6],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![7],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 9,
                    opcode: String::from("floor"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![7],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("ceil"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![8],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 11,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 12,
                    opcode: String::from("subtract"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![11, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 13,
                    opcode: String::from("multiply"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![12, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 14,
                    opcode: String::from("divide"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![13, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 15,
                    opcode: String::from("maximum"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![14, 9],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 16,
                    opcode: String::from("minimum"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![15, 10],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 17,
                    opcode: String::from("constant"),
                    shape: Some(s32_shape.clone()),
                    literal: Some(LiteralProto {
                        s32s: vec![5, 7],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 18,
                    opcode: String::from("constant"),
                    shape: Some(s32_shape.clone()),
                    literal: Some(LiteralProto {
                        s32s: vec![2, 3],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 19,
                    opcode: String::from("add"),
                    shape: Some(s32_shape.clone()),
                    operand_ids: vec![17, 18],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 20,
                    opcode: String::from("subtract"),
                    shape: Some(s32_shape.clone()),
                    operand_ids: vec![19, 18],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 21,
                    opcode: String::from("multiply"),
                    shape: Some(s32_shape.clone()),
                    operand_ids: vec![20, 18],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 22,
                    opcode: String::from("maximum"),
                    shape: Some(s32_shape.clone()),
                    operand_ids: vec![21, 17],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 23,
                    opcode: String::from("minimum"),
                    shape: Some(s32_shape),
                    operand_ids: vec![22, 18],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(ConstantFoldingPass.run(&mut cf_mod), 19);

    // 2. AlgebraicSimplifierPass (identities, zero/one rules, inverse cancellation, 1-elem dot, reshape)
    let mut alg_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 18,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[4])),
                    literal: Some(LiteralProto {
                        f32s: vec![0.0; 4],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[4])),
                    literal: Some(LiteralProto {
                        s32s: vec![1; 4],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![2, 4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("subtract"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![5, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("multiply"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![6, 3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("multiply"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![3, 7],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 9,
                    opcode: String::from("divide"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![8, 3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![9],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 11,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![10],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 12,
                    opcode: String::from("log"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![11],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 13,
                    opcode: String::from("exponential"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![12],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 14,
                    opcode: String::from("slice"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![13],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 15,
                    opcode: String::from("reshape"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![14],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 16,
                    opcode: String::from("reshape"),
                    shape: Some(f32_shape(&[1, 4])),
                    operand_ids: vec![15],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 17,
                    opcode: String::from("subtract"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 18,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[1, 1])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 19,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[1, 1])),
                    operand_ids: vec![18, 18],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let alg_opts = AlgebraicSimplifierOptionsProto {
        run_to_fixed_point: Some(false),
        enable_dot_to_multiply_rewrite: Some(true),
        ..AlgebraicSimplifierOptionsProto::default()
    };
    assert!(AlgebraicSimplifierPass::new(alg_opts).run(&mut alg_mod) >= 8);

    // 3. BroadcastSimplifierPass + ReshapeMoverPass + TransposeFoldingPass + TupleSimplifierPass
    let mut graph_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 14,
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
                    shape: Some(f32_shape(&[2, 4])),
                    operand_ids: vec![1],
                    dimensions: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("broadcast"),
                    shape: Some(f32_shape(&[3, 2, 4])),
                    operand_ids: vec![2],
                    dimensions: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("broadcast"),
                    shape: Some(f32_shape(&[3, 2, 4])),
                    operand_ids: vec![3],
                    dimensions: vec![0, 1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("reshape"),
                    shape: Some(f32_shape(&[6, 4])),
                    operand_ids: vec![4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("reshape"),
                    shape: Some(f32_shape(&[6, 4])),
                    operand_ids: vec![4],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[6, 4])),
                    operand_ids: vec![5, 6],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("transpose"),
                    shape: Some(f32_shape(&[4, 6])),
                    operand_ids: vec![7],
                    dimensions: vec![1, 0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 9,
                    opcode: String::from("transpose"),
                    shape: Some(f32_shape(&[6, 4])),
                    operand_ids: vec![8],
                    dimensions: vec![1, 0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("transpose"),
                    shape: Some(f32_shape(&[4, 6])),
                    operand_ids: vec![9],
                    dimensions: vec![1, 0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 11,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![10, 9],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 12,
                    opcode: String::from("tuple"),
                    shape: Some(ShapeProto {
                        element_type: PrimitiveType::Tuple as i32,
                        tuple_shapes: vec![f32_shape(&[4, 4]), f32_shape(&[6, 4])],
                        ..ShapeProto::default()
                    }),
                    operand_ids: vec![11, 9],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 13,
                    opcode: String::from("get-tuple-element"),
                    shape: Some(f32_shape(&[4, 4])),
                    operand_ids: vec![12],
                    tuple_index: 0,
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 14,
                    opcode: String::from("get-tuple-element"),
                    shape: Some(f32_shape(&[6, 4])),
                    operand_ids: vec![12],
                    tuple_index: 1,
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(BroadcastSimplifierPass.run(&mut graph_mod), 2);
    assert_eq!(ReshapeMoverPass.run(&mut graph_mod), 1);
    assert!(TransposeFoldingPass.run(&mut graph_mod) >= 2);
    assert_eq!(TupleSimplifierPass.run(&mut graph_mod), 2);

    // 4. WhileLoopInvariantCodeMotionPass + HloCsePass + HloDcePass
    let tup_shape = ShapeProto {
        element_type: PrimitiveType::Tuple as i32,
        tuple_shapes: vec![f32_shape(&[4]), f32_shape(&[4])],
        ..ShapeProto::default()
    };
    let mut licm_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![
            HloComputationProto {
                id: 1,
                root_id: 4,
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[4])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("tuple"),
                        shape: Some(tup_shape.clone()),
                        operand_ids: vec![1, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("abs"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 30,
                        opcode: String::from("abs"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("while"),
                        shape: Some(tup_shape.clone()),
                        operand_ids: vec![2],
                        called_computation_ids: vec![2, 3],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            // Body computation: slot 1 is passed unchanged -> invariant!
            HloComputationProto {
                id: 2,
                root_id: 16,
                instructions: vec![
                    HloInstructionProto {
                        id: 10,
                        opcode: String::from("parameter"),
                        shape: Some(tup_shape.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 11,
                        opcode: String::from("get-tuple-element"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![10],
                        tuple_index: 0,
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 12,
                        opcode: String::from("get-tuple-element"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![10],
                        tuple_index: 1,
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 13,
                        opcode: String::from("constant"),
                        shape: Some(f32_shape(&[4])),
                        literal: Some(LiteralProto {
                            f32s: vec![2.0; 4],
                            ..LiteralProto::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 14,
                        name: String::from("inv_mul"),
                        opcode: String::from("multiply"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![12, 13],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 15,
                        opcode: String::from("add"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![11, 14],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 16,
                        opcode: String::from("tuple"),
                        shape: Some(tup_shape.clone()),
                        operand_ids: vec![15, 12],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            HloComputationProto {
                id: 3,
                root_id: 20,
                instructions: vec![HloInstructionProto {
                    id: 20,
                    opcode: String::from("parameter"),
                    shape: Some(tup_shape),
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            },
            // Dead unreachable computation
            HloComputationProto {
                id: 99,
                root_id: 99,
                instructions: vec![HloInstructionProto {
                    id: 99,
                    opcode: String::from("constant"),
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            },
        ],
        ..HloModuleProto::default()
    };
    assert_eq!(WhileLoopInvariantCodeMotionPass.run(&mut licm_mod), 1);
    assert!(HloCsePass.run(&mut licm_mod) >= 1);
    assert!(HloDcePass.run(&mut licm_mod) >= 2);
    assert_eq!(licm_mod.computations.len(), 3);

    // 5. AsyncCollectiveFusionPass + LatencyHidingSchedulerPass
    let mut async_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 6,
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
                    name: String::from("ar0"),
                    opcode: String::from("all-reduce"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("ar1"),
                    opcode: String::from("all-reduce"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    name: String::from("indep_dot"),
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![2, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    name: String::from("sum_end"),
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[64, 64])),
                    operand_ids: vec![3, 5],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let ac_rep = AsyncCollectiveFusionPass::new(1024 * 1024).run(&mut async_mod);
    assert_eq!(ac_rep.converted_pairs, 2);
    let lhs_rep = LatencyHidingSchedulerPass.run(&mut async_mod);
    assert!(lhs_rep.overlapped_compute_ops >= 1);
    assert!(lhs_rep.hidden_collective_bytes > 0);
}
