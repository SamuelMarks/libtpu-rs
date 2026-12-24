//! 100% branch-closure tests for `legalize_and_simplify`, multi-gap MSA, and MOF.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase5_legalize_simplify_and_gap_branch_closure() -> LibTpuResult<()> {
    // --- D. legalize_and_simplify.rs branch closure ---
    // 1. DotDecomposer: 1-operand dot, empty-dim output dot, non-canonical rank-2/rank-3 dnums
    let mut dot_edges = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 6,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 4, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("dot"),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[])),
                    operand_ids: vec![1, 1],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![0],
                        rhs_contracting_dimensions: vec![0],
                        lhs_batch_dimensions: Vec::new(),
                        rhs_batch_dimensions: Vec::new(),
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 4, 4])),
                    operand_ids: vec![2, 2],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_batch_dimensions: vec![1],
                        rhs_batch_dimensions: vec![0],
                        lhs_contracting_dimensions: vec![2],
                        rhs_contracting_dimensions: vec![1],
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 4, 4])),
                    operand_ids: vec![2, 2],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_batch_dimensions: vec![0],
                        rhs_batch_dimensions: vec![0],
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![1],
                    }),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = DotDecomposerPass.run(&mut dot_edges)?;

    // 2. ConvolutionLegalizer: base_dilation > 1 with 0 padding, invalid spatial dim -1, non-root conv
    let mut conv_edges = HloModuleProto {
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 4,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[1, 4, 2])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 2, 2])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("convolution"),
                    shape: Some(f32_shape(&[1, 4, 2])),
                    operand_ids: vec![1, 2],
                    convolution_dimension_numbers: Some(ConvolutionDimensionNumbers {
                        input_batch_dimension: 0,
                        input_feature_dimension: 2,
                        input_spatial_dimensions: vec![-1],
                        kernel_input_feature_dimension: 1,
                        kernel_output_feature_dimension: 2,
                        kernel_spatial_dimensions: vec![0],
                        output_batch_dimension: 0,
                        output_feature_dimension: 2,
                        output_spatial_dimensions: vec![1],
                    }),
                    window: Some(Window {
                        dimensions: vec![WindowDimension {
                            size: 2,
                            stride: 1,
                            padding_low: 0,
                            padding_high: 0,
                            window_dilation: 1,
                            base_dilation: 2,
                            window_reversal: false,
                        }],
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("negate"),
                    shape: Some(f32_shape(&[1, 4, 2])),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = ConvolutionLegalizerPass::new(1).run(&mut conv_edges)?;

    // 3. AlgebraicSimplifier, BroadcastSimplifier, ReshapeMover, TransposeFolding, TupleSimplifier, LICM, DCE, AsyncCollective, LatencyHiding
    let tup2_f32 = ShapeProto {
        element_type: PrimitiveType::Tuple as i32,
        tuple_shapes: vec![f32_shape(&[4]), f32_shape(&[4])],
        ..ShapeProto::default()
    };
    let mut simp_edges = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![
            HloComputationProto {
                id: 1,
                root_id: 25,
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[4, 4])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("add"),
                        shape: Some(f32_shape(&[4, 4])),
                        operand_ids: vec![1, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("subtract"),
                        shape: Some(f32_shape(&[4, 4])),
                        operand_ids: Vec::new(),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("reshape"),
                        shape: None,
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    // Broadcast with same shape & non-identity dims [1, 0], plus invalid inner dim 99
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("broadcast"),
                        shape: Some(f32_shape(&[4, 4])),
                        operand_ids: vec![1],
                        dimensions: vec![1, 0],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 6,
                        opcode: String::from("broadcast"),
                        shape: Some(f32_shape(&[4, 4])),
                        operand_ids: vec![1],
                        dimensions: vec![99],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 7,
                        opcode: String::from("broadcast"),
                        shape: Some(f32_shape(&[4, 4])),
                        operand_ids: vec![6],
                        dimensions: vec![0, 1],
                        ..HloInstructionProto::default()
                    },
                    // ReshapeMover with 0-operand negate
                    HloInstructionProto {
                        id: 8,
                        opcode: String::from("negate"),
                        operand_ids: Vec::new(),
                        ..HloInstructionProto::default()
                    },
                    // TransposeFolding: inner transpose with 0 operands, out-of-range dim, identity transpose with 0 operands, 1-operand dot
                    HloInstructionProto {
                        id: 9,
                        opcode: String::from("transpose"),
                        operand_ids: Vec::new(),
                        dimensions: Vec::new(),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 10,
                        opcode: String::from("transpose"),
                        operand_ids: vec![9],
                        dimensions: vec![0],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 11,
                        opcode: String::from("transpose"),
                        operand_ids: vec![1],
                        dimensions: vec![1, 0],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 12,
                        opcode: String::from("transpose"),
                        operand_ids: vec![11],
                        dimensions: vec![99, 0],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 13,
                        opcode: String::from("dot"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    // TupleSimplifier: empty tuple, arity mismatch tuple(gte(t,0)), non-gte element, mismatched src_tup
                    HloInstructionProto {
                        id: 14,
                        opcode: String::from("tuple"),
                        operand_ids: Vec::new(),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 15,
                        opcode: String::from("parameter"),
                        parameter_number: 1,
                        shape: Some(tup2_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 16,
                        opcode: String::from("parameter"),
                        parameter_number: 2,
                        shape: Some(tup2_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 17,
                        opcode: String::from("get-tuple-element"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![15],
                        tuple_index: 0,
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 18,
                        opcode: String::from("get-tuple-element"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![16],
                        tuple_index: 1,
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 19,
                        opcode: String::from("tuple"),
                        operand_ids: vec![17],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 20,
                        opcode: String::from("tuple"),
                        operand_ids: vec![17, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 21,
                        opcode: String::from("tuple"),
                        operand_ids: vec![17, 18],
                        ..HloInstructionProto::default()
                    },
                    // Custom-call without side effect + two calls to same subcomp 2
                    HloInstructionProto {
                        id: 22,
                        opcode: String::from("custom-call"),
                        custom_call_has_side_effect: false,
                        called_computation_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 23,
                        opcode: String::from("while"),
                        operand_ids: vec![15],
                        called_computation_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 24,
                        opcode: String::from("while"),
                        operand_ids: vec![15],
                        called_computation_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                    // Two adjacent all-reduces with DIFFERENT replica_groups
                    HloInstructionProto {
                        id: 25,
                        opcode: String::from("all-reduce"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![17],
                        replica_groups: vec![crate::proto::ReplicaGroup {
                            replica_ids: vec![0, 1],
                        }],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 26,
                        opcode: String::from("all-reduce"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![17],
                        replica_groups: vec![crate::proto::ReplicaGroup {
                            replica_ids: vec![0, 2],
                        }],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            // Body computation 2: root is tuple with gte of non-param + root=add in comp 3 + empty comp 4
            HloComputationProto {
                id: 2,
                root_id: 34,
                instructions: vec![
                    HloInstructionProto {
                        id: 30,
                        opcode: String::from("parameter"),
                        shape: Some(tup2_f32.clone()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 31,
                        opcode: String::from("tuple"),
                        shape: Some(tup2_f32.clone()),
                        operand_ids: vec![30, 30],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 32,
                        opcode: String::from("get-tuple-element"),
                        operand_ids: vec![31],
                        tuple_index: 0,
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 33,
                        opcode: String::from("negate"),
                        operand_ids: Vec::new(),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 34,
                        opcode: String::from("tuple"),
                        shape: Some(tup2_f32),
                        operand_ids: vec![32, 32],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            HloComputationProto {
                id: 3,
                root_id: 40,
                instructions: Vec::new(),
                ..HloComputationProto::default()
            },
        ],
        ..HloModuleProto::default()
    };
    let _ = AlgebraicSimplifierPass::default().run(&mut simp_edges);
    let _ = BroadcastSimplifierPass.run(&mut simp_edges);
    let _ = ReshapeMoverPass.run(&mut simp_edges);
    let _ = TransposeFoldingPass.run(&mut simp_edges);
    let _ = TupleSimplifierPass.run(&mut simp_edges);
    let _ = WhileLoopInvariantCodeMotionPass.run(&mut simp_edges);
    let _ = AsyncCollectiveFusionPass::default().run(&mut simp_edges);
    let _ = LatencyHidingSchedulerPass.run(&mut simp_edges);
    let _ = HloDcePass.run(&mut simp_edges);

    // Cyclic schedule guard in LatencyHidingSchedulerPass (order.len() < n) + zero-between [start, done]
    let mut cyc_mod = HloModuleProto {
        computations: vec![
            HloComputationProto {
                id: 1,
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("negate"),
                        operand_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("negate"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            HloComputationProto {
                id: 2,
                root_id: 11,
                instructions: vec![
                    HloInstructionProto {
                        id: 10,
                        opcode: String::from("all-reduce-start"),
                        shape: Some(ShapeProto {
                            element_type: PrimitiveType::U8 as i32,
                            dimensions: vec![8],
                            ..ShapeProto::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 11,
                        opcode: String::from("all-reduce-done"),
                        shape: Some(ShapeProto {
                            element_type: PrimitiveType::U8 as i32,
                            dimensions: vec![8],
                            ..ShapeProto::default()
                        }),
                        operand_ids: vec![10],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
        ],
        ..HloModuleProto::default()
    };
    let _ = LatencyHidingSchedulerPass.run(&mut cyc_mod);

    // Final micro-cases for 100% branch closure across MSA, MOF, LICM, DCE, Broadcast, AlgSimp:
    // (a) True multi-step live intervals creating 2 distinct spatial gaps (one smaller, one larger) in HeapSimulator:
    let vmem_arr = |elems: i64| ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: vec![elems],
        layout: Some(Box::new(LayoutProto {
            minor_to_major: vec![0],
            memory_space: 1,
            ..LayoutProto::default()
        })),
        ..ShapeProto::default()
    };
    // Decreasing sizes:
    // id=2 (2048B, born 1, dies 2) -> [0..2048]
    // id=3 (1536B, born 1, dies 8) -> [2048..3584] (LIVE at steps 4..7!)
    // id=4 (1024B, born 2, dies 3) -> [3584..4608]
    // id=5 (1024B, born 2, dies 8) -> [4608..5632] (LIVE at steps 4..7!)
    // At step 4..5, Gap1=[0..2048] (2048B), Gap2=[3584..4608] (1024B):
    //   id=6 (1024B, born 4, dies 5): Gap1 slack=1024 -> Some, Gap2 slack=0 < 1024 (TRUE!) -> [3584..4608]!
    // Also test slack < best_slack FALSE by having GapA (512B) before GapB (1024B):
    //   id=7 (512B, born 4, dies 5) placed at [0..512], leaving [512..2048] (1536B);
    //   Better: separate color=3 (CMEM) with Gap1=512B and Gap2=1024B!
    let cmem_arr = |elems: i64| ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: vec![elems],
        layout: Some(Box::new(LayoutProto {
            minor_to_major: vec![0],
            memory_space: 3,
            ..LayoutProto::default()
        })),
        ..ShapeProto::default()
    };
    // Equal-size (1024B = 256 f32s) buffers ordered by decreasing lifetime span:
    // VMEM (color=1): Gap1=2048B [0..2048], L1=[2048..3072], Gap2=1024B [3072..4096], L2=[4096..5120] -> probe (512B) sees slack 1536 then 512 < 1536 (TRUE!)
    // CMEM (color=3): Gap1=1024B [0..1024], L1=[1024..2048], Gap2=2048B [2048..4096], L2=[4096..5120] -> probe (512B) sees slack 512 then 1536 < 512 (FALSE!)
    let mut exact_gap_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 30,
            instructions: vec![
                // step 0
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[4])),
                    ..HloInstructionProto::default()
                },
                // step 1: v_d1a [1..8] span 7 -> [0..1024]
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("negate"),
                    shape: Some(vmem_arr(256)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                // step 2: v_d1b [2..8] span 6 -> [1024..2048]
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("negate"),
                    shape: Some(vmem_arr(256)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                // step 3: c_d1 [3..10] span 7 -> CMEM [0..1024]
                HloInstructionProto {
                    id: 12,
                    opcode: String::from("abs"),
                    shape: Some(cmem_arr(256)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                // step 4: v_L1 [4..13] span 9 -> wait: keep span 5 using late root? Use explicit consumer at step 11 (`4..11` span 7? Make v_d1a born 1..9 span 8, v_d1b 2..9 span 7, v_L1 6..12 span 6, v_d2 5..9 span 4? Wait: v_d2 must overlap v_L1 at 6..9 -> born 4..9 span 5!)
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("negate"),
                    shape: Some(vmem_arr(256)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                // step 5: c_d2a [5..10] span 5
                HloInstructionProto {
                    id: 13,
                    opcode: String::from("abs"),
                    shape: Some(cmem_arr(256)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                // step 6: c_d2b [6..10] span 4
                HloInstructionProto {
                    id: 14,
                    opcode: String::from("abs"),
                    shape: Some(cmem_arr(256)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                // step 7: v_L1 [7..13] span 6 & c_L1 [7..13] span 6
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("negate"),
                    shape: Some(vmem_arr(256)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 15,
                    opcode: String::from("abs"),
                    shape: Some(cmem_arr(256)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                // step 9: kill v_d1a(2), v_d1b(3), v_d2(4) here -> spans: id2=8, id3=7, id4=5! And v_L2 born here [9..13] span 4!
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("tuple"),
                    shape: Some(vmem_arr(256)),
                    operand_ids: vec![2, 3, 4],
                    ..HloInstructionProto::default()
                },
                // step 10: kill c_d1(12), c_d2a(13), c_d2b(14) here -> spans: id12=7, id13=5, id14=4, while id15(c_L1) has [7..13] span 6! And c_L2 born here [10..13] span 3!
                HloInstructionProto {
                    id: 16,
                    opcode: String::from("tuple"),
                    shape: Some(cmem_arr(256)),
                    operand_ids: vec![12, 13, 14],
                    ..HloInstructionProto::default()
                },
                // step 11..12: probes (512B = 128 elems) in VMEM and CMEM!
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("negate"),
                    shape: Some(vmem_arr(128)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("negate"),
                    shape: Some(vmem_arr(64)),
                    operand_ids: vec![7],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 17,
                    opcode: String::from("abs"),
                    shape: Some(cmem_arr(128)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 18,
                    opcode: String::from("abs"),
                    shape: Some(cmem_arr(64)),
                    operand_ids: vec![17],
                    ..HloInstructionProto::default()
                },
                // step 15 (root): keep v_L1(5), v_L2(6), c_L1(15), c_L2(16), and probe users (8, 18) live until root!
                HloInstructionProto {
                    id: 30,
                    opcode: String::from("tuple"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: vec![5, 6, 8, 15, 16, 18],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let _ = GlobalDecreasingSizeBestFitHeapSimulator::default().run(&mut exact_gap_mod);

    // (b) MultiOutputFusion: direct dependency inst_b uses inst_a, over-budget shared input, and second pair inst_b remapping operand from first pair!
    let mut mof_all = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 8,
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
                // Direct dependency on id=2 while also sharing id=1 -> inst_b.operand_ids.contains(&inst_a.id) TRUE!
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                // Pairs with id=2 -> first MOF pair (2, 4)!
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("abs"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                // Second MOF pair (5, 6) both using id=2 (remapped!) -> hits remap.get(op_mut) on inst_b!
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("tanh"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("exponential"),
                    shape: Some(f32_shape(&[16, 16])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                // Shared input id=1 but huge shapes exceeding budget -> bytes_ab <= vmem_budget_bytes FALSE!
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("log"),
                    shape: Some(f32_shape(&[512, 512])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("sqrt"),
                    shape: Some(f32_shape(&[512, 512])),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        MultiOutputFusionPass::new(16 * 1024)
            .run(&mut mof_all)
            .multi_output_fusions,
        2
    );

    // (c) Legalize & Simplify final 6 micro-branches:
    //     - BroadcastSimplifier composed.len() != prod.dimensions.len()
    //     - AlgebraicSimplifier empty LiteralProto::default() in add + convert F32 -> BF16 (same_type_and_dims elem_type mismatch)
    //     - AsyncCollectiveFusionPass U8 shape bytes
    //     - LICM root_id == hoistable add AND gte of non-param in root tuple (run LICM directly without TupleSimplifier!)
    //     - HloDcePass live_comps.insert(cid) == false (two live while calls to comp 2) & non-existent root_id fallback
    let mut final_ls = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![
            HloComputationProto {
                id: 1,
                root_id: 999, // missing root_id -> fallback to comp.instructions.last()!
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
                        literal: Some(LiteralProto::default()),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("add"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![1, 2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("convert"),
                        shape: Some(ShapeProto {
                            element_type: PrimitiveType::Bf16 as i32,
                            dimensions: vec![4],
                            ..ShapeProto::default()
                        }),
                        operand_ids: vec![3],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("broadcast"),
                        shape: Some(f32_shape(&[2, 4])),
                        operand_ids: vec![1],
                        dimensions: vec![99],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 6,
                        opcode: String::from("broadcast"),
                        shape: Some(f32_shape(&[3, 2, 4])),
                        operand_ids: vec![5],
                        dimensions: vec![1, 2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 7,
                        opcode: String::from("all-reduce"),
                        shape: Some(ShapeProto {
                            element_type: PrimitiveType::U8 as i32,
                            dimensions: vec![8],
                            ..ShapeProto::default()
                        }),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 8,
                        opcode: String::from("while"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![1],
                        called_computation_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 9,
                        opcode: String::from("while"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![8],
                        called_computation_ids: vec![3, 2],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            // Comp 2: root is pure `add` on constants -> hits inst.id != body_comp.root_id FALSE!
            HloComputationProto {
                id: 2,
                root_id: 22,
                instructions: vec![
                    HloInstructionProto {
                        id: 20,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[4])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 21,
                        opcode: String::from("constant"),
                        shape: Some(f32_shape(&[4])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 22,
                        opcode: String::from("add"),
                        shape: Some(f32_shape(&[4])),
                        operand_ids: vec![21, 21],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            // Comp 3: root is `tuple` of `gte(other_tup, 0)` where `other_tup != param` -> hits g.operand_ids.first() == Some(param_id) FALSE!
            HloComputationProto {
                id: 3,
                root_id: 33,
                instructions: vec![
                    HloInstructionProto {
                        id: 30,
                        opcode: String::from("parameter"),
                        shape: Some(f32_shape(&[4])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 31,
                        opcode: String::from("tuple"),
                        operand_ids: vec![30],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 32,
                        opcode: String::from("get-tuple-element"),
                        operand_ids: vec![31],
                        tuple_index: 0,
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 33,
                        opcode: String::from("tuple"),
                        operand_ids: vec![32],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
        ],
        ..HloModuleProto::default()
    };
    let _ = AlgebraicSimplifierPass::default().run(&mut final_ls);
    let _ = BroadcastSimplifierPass.run(&mut final_ls);
    let _ = WhileLoopInvariantCodeMotionPass.run(&mut final_ls);
    let _ = AsyncCollectiveFusionPass::default().run(&mut final_ls);
    let _ = HloDcePass.run(&mut final_ls);

    Ok(())
}
