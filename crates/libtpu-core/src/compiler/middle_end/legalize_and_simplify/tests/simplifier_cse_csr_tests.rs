//! Unit tests for eye-dot algebraic folding, outer-product gathers, CSE, and CSR slots.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_algebraic_simplifier_eye_dots_outer_gather_and_cse_bcast_edges() {
    let mut snap: BTreeMap<i64, HloInstructionProto> = BTreeMap::new();
    // Exercise `match_hlo_1d_to_2d_broadcast`, `match_hlo_outer_product`, and `is_hlo_diagonal_gather` edge cases
    snap.insert(
        1,
        HloInstructionProto {
            id: 1,
            opcode: String::from("parameter"),
            shape: Some(f32_shape(&[2])),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        2,
        HloInstructionProto {
            id: 2,
            opcode: String::from("parameter"),
            shape: Some(f32_shape(&[2])),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        3,
        HloInstructionProto {
            id: 3,
            opcode: String::from("broadcast"),
            shape: Some(f32_shape(&[2, 1])),
            operand_ids: vec![1],
            dimensions: vec![0],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        4,
        HloInstructionProto {
            id: 4,
            opcode: String::from("broadcast"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![3],
            dimensions: vec![0, 1],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        5,
        HloInstructionProto {
            id: 5,
            opcode: String::from("broadcast"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![2],
            dimensions: vec![1],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        6,
        HloInstructionProto {
            id: 6,
            opcode: String::from("broadcast"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![1],
            dimensions: vec![1, 0],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        7,
        HloInstructionProto {
            id: 7,
            opcode: String::from("broadcast"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![1],
            dimensions: vec![0, 1],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        8,
        HloInstructionProto {
            id: 8,
            opcode: String::from("broadcast"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![4],
            dimensions: vec![0, 1],
            ..HloInstructionProto::default()
        },
    );
    assert_eq!(match_hlo_1d_to_2d_broadcast(999, &snap), None);
    assert_eq!(match_hlo_1d_to_2d_broadcast(1, &snap), None);
    assert_eq!(match_hlo_1d_to_2d_broadcast(4, &snap), Some((1, 0)));
    assert_eq!(match_hlo_1d_to_2d_broadcast(5, &snap), Some((2, 1)));
    assert_eq!(match_hlo_1d_to_2d_broadcast(6, &snap), None);
    assert_eq!(match_hlo_1d_to_2d_broadcast(7, &snap), None);
    assert_eq!(match_hlo_1d_to_2d_broadcast(8, &snap), None);

    // Outer products (both `(0, 1)`, `(1, 0)`, `(0, 0)`, wrong op, wrong arity, wrong shape)
    snap.insert(
        10,
        HloInstructionProto {
            id: 10,
            opcode: String::from("multiply"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![4, 5],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        11,
        HloInstructionProto {
            id: 11,
            opcode: String::from("multiply"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![5, 4],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        12,
        HloInstructionProto {
            id: 12,
            opcode: String::from("multiply"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![4, 4],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        13,
        HloInstructionProto {
            id: 13,
            opcode: String::from("add"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![4, 5],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        14,
        HloInstructionProto {
            id: 14,
            opcode: String::from("multiply"),
            shape: Some(f32_shape(&[2, 3])),
            operand_ids: vec![4, 5],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        15,
        HloInstructionProto {
            id: 15,
            opcode: String::from("multiply"),
            shape: Some(f32_shape(&[4])),
            operand_ids: vec![4, 5],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        16,
        HloInstructionProto {
            id: 16,
            opcode: String::from("multiply"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![4],
            ..HloInstructionProto::default()
        },
    );
    assert_eq!(match_hlo_outer_product(999, &snap), None);
    assert_eq!(match_hlo_outer_product(10, &snap), Some((1, 2)));
    assert_eq!(match_hlo_outer_product(11, &snap), Some((1, 2)));
    assert_eq!(match_hlo_outer_product(12, &snap), None);
    assert_eq!(match_hlo_outer_product(13, &snap), None);
    assert_eq!(match_hlo_outer_product(14, &snap), None);
    assert_eq!(match_hlo_outer_product(15, &snap), None);
    assert_eq!(match_hlo_outer_product(16, &snap), None);

    // Diagonal gather matcher branches
    snap.insert(
        20,
        HloInstructionProto {
            id: 20,
            opcode: String::from("concatenate"),
            dimensions: vec![1],
            operand_ids: vec![3, 3],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        21,
        HloInstructionProto {
            id: 21,
            opcode: String::from("concatenate"),
            dimensions: vec![0],
            operand_ids: vec![3, 3],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        22,
        HloInstructionProto {
            id: 22,
            opcode: String::from("concatenate"),
            dimensions: vec![1],
            operand_ids: vec![3, 4],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        23,
        HloInstructionProto {
            id: 23,
            opcode: String::from("concatenate"),
            dimensions: vec![1],
            operand_ids: vec![3],
            ..HloInstructionProto::default()
        },
    );
    for (ok, g_inst) in vec![
        (
            false,
            HloInstructionProto {
                opcode: String::from("gather"),
                operand_ids: vec![10],
                ..HloInstructionProto::default()
            },
        ),
        (
            false,
            HloInstructionProto {
                opcode: String::from("add"),
                operand_ids: vec![10, 20],
                ..HloInstructionProto::default()
            },
        ),
        (
            false,
            HloInstructionProto {
                opcode: String::from("gather"),
                operand_ids: vec![10, 20],
                gather_slice_sizes: vec![1, 2],
                ..HloInstructionProto::default()
            },
        ),
        (
            false,
            HloInstructionProto {
                opcode: String::from("gather"),
                operand_ids: vec![10, 999],
                gather_slice_sizes: vec![1, 1],
                ..HloInstructionProto::default()
            },
        ),
        (
            false,
            HloInstructionProto {
                opcode: String::from("gather"),
                operand_ids: vec![10, 1],
                ..HloInstructionProto::default()
            },
        ),
        (
            false,
            HloInstructionProto {
                opcode: String::from("gather"),
                operand_ids: vec![10, 21],
                ..HloInstructionProto::default()
            },
        ),
        (
            false,
            HloInstructionProto {
                opcode: String::from("gather"),
                operand_ids: vec![10, 22],
                ..HloInstructionProto::default()
            },
        ),
        (
            false,
            HloInstructionProto {
                opcode: String::from("gather"),
                operand_ids: vec![10, 23],
                ..HloInstructionProto::default()
            },
        ),
        (
            true,
            HloInstructionProto {
                opcode: String::from("gather"),
                operand_ids: vec![10, 20],
                gather_slice_sizes: vec![1, 1],
                ..HloInstructionProto::default()
            },
        ),
    ] {
        assert_eq!(is_hlo_diagonal_gather(&g_inst, &snap), ok);
    }

    // End-to-end AlgebraicSimplifierPass, BroadcastSimplifierPass, and HloCsePass coverage
    let eye2_lit = LiteralProto {
        f32s: vec![1.0, 0.0, 0.0, 1.0],
        ..LiteralProto::default()
    };
    let mut module = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 120,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2, 2])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("constant"),
                    shape: Some(f32_shape(&[2, 2])),
                    literal: Some(eye2_lit),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[2])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[1, 2, 2])),
                    ..HloInstructionProto::default()
                },
                // dot(x^T, eye) -> transpose
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![1, 2],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![0],
                        rhs_contracting_dimensions: vec![0],
                        ..DotDimensionNumbers::default()
                    }),
                    ..HloInstructionProto::default()
                },
                // dot(x, eye) with invalid contracting dim [2] -> unchanged
                HloInstructionProto {
                    id: 11,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![1, 2],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![2],
                        rhs_contracting_dimensions: vec![0],
                        ..DotDimensionNumbers::default()
                    }),
                    ..HloInstructionProto::default()
                },
                // dot(eye, x) -> alias x
                HloInstructionProto {
                    id: 12,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![2, 1],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![0],
                        ..DotDimensionNumbers::default()
                    }),
                    ..HloInstructionProto::default()
                },
                // dot(eye, x^T) -> transpose
                HloInstructionProto {
                    id: 13,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![2, 1],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![1],
                        ..DotDimensionNumbers::default()
                    }),
                    ..HloInstructionProto::default()
                },
                // dot(eye, x) with rhs_contracting_dimensions [2] -> unchanged
                HloInstructionProto {
                    id: 14,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![2, 1],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![2],
                        ..DotDimensionNumbers::default()
                    }),
                    ..HloInstructionProto::default()
                },
                // dot with non-empty lhs_batch, non-empty rhs_batch, rank-1 lhs, rank-1 rhs, non-eye operands
                HloInstructionProto {
                    id: 15,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[1, 2, 2])),
                    operand_ids: vec![5, 5],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_batch_dimensions: vec![0],
                        rhs_batch_dimensions: vec![0],
                        lhs_contracting_dimensions: vec![2],
                        rhs_contracting_dimensions: vec![1],
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 16,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[1, 2, 2])),
                    operand_ids: vec![1, 5],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_batch_dimensions: Vec::new(),
                        rhs_batch_dimensions: vec![0],
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![1],
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 17,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![3, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 18,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![1, 3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 19,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                // outer(3, 4) + diagonal gather -> multiply(3, 4)
                HloInstructionProto {
                    id: 30,
                    opcode: String::from("broadcast"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![3],
                    dimensions: vec![0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 31,
                    opcode: String::from("broadcast"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![4],
                    dimensions: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 32,
                    opcode: String::from("multiply"),
                    shape: Some(f32_shape(&[2, 2])),
                    operand_ids: vec![30, 31],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 33,
                    opcode: String::from("iota"),
                    shape: Some(s32_shape(&[2, 1])),
                    dimensions: vec![0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 34,
                    opcode: String::from("concatenate"),
                    shape: Some(s32_shape(&[2, 2])),
                    operand_ids: vec![33, 33],
                    dimensions: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 35,
                    opcode: String::from("gather"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![32, 34],
                    gather_slice_sizes: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                // Diagonal gather on non-outer matrix -> unchanged
                HloInstructionProto {
                    id: 36,
                    opcode: String::from("gather"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![1, 34],
                    gather_slice_sizes: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                // BroadcastSimplifierPass edge cases: slice with empty ops, dangling op, empty-op scalar broadcast
                HloInstructionProto {
                    id: 40,
                    opcode: String::from("broadcast"),
                    shape: Some(f32_shape(&[4])),
                    operand_ids: Vec::new(),
                    dimensions: Vec::new(),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 41,
                    opcode: String::from("slice"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: Vec::new(),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 42,
                    opcode: String::from("slice"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![9999],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 43,
                    opcode: String::from("slice"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![40],
                    ..HloInstructionProto::default()
                },
                // HloCsePass edge cases: commutative compare EQ/NE, non-commutative LT, 1-operand add, slice_dimensions
                HloInstructionProto {
                    id: 50,
                    opcode: String::from("compare"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![3, 4],
                    comparison_direction: String::from("EQ"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 51,
                    opcode: String::from("compare"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![4, 3],
                    comparison_direction: String::from("EQ"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 52,
                    opcode: String::from("compare"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![3, 4],
                    comparison_direction: String::from("LT"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 55,
                    opcode: String::from("compare"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![3, 4],
                    comparison_direction: String::from("NE"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 53,
                    opcode: String::from("add"),
                    shape: Some(f32_shape(&[2])),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 54,
                    opcode: String::from("slice"),
                    shape: Some(f32_shape(&[1, 2])),
                    operand_ids: vec![1],
                    slice_dimensions: vec![
                        SliceDimensions {
                            start: 0,
                            limit: 1,
                            stride: 1,
                        },
                        SliceDimensions {
                            start: 0,
                            limit: 2,
                            stride: 1,
                        },
                    ],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 120,
                    opcode: String::from("tuple"),
                    operand_ids: vec![10, 12, 13, 35, 36, 50, 51, 52, 53, 54],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let alg = AlgebraicSimplifierPass::new(AlgebraicSimplifierOptionsProto {
        run_to_fixed_point: Some(false),
        ..AlgebraicSimplifierOptionsProto::default()
    })
    .run(&mut module);
    assert!(alg >= 4);
    let _ = BroadcastSimplifierPass.run(&mut module);
    let cse = HloCsePass.run(&mut module);
    assert!(cse >= 1);

    // Exercise SlicedDiagonalDotPass enabled & disabled paths
    let mut diag_mod = HloModuleProto {
        name: String::from("sliced_diag_dot_test"),
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 4,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(f32_shape(&[128, 128])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("dot"),
                    shape: Some(f32_shape(&[128, 128])),
                    operand_ids: vec![1, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("custom-call"),
                    custom_call_target: String::from("DiagonalExtract"),
                    shape: Some(f32_shape(&[128])),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("slice"),
                    shape: Some(f32_shape(&[16])),
                    operand_ids: vec![3],
                    slice_dimensions: vec![SliceDimensions {
                        start: 0,
                        limit: 16,
                        stride: 1,
                    }],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        SlicedDiagonalDotPass { enabled: false }
            .run(&mut diag_mod)
            .folded_contractions,
        0
    );
    assert_eq!(
        SlicedDiagonalDotPass::default()
            .run(&mut diag_mod)
            .folded_contractions,
        1
    );
    // Second run on already-folded computation hits `!dead_ids.is_empty()` false branch (`2692:8 F`)
    assert_eq!(
        SlicedDiagonalDotPass::default()
            .run(&mut diag_mod)
            .folded_contractions,
        0
    );
    let _ = SlicedDiagonalDotPass::from_init_config();

    // Exercise every rejection guard in `fold_sliced_diagonal_dots_in_hlo_comp` plus `DiagonalExtract` custom-call
    let mut guard_comp = HloComputationProto {
        name: String::from("main"),
        root_id: 0, // `2646:8 F`
        instructions: vec![
            HloInstructionProto {
                id: 1,
                opcode: String::from("parameter"),
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 2,
                opcode: String::from("dot"),
                operand_ids: vec![1], // `dot_inst.operand_ids.len() != 2` (`2674:16 F`)
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 3,
                opcode: String::from("gather"),
                operand_ids: vec![2],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 4,
                opcode: String::from("slice"),
                operand_ids: vec![3],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 4,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 5,
                opcode: String::from("slice"),
                operand_ids: vec![1, 2], // `operand_ids.len() != 1` (`2662:16 F`)
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 6,
                opcode: String::from("slice"),
                operand_ids: vec![1],
                slice_dimensions: Vec::new(), // `slice_dimensions.len() != 1` (`2663:16 F`)
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 7,
                opcode: String::from("slice"),
                operand_ids: vec![999], // `use_counts.get(&999) == Some(&1)` (`2666:20 F` missing inst_map)
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 8,
                opcode: String::from("slice"),
                operand_ids: vec![1], // `use_counts` for id=1 is > 1 (`2665:16 F`)
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 9,
                opcode: String::from("custom-call"),
                custom_call_target: String::from("NotDiag"), // `2669:24 F`
                operand_ids: vec![1],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 10,
                opcode: String::from("slice"),
                operand_ids: vec![9],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 11,
                opcode: String::from("gather"),
                operand_ids: Vec::new(), // `2670:20 F`
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 12,
                opcode: String::from("slice"),
                operand_ids: vec![11],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 13,
                opcode: String::from("gather"),
                operand_ids: vec![1], // `dot_id = 1` has `use_counts > 1` (`2671:16 F`)
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 14,
                opcode: String::from("slice"),
                operand_ids: vec![13],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 15,
                opcode: String::from("gather"),
                operand_ids: vec![888], // missing in `inst_map` (`2672:20 F`)
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 16,
                opcode: String::from("slice"),
                operand_ids: vec![15],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 17,
                opcode: String::from("negate"), // `dot_inst.opcode != "dot"` (`2673:16 F`)
                operand_ids: vec![1],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 18,
                opcode: String::from("gather"),
                operand_ids: vec![17],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 19,
                opcode: String::from("slice"),
                operand_ids: vec![18],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 20,
                opcode: String::from("dot"),
                operand_ids: vec![1, 1],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 21,
                opcode: String::from("gather"), // direct `opcode == "gather"` (`2667:17 T`)
                operand_ids: vec![20],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 22,
                opcode: String::from("slice"),
                operand_ids: vec![21],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
        ],
        ..HloComputationProto::default()
    };
    assert_eq!(fold_sliced_diagonal_dots_in_hlo_comp(&mut guard_comp), 1);
    let mut empty_slice_ops = HloComputationProto {
        name: String::from("empty_slice"),
        root_id: 0,
        instructions: vec![HloInstructionProto {
            id: 1,
            opcode: String::from("slice"),
            operand_ids: Vec::new(),
            slice_dimensions: vec![SliceDimensions {
                start: 0,
                limit: 1,
                stride: 1,
            }],
            ..HloInstructionProto::default()
        }],
        ..HloComputationProto::default()
    };
    // Note: `let [gather_id]` rejects empty/multi-operand slice, non-gather/non-custom-call, and unary dot cleanly
    assert_eq!(
        fold_sliced_diagonal_dots_in_hlo_comp(&mut empty_slice_ops),
        0
    );
    let mut extra_guards = HloComputationProto {
        name: String::from("extra_guards"),
        root_id: 6,
        instructions: vec![
            HloInstructionProto {
                id: 1,
                opcode: String::from("negate"),
                operand_ids: vec![0],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 2,
                opcode: String::from("slice"),
                operand_ids: vec![1],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 1,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 3,
                opcode: String::from("dot"),
                operand_ids: vec![0], // `dot_inst.operand_ids.len() != 2`
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 4,
                opcode: String::from("gather"),
                operand_ids: vec![3],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 6,
                opcode: String::from("slice"),
                operand_ids: vec![4],
                slice_dimensions: vec![SliceDimensions {
                    start: 0,
                    limit: 1,
                    stride: 1,
                }],
                ..HloInstructionProto::default()
            },
        ],
        ..HloComputationProto::default()
    };
    assert_eq!(fold_sliced_diagonal_dots_in_hlo_comp(&mut extra_guards), 0);

    // Exercise `SsaSlotDefUseCsr` and `HloDefUseCsrTable` (dense + sparse IDs + `>= 64 KiB` constant fold skip)
    let csr_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                while_state_slots: vec![5],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![2, 5],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
    ];
    let slot_csr = SsaSlotDefUseCsr::from_bundles(&csr_bundles);
    assert_eq!(slot_csr.def_bundle_index(SsaValueId(2)), Some(0));
    assert_eq!(slot_csr.get_def(5), Some(0));
    assert_eq!(slot_csr.def_bundle_index(SsaValueId(3)), None);
    assert_eq!(slot_csr.def_bundle_index(SsaValueId(99)), None);
    assert_eq!(slot_csr.consumers_of(SsaValueId(2)), &[1]);
    assert_eq!(slot_csr.consumers_of(SsaValueId(5)).len(), 1);
    assert_eq!(slot_csr.consumers_of(SsaValueId(99)), [] as [u32; 0]);

    let mut sparse_hlo = HloComputationProto {
        name: String::from("sparse_csr"),
        root_id: 2_000_002,
        instructions: vec![
            HloInstructionProto {
                id: 10,
                opcode: String::from("constant"),
                literal: Some(LiteralProto {
                    u8s: vec![1_u8; 70_000],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 2_000_001,
                opcode: String::from("negate"),
                operand_ids: vec![10],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 2_000_002,
                opcode: String::from("negate"),
                operand_ids: vec![2_000_001],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 2_000_003,
                opcode: String::from("negate"),
                operand_ids: vec![10],
                ..HloInstructionProto::default()
            },
        ],
        ..HloComputationProto::default()
    };
    let hlo_csr = HloDefUseCsrTable::from_instructions(&sparse_hlo.instructions);
    assert_eq!(hlo_csr.instruction_index(10), Some(0));
    assert_eq!(hlo_csr.instruction_index(2_000_001), Some(1));
    assert_eq!(hlo_csr.instruction_index(-5), None);
    assert_eq!(hlo_csr.consumers_of(SsaValueId(10)), &[1, 3]);
    assert_eq!(hlo_csr.consumers_of(SsaValueId(2_000_001)), [] as [u32; 0]);
    assert_eq!(hlo_csr.consumers_of(SsaValueId(2_000_003)), [] as [u32; 0]);
    // `>= 64 KiB` constant is skipped by `fold_constants_in_computation`, and `dce_computation` prunes `2_000_003`
    assert_eq!(fold_constants_in_computation(&mut sparse_hlo), 0);
    assert_eq!(dce_computation(&mut sparse_hlo), 1);
}

/// Exercises `>= MAX_DENSE_CSR_SSA_ID` slots, negative HLO IDs, `>= 64 KiB` `f32`/`s32` literals, and dangling DCE operands.
#[test]
#[allow(clippy::too_many_lines)]
fn test_csr_high_slots_negative_ids_large_literals_and_dangling_dce() {
    let high_bundles = [TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AddF32,
        operand_slots: vec![70_002],
        output_slot: 70_000,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            while_state_slots: vec![70_001],
            ..InstructionAttrs::default()
        },
    }];
    let high_csr = SsaSlotDefUseCsr::from_bundles(&high_bundles);
    assert_eq!(high_csr.get_def(70_000), None);
    assert_eq!(high_csr.get_def(70_001), None);
    assert_eq!(high_csr.consumers_of(SsaValueId(70_002)), [] as [u32; 0]);

    let mut neg_and_large_comp = HloComputationProto {
        name: String::from("neg_and_large"),
        root_id: -6,
        instructions: vec![
            HloInstructionProto {
                id: -5,
                opcode: String::from("constant"),
                literal: Some(LiteralProto {
                    f32s: vec![1.0_f32; OPAQUE_WEIGHT_FOLD_SKIP_BYTES / 4],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: 1,
                opcode: String::from("constant"),
                literal: Some(LiteralProto {
                    s32s: vec![1_i32; OPAQUE_WEIGHT_FOLD_SKIP_BYTES / 4],
                    ..LiteralProto::default()
                }),
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                id: -6,
                opcode: String::from("add"),
                operand_ids: vec![-5, 999_999],
                ..HloInstructionProto::default()
            },
        ],
        ..HloComputationProto::default()
    };
    let neg_csr = HloDefUseCsrTable::from_instructions(&neg_and_large_comp.instructions);
    assert_eq!(neg_csr.instruction_index(-5), Some(0));
    assert_eq!(neg_csr.instruction_index(-6), Some(2));
    assert_eq!(fold_constants_in_computation(&mut neg_and_large_comp), 0);
    assert_eq!(dce_computation(&mut neg_and_large_comp), 1);

    // Phase 6 §9.1: Verify `BitVectorSlotLiveness` (>64 slots resize), `eliminate_dead_bundles_bitvec`,
    // and copy-on-write `Arc<IrFunction>::instantiate_cow` (both shared multi-call and unique COW paths)!
    let mut bv = BitVectorSlotLiveness::with_max_slot(16);
    assert!(bv.insert(130));
    assert!(!bv.insert(130));
    assert!(bv.contains(130));
    assert!(!bv.contains(65));

    let sh4 = Shape {
        element_type: crate::types::ElementType::F32,
        dims: vec![4],
        dynamic_dims: vec![false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(1),
    };
    let ir_fn = std::sync::Arc::new(IrFunction {
        name: String::from("helper_fn"),
        num_params: 2,
        local_slot_shapes: vec![sh4.clone(), sh4.clone()],
        bundles: vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh4.clone(), sh4.clone()],
                    output_shape: Some(sh4.clone()),
                    while_state_slots: vec![2],
                    while_cond_slot: Some(2),
                    while_body_slots: vec![2],
                    branch_output_slots: vec![vec![2]],
                    conditional_result_slots: vec![2],
                    dual_gemm_backward: Some(opcode::DualGemmBackwardAttrs {
                        kind: crate::types::DualGemmBackwardKind::QkvTripleGradSharedNormX,
                        dw_output_slot: 3,
                        async_dw_all_reduce_overlap: false,
                    }),
                    sub_computations: vec![vec![TpuInstructionBundle {
                        pc_offset: 0,
                        opcode: TpuOpCode::NegF32,
                        operand_slots: vec![0],
                        output_slot: 3,
                        sync_flag_id: 0,
                        attrs: InstructionAttrs::default(),
                    }]],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::MulF32,
                operand_slots: vec![1, 1],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh4.clone(), sh4.clone()],
                    output_shape: Some(sh4.clone()),
                    ..InstructionAttrs::default()
                },
            },
        ],
        return_slots: vec![2],
        primary_op: TpuOpCode::AddF32,
    });
    let mut caller_shapes = vec![sh4.clone(), sh4];
    let mut next_slot = 2_usize;
    let mut out_bundles = Vec::new();
    // Call 1: shared Arc (`strong_count == 2`) clones via `Arc::make_mut`
    let r1 = IrFunction::instantiate_cow(
        std::sync::Arc::clone(&ir_fn),
        &[0, 1],
        &mut caller_shapes,
        &mut next_slot,
        &mut out_bundles,
    );
    // Call 2: unique Arc (`strong_count == 1`) mutates in-place without cloning `IrFunction`!
    let r1_first = r1.first().copied().unwrap_or(0);
    let r2 = IrFunction::instantiate_cow(
        ir_fn,
        &[r1_first, 1],
        &mut caller_shapes,
        &mut next_slot,
        &mut out_bundles,
    );
    assert_eq!(out_bundles.len(), 4);
    // Dead `MulF32` bundle from both calls (slots 3 and 5) is eliminated in one bit-vector sweep!
    assert_eq!(
        eliminate_dead_bundles_bitvec(&mut out_bundles, &r2, true),
        2
    );
    assert_eq!(out_bundles.len(), 2);
    assert_eq!(
        eliminate_dead_bundles_bitvec(&mut out_bundles, &[], false),
        0
    );
    assert_eq!(
        eliminate_dead_bundles_bitvec(&mut Vec::new(), &[0], false),
        0
    );
    let empty_csr = HloDefUseCsrTable::from_instructions(&[]);
    assert_eq!(empty_csr.instruction_index(0), None);
}
