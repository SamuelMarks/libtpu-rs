//! Unit tests for HLO identity matrix recognition and `iota` axis matching helpers.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_hlo_identity_matrix_and_iota_helpers_all_branches() {
    let mut snap: BTreeMap<i64, HloInstructionProto> = BTreeMap::new();
    // Missing ID -> false
    assert!(!is_hlo_identity_matrix(999, &snap));

    // Missing shape -> false
    snap.insert(
        1,
        HloInstructionProto {
            id: 1,
            opcode: String::from("constant"),
            shape: None,
            ..HloInstructionProto::default()
        },
    );
    assert!(!is_hlo_identity_matrix(1, &snap));

    // Rank != 2 and non-square [2, 3] and [0, 0] -> false
    snap.insert(
        2,
        HloInstructionProto {
            id: 2,
            opcode: String::from("constant"),
            shape: Some(f32_shape(&[4])),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        3,
        HloInstructionProto {
            id: 3,
            opcode: String::from("constant"),
            shape: Some(f32_shape(&[2, 3])),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        4,
        HloInstructionProto {
            id: 4,
            opcode: String::from("constant"),
            shape: Some(f32_shape(&[0, 0])),
            ..HloInstructionProto::default()
        },
    );
    assert!(!is_hlo_identity_matrix(2, &snap));
    assert!(!is_hlo_identity_matrix(3, &snap));
    assert!(!is_hlo_identity_matrix(4, &snap));

    // s32 identity [2, 2], s32 non-identity, wrong-size literal, and non-identity f32
    snap.insert(
        5,
        HloInstructionProto {
            id: 5,
            opcode: String::from("constant"),
            shape: Some(s32_shape(&[2, 2])),
            literal: Some(LiteralProto {
                s32s: vec![1, 0, 0, 1],
                ..LiteralProto::default()
            }),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        6,
        HloInstructionProto {
            id: 6,
            opcode: String::from("constant"),
            shape: Some(s32_shape(&[2, 2])),
            literal: Some(LiteralProto {
                s32s: vec![1, 2, 0, 1],
                ..LiteralProto::default()
            }),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        7,
        HloInstructionProto {
            id: 7,
            opcode: String::from("constant"),
            shape: Some(f32_shape(&[2, 2])),
            literal: Some(LiteralProto {
                f32s: vec![1.0],
                ..LiteralProto::default()
            }),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        8,
        HloInstructionProto {
            id: 8,
            opcode: String::from("constant"),
            shape: Some(f32_shape(&[2, 2])),
            literal: Some(LiteralProto {
                f32s: vec![1.0, 0.5, 0.0, 1.0],
                ..LiteralProto::default()
            }),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        80,
        HloInstructionProto {
            id: 80,
            opcode: String::from("constant"),
            shape: Some(f32_shape(&[2, 2])),
            literal: None,
            ..HloInstructionProto::default()
        },
    );
    assert!(is_hlo_identity_matrix(5, &snap));
    assert!(!is_hlo_identity_matrix(6, &snap));
    assert!(!is_hlo_identity_matrix(7, &snap));
    assert!(!is_hlo_identity_matrix(8, &snap));
    assert!(!is_hlo_identity_matrix(80, &snap));

    // convert & bitcast-convert wrapping valid vs invalid
    snap.insert(
        9,
        HloInstructionProto {
            id: 9,
            opcode: String::from("convert"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![5],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        10,
        HloInstructionProto {
            id: 10,
            opcode: String::from("bitcast-convert"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: Vec::new(),
            ..HloInstructionProto::default()
        },
    );
    assert!(is_hlo_identity_matrix(9, &snap));
    assert!(!is_hlo_identity_matrix(10, &snap));

    // slice: empty slice_dimensions, len == 1, len == 2 (valid, start != 0, limit != dim, stride != 1)
    snap.insert(
        11,
        HloInstructionProto {
            id: 11,
            opcode: String::from("slice"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![9],
            slice_dimensions: Vec::new(),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        12,
        HloInstructionProto {
            id: 12,
            opcode: String::from("slice"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![9],
            slice_dimensions: vec![SliceDimensions {
                start: 0,
                limit: 2,
                stride: 1,
            }],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        13,
        HloInstructionProto {
            id: 13,
            opcode: String::from("slice"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![9],
            slice_dimensions: vec![
                SliceDimensions {
                    start: 0,
                    limit: 2,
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
    );
    snap.insert(
        14,
        HloInstructionProto {
            id: 14,
            opcode: String::from("slice"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![9],
            slice_dimensions: vec![
                SliceDimensions {
                    start: 1,
                    limit: 2,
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
    );
    snap.insert(
        15,
        HloInstructionProto {
            id: 15,
            opcode: String::from("slice"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![9],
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
    );
    snap.insert(
        16,
        HloInstructionProto {
            id: 16,
            opcode: String::from("slice"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![9],
            slice_dimensions: vec![
                SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 2,
                },
                SliceDimensions {
                    start: 0,
                    limit: 2,
                    stride: 1,
                },
            ],
            ..HloInstructionProto::default()
        },
    );
    assert!(is_hlo_identity_matrix(11, &snap));
    assert!(!is_hlo_identity_matrix(12, &snap));
    assert!(is_hlo_identity_matrix(13, &snap));
    assert!(!is_hlo_identity_matrix(14, &snap));
    assert!(!is_hlo_identity_matrix(15, &snap));
    assert!(!is_hlo_identity_matrix(16, &snap));

    // iota + convert + add(0) + compare("", "EQ", "NE")
    snap.insert(
        20,
        HloInstructionProto {
            id: 20,
            opcode: String::from("iota"),
            shape: Some(s32_shape(&[2, 2])),
            dimensions: vec![0],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        21,
        HloInstructionProto {
            id: 21,
            opcode: String::from("iota"),
            shape: Some(s32_shape(&[2, 2])),
            dimensions: vec![1],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        22,
        HloInstructionProto {
            id: 22,
            opcode: String::from("constant"),
            shape: Some(s32_shape(&[2, 2])),
            literal: Some(LiteralProto {
                s32s: vec![0, 0, 0, 0],
                ..LiteralProto::default()
            }),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        23,
        HloInstructionProto {
            id: 23,
            opcode: String::from("constant"),
            shape: Some(f32_shape(&[])),
            literal: Some(LiteralProto {
                f32s: vec![0.0],
                ..LiteralProto::default()
            }),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        24,
        HloInstructionProto {
            id: 24,
            opcode: String::from("constant"),
            shape: Some(s32_shape(&[])),
            literal: Some(LiteralProto {
                s32s: Vec::new(),
                ..LiteralProto::default()
            }),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        25,
        HloInstructionProto {
            id: 25,
            opcode: String::from("convert"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![20],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        26,
        HloInstructionProto {
            id: 26,
            opcode: String::from("add"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![25, 23],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        27,
        HloInstructionProto {
            id: 27,
            opcode: String::from("add"),
            shape: Some(s32_shape(&[2, 2])),
            operand_ids: vec![22, 21],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        28,
        HloInstructionProto {
            id: 28,
            opcode: String::from("add"),
            shape: Some(s32_shape(&[2, 2])),
            operand_ids: vec![6, 24],
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        29,
        HloInstructionProto {
            id: 29,
            opcode: String::from("add"),
            shape: Some(s32_shape(&[2, 2])),
            operand_ids: vec![20],
            ..HloInstructionProto::default()
        },
    );
    assert_eq!(match_hlo_iota_axis(999, &snap), None);
    assert_eq!(match_hlo_iota_axis(26, &snap), Some(0));
    assert_eq!(match_hlo_iota_axis(27, &snap), Some(1));
    assert_eq!(match_hlo_iota_axis(28, &snap), None);
    assert_eq!(match_hlo_iota_axis(29, &snap), None);
    assert_eq!(match_hlo_iota_axis(5, &snap), None);

    // compare: empty direction (ax0=0, ax1=1), "EQ" (ax0=1, ax1=0), "EQ" same axis, "NE", and other op
    snap.insert(
        30,
        HloInstructionProto {
            id: 30,
            opcode: String::from("compare"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![26, 27],
            comparison_direction: String::new(),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        31,
        HloInstructionProto {
            id: 31,
            opcode: String::from("compare"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![27, 26],
            comparison_direction: String::from("EQ"),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        32,
        HloInstructionProto {
            id: 32,
            opcode: String::from("compare"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![26, 26],
            comparison_direction: String::from("EQ"),
            ..HloInstructionProto::default()
        },
    );
    snap.insert(
        33,
        HloInstructionProto {
            id: 33,
            opcode: String::from("compare"),
            shape: Some(f32_shape(&[2, 2])),
            operand_ids: vec![26, 27],
            comparison_direction: String::from("NE"),
            ..HloInstructionProto::default()
        },
    );
    assert!(is_hlo_identity_matrix(30, &snap));
    assert!(is_hlo_identity_matrix(31, &snap));
    assert!(!is_hlo_identity_matrix(32, &snap));
    assert!(!is_hlo_identity_matrix(33, &snap));
}
