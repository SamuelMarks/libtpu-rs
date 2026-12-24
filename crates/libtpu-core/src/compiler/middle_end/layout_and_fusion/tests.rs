//! Unit tests for layout assignment, producer-consumer fusion, multi-output fusion, and remat.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Helper creating a rank-1 `F32` [`ShapeProto`] of length `len`.
///
/// # Arguments
///
/// * `len` - Element count along dimension 0.
fn f32_vec_shape(len: i64) -> ShapeProto {
    ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: vec![len],
        is_dynamic_dimension: vec![false],
        ..ShapeProto::default()
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_producer_consumer_fusion_shared_consts_multi_use_and_remap() {
    // Build an entry computation exercising:
    // - id 1: parameter [4]
    // - id 2: small non-scalar constant [4] (<= 64 elems) shared across fused & unfused users
    // - id 3: large constant [128] (> 64 elems)
    // - id 4: shared producer `negate(1)` used by two separate consumers (not absorbed)
    // - id 5: `reduce(1)`
    // - id 6: `reduce(5)` (second reduce rejected from fusing with upstream reduce)
    // - id 7: `exponential(1)` (single-use producer absorbed into id 8)
    // - id 8: `add(7, 2)` with extra dangling operand `9999` -> fused into `tpu_fusion_*`,
    //         then consumed by downstream `tuple` root (exercising `root_remap`!)
    // - id 9: `add(4, 2)` -> fuses shared small constant `2` (without absorbing `4` or deleting `2`)
    // - id 10: `negate(3)` -> does not inline large constant `3` (> 64 elems)
    // - id 11: `tuple(4, 6, 8, 9, 10)` as root
    let mut module = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 11,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    shape: Some(f32_vec_shape(4)),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("small_c"),
                    opcode: String::from("constant"),
                    shape: Some(f32_vec_shape(4)),
                    literal: Some(LiteralProto {
                        f32s: vec![1.0, 2.0, 3.0, 4.0],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("large_c"),
                    opcode: String::from("constant"),
                    shape: Some(f32_vec_shape(128)),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("shared_neg"),
                    opcode: String::from("negate"),
                    shape: Some(f32_vec_shape(4)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    name: String::from("red1"),
                    opcode: String::from("reduce"),
                    shape: Some(f32_vec_shape(2)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    name: String::from("red2"),
                    opcode: String::from("reduce"),
                    shape: Some(f32_vec_shape(1)),
                    operand_ids: vec![5],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    name: String::from("single_exp"),
                    opcode: String::from("exponential"),
                    shape: Some(f32_vec_shape(4)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    name: String::from("cons_with_dangling"),
                    opcode: String::from("add"),
                    shape: Some(f32_vec_shape(4)),
                    operand_ids: vec![7, 2, 9999],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 9,
                    name: String::from("cons_shared_const"),
                    opcode: String::from("add"),
                    shape: Some(f32_vec_shape(4)),
                    operand_ids: vec![4, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 10,
                    name: String::from("cons_large_const"),
                    opcode: String::from("negate"),
                    shape: Some(f32_vec_shape(128)),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 11,
                    name: String::from("root_tup"),
                    opcode: String::from("tuple"),
                    shape: Some(ShapeProto {
                        element_type: PrimitiveType::Tuple as i32,
                        tuple_shapes: vec![
                            f32_vec_shape(4),
                            f32_vec_shape(1),
                            f32_vec_shape(4),
                            f32_vec_shape(4),
                            f32_vec_shape(128),
                        ],
                        ..ShapeProto::default()
                    }),
                    operand_ids: vec![4, 6, 8, 9, 10],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let rep = TpuProducerConsumerFusionPass::for_generation(TpuGeneration::V5p).run(&mut module);
    assert_eq!(rep.created_fusion_computations, 2);
    // Shared small constant `id == 2` and shared producer `id == 4` must still exist in entry!
    let entry_ids: BTreeSet<i64> = module
        .computations
        .first()
        .map(|c| c.instructions.iter().map(|i| i.id).collect())
        .unwrap_or_default();
    assert!(entry_ids.contains(&2));
    assert!(entry_ids.contains(&4));
    assert!(!entry_ids.contains(&7));
    assert!(!entry_ids.contains(&8));
    assert!(!entry_ids.contains(&9));

    // Cover `cand.opcode == "reduce" && !has_contraction` false branch (`dot` consuming `reduce`)
    let mut reduce_into_dot = HloModuleProto {
        name: String::from("reduce_into_dot"),
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    shape: Some(f32_vec_shape(4)),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("red"),
                    opcode: String::from("reduce"),
                    shape: Some(f32_vec_shape(4)),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("dot_cons"),
                    opcode: String::from("dot"),
                    shape: Some(f32_vec_shape(4)),
                    operand_ids: vec![2, 1],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let rep_rd =
        TpuProducerConsumerFusionPass::for_generation(TpuGeneration::V5p).run(&mut reduce_into_dot);
    assert_eq!(rep_rd.created_fusion_computations, 0);
}
