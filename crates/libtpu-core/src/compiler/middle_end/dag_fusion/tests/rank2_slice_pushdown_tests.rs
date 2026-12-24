//! Unit tests for rank-2 Megatron TP prefix-slice pushdown and diamond cone guards.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_pushdown_rank2_dot_prefix_slices_and_cone_guards() {
    // Cover `pushdown_rank2_dot_prefix_slices` across 2-layer Megatron TP (`d1 + fused_dag -> FusedElementwise -> Convert -> d2 -> AllReduce -> ShardToFull -> Slice`)
    // plus single-layer `d2 -> Slice`, guard rejections, and `< 2` early return:
    assert_eq!(pushdown_rank2_dot_prefix_slices(&mut Vec::new(), &[]), 0);
    let bf16_64x32 = make_rank2_shape(ElementType::Bf16, 64, 32);
    let bf16_32x16 = make_rank2_shape(ElementType::Bf16, 32, 16);
    let bf16_64x16 = make_rank2_shape(ElementType::Bf16, 64, 16);
    let bf16_16x64 = make_rank2_shape(ElementType::Bf16, 16, 64);
    let f32_64x16 = make_rank2_shape(ElementType::F32, 64, 16);
    let f32_64x64 = make_rank2_shape(ElementType::F32, 64, 64);
    let f32_8x8 = make_rank2_shape(ElementType::F32, 8, 8);
    let dummy_dag = FusedElementwiseDag {
        kind: FusionKind::OutputDotEpilogue,
        region_id: FusionRegionId(1),
        output_elems: 64 * 16,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![FusedExternalInputStride::contiguous(64 * 16)],
        ops: Vec::new(),
    };
    let mut tp_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![bf16_64x32.clone(), bf16_32x16],
                output_shape: Some(f32_64x16.clone()),
                fused_dag: Some(dummy_dag.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::FusedElementwise,
            operand_slots: vec![10],
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_64x16.clone()],
                output_shape: Some(f32_64x16.clone()),
                fused_dag: Some(dummy_dag.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![11],
            output_slot: 12,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_64x16],
                output_shape: Some(bf16_64x16.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![12, 2],
            output_slot: 13,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![bf16_64x16.clone(), bf16_16x64.clone()],
                output_shape: Some(f32_64x64.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![13],
            output_slot: 14,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_64x64.clone()],
                output_shape: Some(f32_64x64.clone()),
                custom_call_target: String::from("sum"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 5,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![14],
            output_slot: 15,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: Vec::new(),
                output_shape: Some(f32_64x64.clone()),
                custom_call_target: String::from("SPMDShardToFullShape"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 6,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![15],
            output_slot: 16,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_64x64.clone()],
                output_shape: Some(f32_64x64.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 7,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![16],
            output_slot: 17,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_64x64.clone()],
                output_shape: Some(f32_8x8.clone()),
                slice_starts: vec![0, 0],
                slice_limits: vec![8, 8],
                slice_strides: vec![1, 1],
                ..InstructionAttrs::default()
            },
        },
        // Single-layer `DotGeneralF32 -> Slice` (`upstream_d1 == None`, empty `slice_strides`, `c_lim == n`)
        TpuInstructionBundle {
            pc_offset: 8,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![3, 2],
            output_slot: 18,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![bf16_64x16.clone(), bf16_16x64.clone()],
                output_shape: Some(f32_64x64.clone()),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 9,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![18],
            output_slot: 19,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_64x64.clone()],
                output_shape: Some(make_rank2_shape(ElementType::F32, 8, 64)),
                slice_starts: vec![0, 0],
                slice_limits: vec![8, 64],
                ..InstructionAttrs::default()
            },
        },
        // `r_lim == m && c_lim < n` + rejected slices (stride != 1, full extent, external slot, 3D shape, batch dot, d2 with fused_dag)
        TpuInstructionBundle {
            pc_offset: 10,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![3, 2],
            output_slot: 20,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![bf16_64x16, bf16_16x64],
                output_shape: Some(f32_64x64.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 11,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![20],
            output_slot: 21,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_64x64.clone()],
                output_shape: Some(make_rank2_shape(ElementType::F32, 64, 8)),
                slice_starts: vec![0, 0],
                slice_limits: vec![64, 8],
                slice_strides: vec![1, 1],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 12,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![99],
            output_slot: 22,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 13,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![0],
            output_slot: 23,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![0, 4],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 14,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 24,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![bf16_64x32, f32_8x8.clone()],
                output_shape: Some(f32_64x64),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 15,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![24],
            output_slot: 25,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 16,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 0],
            output_slot: 26,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_8x8.clone(), f32_8x8.clone()],
                output_shape: Some(f32_8x8.clone()),
                fused_dag: Some(dummy_dag.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 17,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![26],
            output_slot: 27,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![8, 8],
                ..InstructionAttrs::default()
            },
        },
    ];
    let rank1_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![8],
        dynamic_dims: vec![false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(1),
    };
    assert_eq!(
        canonical_rank2_dot_dims(&mk_bundle(
            TpuOpCode::AddF32,
            vec![0, 1],
            1,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        )),
        None
    );
    assert_eq!(
        canonical_rank2_dot_dims(&TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![rank1_sh.clone(), f32_8x8.clone()],
                output_shape: Some(rank1_sh.clone()),
                ..InstructionAttrs::default()
            },
        }),
        None
    );
    assert_eq!(
        canonical_rank2_dot_dims(&TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_8x8.clone(), rank1_sh.clone()],
                output_shape: Some(rank1_sh.clone()),
                ..InstructionAttrs::default()
            },
        }),
        None
    );
    assert_eq!(
        canonical_rank2_dot_dims(&TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_8x8.clone(), f32_8x8.clone()],
                output_shape: Some(rank1_sh),
                ..InstructionAttrs::default()
            },
        }),
        None
    );
    for bad_attrs in [
        InstructionAttrs {
            dot_lhs_batch_dims: vec![0],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            dot_rhs_batch_dims: vec![0],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            dot_lhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            dot_rhs_contracting_dims: vec![1],
            ..InstructionAttrs::default()
        },
        InstructionAttrs::default(),
        InstructionAttrs {
            input_shapes: vec![f32_8x8.clone()],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            input_shapes: vec![f32_8x8.clone(), f32_8x8],
            ..InstructionAttrs::default()
        },
    ] {
        assert_eq!(
            canonical_rank2_dot_dims(&TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: bad_attrs,
            }),
            None
        );
    }
    assert_eq!(
        pushdown_rank2_dot_prefix_slices(&mut tp_bundles, &[17, 19, 21, 22, 23, 25, 27]),
        3
    );

    // Exhaustive guard & passthrough branch coverage for `canonical_rank2_dot_dims` and
    // `pushdown_rank2_dot_prefix_slices`
    let f32_8x8 = make_rank2_shape(ElementType::F32, 8, 8);
    let f32_8x4 = make_rank2_shape(ElementType::F32, 8, 4);
    let f32_4x8 = make_rank2_shape(ElementType::F32, 4, 8);
    let f32_0x8 = make_rank2_shape(ElementType::F32, 0, 8);
    let f32_8x0 = make_rank2_shape(ElementType::F32, 8, 0);
    let f32_0x0 = make_rank2_shape(ElementType::F32, 0, 0);
    assert_eq!(
        canonical_rank2_dot_dims(&mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1, 2],
            3,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        )),
        None
    );
    for (l_bad, r_bad) in [
        (f32_0x8.clone(), f32_8x8.clone()),
        (f32_8x8.clone(), f32_8x0.clone()),
        (f32_8x0.clone(), f32_0x8),
        (f32_8x0, f32_0x0),
        (f32_8x4.clone(), f32_8x8.clone()),
    ] {
        assert_eq!(
            canonical_rank2_dot_dims(&mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                2,
                vec![l_bad, r_bad],
                Some(f32_8x8.clone()),
            )),
            None
        );
    }

    let mut edge_bundles = vec![
        // 0: Slice with 2 operands (`operand_slots.len() != 1`), limits len != 2, stride != 1
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![0, 1],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![0],
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![0],
            output_slot: 12,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                slice_strides: vec![2, 1],
                ..InstructionAttrs::default()
            },
        },
        // 3: Out-of-order slice referencing slot 14 defined AFTER it (`i < s_idx` false)
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![14],
            output_slot: 13,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::Identity,
            vec![0],
            14,
            vec![f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        // 5: Passthroughs with mismatched shape, empty-target AllReduceSumF32, "max" AllReduceSumF32, and non-SPMD CustomCall
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            20,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        mk_bundle(
            TpuOpCode::Identity,
            vec![20],
            21,
            vec![f32_8x4.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 7,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![21],
            output_slot: 22,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            23,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        mk_bundle(
            TpuOpCode::AllReduceSumF32,
            vec![23],
            24,
            vec![f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 10,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![24],
            output_slot: 25,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 11,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![0],
            output_slot: 26,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_8x8.clone()],
                output_shape: Some(f32_8x8.clone()),
                custom_call_target: String::from("max"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 12,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![26],
            output_slot: 27,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 13,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 28,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_8x8.clone()],
                output_shape: Some(f32_8x8.clone()),
                custom_call_target: String::from("OtherTarget"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 14,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![28],
            output_slot: 29,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        // Multi-use d2 (`use_counts == 2`) + `r_lim > m`, `c_lim > n`, `r_lim * c_lim == m * n`
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            30,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 16,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![30],
            output_slot: 31,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            32,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 18,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![32],
            output_slot: 33,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![9, 4],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            34,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 20,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![34],
            output_slot: 35,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 9],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            36,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 22,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![36],
            output_slot: 37,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![8, 8],
                ..InstructionAttrs::default()
            },
        },
        // 2-layer chain with non-unary producer (`AddF32` -> `break;`), mismatched `d1` (`k1 != k`), and out-of-order `u_idx > d2_idx`
        mk_bundle(
            TpuOpCode::AddF32,
            vec![0, 1],
            40,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![40],
            41,
            vec![f32_8x8.clone()],
            Some(f32_8x4),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![41, 1],
            42,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 26,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![42],
            output_slot: 43,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 8],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            44,
            vec![f32_4x8.clone(), f32_8x8.clone()],
            Some(f32_4x8),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![44, 1],
            45,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 29,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![45],
            output_slot: 46,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![2, 8],
                ..InstructionAttrs::default()
            },
        },
        // Out-of-order upstream producer `u_idx > d2_idx` (`48` defined after `47`)
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![48, 1],
            47,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            48,
            vec![f32_8x8.clone()],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 32,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![47],
            output_slot: 49,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 8],
                ..InstructionAttrs::default()
            },
        },
        // Passthrough Convert -> FusedElementwise -> CustomCall("Sharding") -> CustomCall("SPMDFullToShardShape") -> Slice
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            50,
            vec![f32_8x8.clone(), f32_8x8.clone()],
            Some(make_rank2_shape(ElementType::Bf16, 8, 8)),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![50],
            51,
            vec![make_rank2_shape(ElementType::Bf16, 8, 8)],
            Some(f32_8x8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 35,
            opcode: TpuOpCode::FusedElementwise,
            operand_slots: vec![51],
            output_slot: 52,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_8x8.clone()],
                output_shape: Some(f32_8x8.clone()),
                fused_dag: Some(dummy_dag),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 36,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![52],
            output_slot: 53,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_8x8.clone()],
                output_shape: Some(f32_8x8.clone()),
                custom_call_target: String::from("Sharding"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 37,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![53],
            output_slot: 54,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_8x8.clone()],
                output_shape: Some(f32_8x8),
                custom_call_target: String::from("SPMDFullToShardShape"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 38,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![54],
            output_slot: 55,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        // Rank-1 Identity passthrough (`i_sh.dims.len() == 2` false)
        mk_bundle(
            TpuOpCode::Identity,
            vec![0],
            56,
            vec![Shape {
                element_type: ElementType::F32,
                dims: vec![8],
                dynamic_dims: vec![false],
                layout: crate::types::MemoryLayout::default_tpu_tiled(1),
            }],
            Some(Shape {
                element_type: ElementType::F32,
                dims: vec![8],
                dynamic_dims: vec![false],
                layout: crate::types::MemoryLayout::default_tpu_tiled(1),
            }),
        ),
        TpuInstructionBundle {
            pc_offset: 40,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![56],
            output_slot: 57,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
    ];
    assert!(
        pushdown_rank2_dot_prefix_slices(
            &mut edge_bundles,
            &[
                10, 11, 12, 13, 22, 25, 27, 29, 30, 31, 33, 35, 37, 43, 46, 49, 55, 57
            ],
        ) >= 5
    );

    // Cover diamond GeLU-style `[M, K]` cone + scalar-splat `BroadcastInDim` + all cone rejection guards
    let f8 = make_rank2_shape(ElementType::Bf16, 8, 8);
    let f1 = Shape {
        element_type: ElementType::Bf16,
        dims: Vec::new(),
        dynamic_dims: Vec::new(),
        layout: crate::types::MemoryLayout::default_tpu_tiled(0),
    };
    let mut gelu_cone = vec![
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            10,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::MulF32,
            vec![10, 10],
            11,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![2],
            12,
            vec![f1.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::MulF32,
            vec![11, 12],
            13,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![10, 11],
            14,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::TanhF32,
            vec![14],
            15,
            vec![f8.clone()],
            Some(f8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 6,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 19,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(f8.clone()),
                constant_bytes: vec![0_u8; 8 * 8 * 2],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::AddF32,
            vec![15, 19],
            20,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::MulF32,
            vec![13, 20],
            16,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![16, 1],
            17,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 9,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![17],
            output_slot: 21,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f8.clone()],
                output_shape: Some(f8.clone()),
                custom_call_target: String::from("megatron.out_proj_hardware_async_dma_ring"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 10,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![21],
            output_slot: 18,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(pushdown_rank2_dot_prefix_slices(&mut gelu_cone, &[18]), 1);
    assert_eq!(
        gelu_cone
            .iter()
            .find(|b| b.output_slot == 19)
            .map_or(0, |b| b.attrs.constant_bytes.len()),
        4 * 8 * 2
    );
    let mut bad_const_cone = vec![
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            10,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(f1.clone()),
                constant_bytes: vec![0_u8; 2],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::AddF32,
            vec![10, 11],
            12,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![12, 1],
            13,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![13],
            output_slot: 14,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        pushdown_rank2_dot_prefix_slices(&mut bad_const_cone, &[14]),
        1
    );
    let mut leak_cone = vec![
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            10,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::TanhF32,
            vec![10],
            11,
            vec![f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![11, 1],
            12,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![12],
            output_slot: 13,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            20,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            21,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![20, 21],
            22,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![22, 1],
            23,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 8,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![23],
            output_slot: 24,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![2],
            30,
            vec![f1.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![30, 1],
            31,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 11,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![31],
            output_slot: 32,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        pushdown_rank2_dot_prefix_slices(&mut leak_cone, &[11, 13, 24, 32]),
        3
    );
    for bad_mid in vec![
        mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![0, 1],
            10,
            vec![f1.clone()],
            Some(f8.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![0],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                broadcast_dims: vec![0],
                input_shapes: vec![f1.clone()],
                output_shape: Some(f8.clone()),
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![0],
            10,
            vec![f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![0],
            10,
            vec![f1],
            Some(make_rank2_shape(ElementType::Bf16, 4, 8)),
        ),
        mk_bundle(
            TpuOpCode::AllToAll,
            vec![0],
            10,
            vec![f8.clone()],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::TanhF32,
            Vec::new(),
            10,
            Vec::new(),
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::TanhF32,
            vec![0],
            10,
            vec![f8.clone()],
            Some(make_rank2_shape(ElementType::Bf16, 4, 8)),
        ),
        mk_bundle(
            TpuOpCode::TanhF32,
            vec![0],
            10,
            Vec::new(),
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::TanhF32,
            vec![0],
            10,
            vec![make_rank2_shape(ElementType::Bf16, 4, 8)],
            Some(f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            10,
            vec![make_rank2_shape(ElementType::Bf16, 4, 8), f8.clone()],
            Some(make_rank2_shape(ElementType::Bf16, 4, 8)),
        ),
    ] {
        let d2_b = mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![10, 1],
            11,
            vec![f8.clone(), f8.clone()],
            Some(f8.clone()),
        );
        let stream = [bad_mid, d2_b];
        let mut defs = BTreeMap::new();
        defs.insert(10, 0);
        defs.insert(11, 1);
        let mut uses = BTreeMap::new();
        uses.insert(10, 1);
        uses.insert(11, 1);
        assert!(collect_upstream_rank2_dot_cone(&stream, &defs, &uses, 1, 10, 8, 8).is_none());
    }

    // End-to-end `#107` MLIR check: pretty-printed `stablehlo.custom_call @Sharding` + `BF16` GeLU cone
    let mlir_107 = br#"module @jit_tp_step attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
      func.func public @main(%arg0: tensor<64x1024xbf16> {mhlo.sharding = "{replicated}"}, %arg1: tensor<1024x4096xbf16> {mhlo.sharding = "{devices=[1,4]<=[4]}"}, %arg2: tensor<4096x1024xbf16> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) -> tensor<4x4xf32> {
        %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<64x1024xbf16>, tensor<1024x4096xbf16>) -> tensor<64x4096xbf16>
        %1 = stablehlo.multiply %0, %0 : tensor<64x4096xbf16>
        %cst = stablehlo.constant dense<5.000000e-01> : tensor<bf16>
        %2 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<bf16>) -> tensor<64x4096xbf16>
        %3 = stablehlo.tanh %1 : tensor<64x4096xbf16>
        %4 = stablehlo.multiply %2, %3 : tensor<64x4096xbf16>
        %5 = stablehlo.multiply %0, %4 : tensor<64x4096xbf16>
        %6 = stablehlo.dot_general %5, %arg2, contracting_dims = [1] x [0] : (tensor<64x4096xbf16>, tensor<4096x1024xbf16>) -> tensor<64x1024xbf16>
        %7 = stablehlo.custom_call @Sharding(%6) {mhlo.sharding = "{replicated}"} : (tensor<64x1024xbf16>) -> tensor<64x1024xbf16>
        %8 = stablehlo.convert %7 : (tensor<64x1024xbf16>) -> tensor<64x1024xf32>
        %9 = stablehlo.slice %8 [0:4, 0:4] : (tensor<64x1024xf32>) -> tensor<4x4xf32>
        return %9 : tensor<4x4xf32>
      }
    }"#;
    let compiled_107 = CompiledProgram::compile("mlir", mlir_107, &[]);
    assert!(compiled_107.is_ok());
    if let Ok(prog_107) = compiled_107 {
        assert_eq!(prog_107.cost_analysis.transcendentals, 16_384.0);
    }

    // Verify Trillium `TpuGeneration::V6e` / `V7x` `promote_trillium_bf16_dot_convert_f32_in_bundles`
    // (`#49` `matmul_2d_f32_and_bf16` parity: `0.00e+00` on `v6e-4` and `v5p-8`)
    let mut single_b = vec![mk_bundle(
        TpuOpCode::Convert,
        vec![0],
        1,
        Vec::new(),
        Some(f8),
    )];
    assert_eq!(
        promote_trillium_bf16_dot_convert_f32_in_bundles(&mut single_b, &[1]),
        0
    );
    let bf8 = make_rank2_shape(ElementType::Bf16, 8, 8);
    let f32_8 = make_rank2_shape(ElementType::F32, 8, 8);
    let mut guard_bundles = vec![
        // Convert with != 1 operands
        mk_bundle(
            TpuOpCode::Convert,
            vec![0, 1],
            20,
            Vec::new(),
            Some(f32_8.clone()),
        ),
        // Convert whose output is not F32
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            21,
            Vec::new(),
            Some(bf8.clone()),
        ),
        // Convert before producer (`dot_idx > conv_idx`)
        mk_bundle(
            TpuOpCode::Convert,
            vec![23],
            22,
            Vec::new(),
            Some(f32_8.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            23,
            Vec::new(),
            Some(bf8.clone()),
        ),
        // Non-dot producer -> Convert(F32)
        mk_bundle(
            TpuOpCode::AddF32,
            vec![0, 1],
            24,
            Vec::new(),
            Some(bf8.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![24],
            25,
            Vec::new(),
            Some(f32_8.clone()),
        ),
        // Dot with `fused_dag.is_some()` -> Convert(F32)
        {
            let mut b = mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                26,
                Vec::new(),
                Some(bf8.clone()),
            );
            b.attrs.fused_dag = Some(FusedElementwiseDag {
                kind: FusionKind::OutputDotEpilogue,
                region_id: FusionRegionId(0),
                output_elems: 64,
                num_local_regs: 1,
                output_reg: 0,
                external_strides: Vec::new(),
                ops: Vec::new(),
            });
            b
        },
        mk_bundle(
            TpuOpCode::Convert,
            vec![26],
            27,
            Vec::new(),
            Some(f32_8.clone()),
        ),
    ];
    assert_eq!(
        promote_trillium_bf16_dot_convert_f32_in_bundles(&mut guard_bundles, &[20, 21, 22, 25, 27],),
        0
    );
    let mut v6_bundles = vec![
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            10,
            vec![bf8.clone(), bf8.clone()],
            Some(bf8.clone()),
        ),
        mk_bundle(TpuOpCode::Convert, vec![10], 11, vec![bf8], Some(f32_8)),
    ];
    // Multi-use `dot_slot` (`output_slots = [10, 11]`) must NOT promote
    assert_eq!(
        promote_trillium_bf16_dot_convert_f32_in_bundles(&mut v6_bundles, &[10, 11]),
        0
    );
    // Single-use `dot_slot` (`output_slots = [11]`) on `V6e` MUST promote `Convert` -> `DotGeneralF32(F32)`
    assert_eq!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut v6_bundles,
            &[11],
            true,
            TpuGeneration::V6e,
        ),
        1
    );
    assert_eq!(v6_bundles.len(), 1);
    assert_eq!(
        v6_bundles.first().map(|b| b.opcode),
        Some(TpuOpCode::DotGeneralF32)
    );
    assert_eq!(
        v6_bundles
            .first()
            .and_then(|b| b.attrs.output_shape.as_ref())
            .map(|s| s.element_type),
        Some(ElementType::F32)
    );

    // Verify 2-step `Convert(BF16 -> F8E4M3Fn) -> Convert(F8E4M3Fn -> BF16)` and 1-step
    // `Convert(F8E4M3Fn -> BF16)` producer fusion into `DotGeneralF32` (`#103` `llm_gemm_8192_fp8`)
    let mk_2x2 = |et: ElementType| Shape {
        element_type: et,
        dims: vec![2, 2],
        dynamic_dims: vec![false, false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(2),
    };
    let shape_bf = mk_2x2(ElementType::Bf16);
    let shape_f8 = mk_2x2(ElementType::F8E4M3Fn);
    let shape_f32 = mk_2x2(ElementType::F32);
    let mut two_step_fp8 = vec![
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            10,
            vec![shape_bf.clone()],
            Some(shape_f8.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![10],
            11,
            vec![shape_f8.clone()],
            Some(shape_bf.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![1],
            12,
            vec![shape_f8],
            Some(shape_bf.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![11, 12],
            13,
            vec![shape_bf.clone(), shape_bf],
            Some(shape_f32),
        ),
    ];
    assert_eq!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut two_step_fp8,
            &[13],
            true,
            TpuGeneration::V6e,
        ),
        2
    );
    assert_eq!(two_step_fp8.len(), 1);
    assert_eq!(
        two_step_fp8.first().map(|b| b.operand_slots.as_slice()),
        Some([0_usize, 1_usize].as_slice())
    );
    assert_eq!(
        two_step_fp8.first().map(|b| b.attrs.dot_fp8_quantize),
        Some(opcode::DotFp8QuantizeOperands::LhsOnly)
    );
}
