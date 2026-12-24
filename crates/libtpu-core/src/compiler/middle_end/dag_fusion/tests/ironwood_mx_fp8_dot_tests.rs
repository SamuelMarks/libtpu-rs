//! Unit tests for pre-quantized `FP8` LHS fusion and Ironwood MX block-scaled dots.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises pre-quantized `F8E5M2 -> Bf16` `Convert` fusion on `DotGeneralF32` LHS and arity/shape guards.
#[test]
fn test_fp8_prequantized_lhs_convert_fusion_into_dot() {
    let mk_2x2 = |et: ElementType| Shape {
        element_type: et,
        dims: vec![2, 2],
        dynamic_dims: vec![false, false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(2),
    };
    let shape_bf = mk_2x2(ElementType::Bf16);
    let shape_f8 = mk_2x2(ElementType::F8E5M2);
    let shape_f32 = mk_2x2(ElementType::F32);
    let mut bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![0],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![shape_f8],
                output_shape: Some(shape_bf.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![2],
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![2, 3],
            output_slot: 12,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![shape_bf.clone()],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![10, 1],
            output_slot: 13,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![shape_bf.clone(), shape_bf],
                output_shape: Some(shape_f32),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut bundles,
            &[11, 12, 13],
            false,
            TpuGeneration::V6e,
        ),
        1
    );
    assert_eq!(
        bundles.get(2).map(|b| b.operand_slots.as_slice()),
        Some([0_usize, 1_usize].as_slice())
    );
    assert_eq!(
        bundles.get(2).map(|b| b.attrs.dot_fp8_quantize),
        Some(opcode::DotFp8QuantizeOperands::None)
    );

    // Cover `ElementType::F8E5M2` LHS and RHS `Fp8E5m2ToBf16Pair` cast-fold branches:
    let e5m2_mat_shape = Shape {
        element_type: ElementType::F8E5M2,
        dims: vec![4, 4],
        dynamic_dims: vec![false, false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(2),
    };
    let shape_f32_4 = Shape {
        element_type: ElementType::F32,
        dims: vec![4, 4],
        dynamic_dims: vec![false, false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(2),
    };
    let mut e5_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![0],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![e5m2_mat_shape.clone()],
                output_shape: Some(shape_f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![1],
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![e5m2_mat_shape],
                output_shape: Some(shape_f32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![10, 11],
            output_slot: 12,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![shape_f32_4.clone(), shape_f32_4.clone()],
                output_shape: Some(shape_f32_4),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut e5_bundles,
            &[12],
            true,
            TpuGeneration::V6e,
        ),
        2
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_fuse_ironwood_mx_block_scaled_dot_general_and_vm_eval() {
    let mk_sh = |et: ElementType, dims: &[i64]| Shape {
        element_type: et,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: crate::types::MemoryLayout::default_tpu_tiled(dims.len()),
    };

    // 1. Producer dequantize pattern (`Convert + BroadcastInDim + MulF32 -> DotGeneralF32`)
    let l_pay_sh = mk_sh(ElementType::F4E2M1Fn, &[2, 32]);
    let l_sc_sh = mk_sh(ElementType::F8E8M0Fnu, &[2, 1]);
    let l_f32_sh = mk_sh(ElementType::F32, &[2, 32]);
    let r_pay_sh = mk_sh(ElementType::F8E4M3Fn, &[32, 4]);
    let r_sc_sh = mk_sh(ElementType::F8E8M0Fnu, &[1, 4]);
    let r_f32_sh = mk_sh(ElementType::F32, &[32, 4]);
    let out_sh = mk_sh(ElementType::F32, &[2, 4]);

    let mut deq_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![0],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![l_pay_sh],
                output_shape: Some(l_f32_sh.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![4],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![l_f32_sh.clone()],
                output_shape: Some(l_f32_sh.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![1],
            output_slot: 6,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![l_sc_sh],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 1])),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![6],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[2, 1])],
                output_shape: Some(l_f32_sh.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::MulF32,
            operand_slots: vec![5, 7],
            output_slot: 8,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![l_f32_sh.clone(), l_f32_sh.clone()],
                output_shape: Some(l_f32_sh.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 5,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![2],
            output_slot: 9,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![r_pay_sh],
                output_shape: Some(r_f32_sh.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 6,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![3],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![r_sc_sh],
                output_shape: Some(mk_sh(ElementType::F32, &[1, 4])),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 7,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![10],
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[1, 4])],
                output_shape: Some(r_f32_sh.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 8,
            opcode: TpuOpCode::MulF32,
            operand_slots: vec![11, 9],
            output_slot: 12,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![r_f32_sh.clone(), r_f32_sh.clone()],
                output_shape: Some(r_f32_sh.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 9,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![8, 12],
            output_slot: 13,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![l_f32_sh, r_f32_sh],
                output_shape: Some(out_sh),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        fuse_ironwood_mx_block_scaled_dot_general(&mut deq_bundles, &[13]),
        Ok(1)
    );
    assert_eq!(deq_bundles.len(), 1);
    let fused_b = deq_bundles
        .first()
        .cloned()
        .unwrap_or_else(|| TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: Vec::new(),
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
    assert_eq!(fused_b.operand_slots, vec![0, 1, 2, 3]);
    let l_bytes = vec![0x22_u8; 32]; // 1.0 across [2, 32]
    let l_scales = vec![128_u8, 129_u8]; // 2.0, 4.0
    let r_bytes = vec![float8::F8E4M3::from_f32(1.5).to_bits(); 32 * 4];
    let r_scales = vec![127_u8; 4]; // 1.0
    let eval_bytes = SimulatedTpuHal::eval_bundle_with_attrs(
        &fused_b,
        ElementType::F32,
        &[&l_bytes, &l_scales, &r_bytes, &r_scales],
    );
    let eval_f32: &[f32] = bytemuck::cast_slice(&eval_bytes);
    assert_eq!(
        eval_f32,
        &[96.0_f32, 96.0, 96.0, 96.0, 192.0, 192.0, 192.0, 192.0]
    );

    // 2. Direct 4-operand `Block64IronwoodWide` + error cases (`K / block_size` mismatch, K mismatch, block mismatch, rank!=2)
    let mut direct64 = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F8E5M2, &[2, 64]),
                mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
                mk_sh(ElementType::F4E2M1Fn, &[64, 2]),
                mk_sh(ElementType::F8E8M0Fnu, &[1, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
            ..InstructionAttrs::default()
        },
    }];
    assert_eq!(
        fuse_ironwood_mx_block_scaled_dot_general(&mut direct64, &[4]),
        Ok(1)
    );
    // Second call skips already-fused bundle cleanly (`Ok(0)`).
    assert_eq!(
        fuse_ironwood_mx_block_scaled_dot_general(&mut direct64, &[4]),
        Ok(0)
    );

    let mut bad_scale_len = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F4E2M1Fn, &[2, 64]),
                mk_sh(ElementType::F8E8M0Fnu, &[2, 3]), // wrong: neither 64/32=2 nor 64/64=1!
                mk_sh(ElementType::F4E2M1Fn, &[64, 2]),
                mk_sh(ElementType::F8E8M0Fnu, &[2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
            ..InstructionAttrs::default()
        },
    }];
    assert!(fuse_ironwood_mx_block_scaled_dot_general(&mut bad_scale_len, &[4]).is_err());

    let mut bad_bsz_mismatch = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F4E2M1Fn, &[2, 64]),
                mk_sh(ElementType::F8E8M0Fnu, &[2, 2]), // block_size = 32
                mk_sh(ElementType::F4E2M1Fn, &[64, 2]),
                mk_sh(ElementType::F8E8M0Fnu, &[1, 2]), // block_size = 64
            ],
            output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
            ..InstructionAttrs::default()
        },
    }];
    assert!(fuse_ironwood_mx_block_scaled_dot_general(&mut bad_bsz_mismatch, &[4]).is_err());

    let mut bad_k_mismatch = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F4E2M1Fn, &[2, 32]),
                mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
                mk_sh(ElementType::F4E2M1Fn, &[64, 2]),
                mk_sh(ElementType::F8E8M0Fnu, &[2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
            ..InstructionAttrs::default()
        },
    }];
    assert!(fuse_ironwood_mx_block_scaled_dot_general(&mut bad_k_mismatch, &[4]).is_err());

    let mut bad_rank = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, &[2, 2, 32]),
                mk_sh(ElementType::F32, &[2, 2, 1]),
                mk_sh(ElementType::F8E4M3Fn, &[32, 2]),
                mk_sh(ElementType::F8E8M0Fnu, &[1, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
            ..InstructionAttrs::default()
        },
    }];
    // Non-MX F32 lhs skips cleanly (`Ok(0)`).
    assert_eq!(
        fuse_ironwood_mx_block_scaled_dot_general(&mut bad_rank, &[4]),
        Ok(0)
    );
    if let Some(first_b) = bad_rank.first_mut()
        && let Some(sh0) = first_b.attrs.input_shapes.first_mut()
    {
        *sh0 = mk_sh(ElementType::F4E2M1Fn, &[2, 2, 32]);
    }
    assert!(fuse_ironwood_mx_block_scaled_dot_general(&mut bad_rank, &[4]).is_err());

    // Cover `fuse_elementwise_dags_in_bundles` root incompatible operand shapes (`L1655:31 T`)
    let mut incompat_dag = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[4])),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![2, 1],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[4])),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(fuse_elementwise_dags_in_bundles(&mut incompat_dag, &[3]), 0);

    // Cover all branches of `resolve_ironwood_mx_scale_block_size` & `mx_dtype_label`
    assert!(
        resolve_ironwood_mx_scale_block_size(
            2,
            64,
            ElementType::F8E4M3Fn,
            &mk_sh(ElementType::F8E5M2, &[2, 2]),
        )
        .is_err()
    );
    assert!(
        resolve_ironwood_mx_scale_block_size(
            0,
            64,
            ElementType::F8E5M2,
            &mk_sh(ElementType::F8E8M0Fnu, &[0, 2]),
        )
        .is_err()
    );
    assert!(
        resolve_ironwood_mx_scale_block_size(
            2,
            16,
            ElementType::F4E2M1Fn,
            &mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
        )
        .is_err()
    );
    assert!(
        resolve_ironwood_mx_scale_block_size(
            2,
            48,
            ElementType::F4E2M1Fn,
            &mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
        )
        .is_err()
    );
    assert!(
        resolve_ironwood_mx_scale_block_size(
            2,
            96,
            ElementType::F4E2M1Fn,
            &mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
        )
        .is_err()
    );

    // Cover `fuse_ironwood_mx_block_scaled_dot_general` guard branches (`Convert`, `MulF32`, `DotGeneralF32`)
    let mut guard_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Convert,
            operand_slots: Vec::new(),
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![0],
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::MulF32,
            operand_slots: vec![0],
            output_slot: 12,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 13,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                dot_rhs_batch_dims: vec![0],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 14,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![1],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        fuse_ironwood_mx_block_scaled_dot_general(&mut guard_bundles, &[14]),
        Ok(0)
    );

    // Exercise `push_down_2d_slice_across_allreduce_dot_in_bundles` (2-dot Megatron TP chain,
    // 1-dot fallback, and guard rejections):
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut guard_bundles, &[13, 14]),
        0
    );
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut guard_bundles, &[999]),
        0
    );
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut guard_bundles, &[14]),
        0
    );
    let mk_dot2d = |pc: u32, l_s: usize, r_s: usize, out_s: usize, m: i64, k: i64, n: i64| {
        TpuInstructionBundle {
            pc_offset: pc,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![l_s, r_s],
            output_slot: out_s,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::Bf16, &[m, k]),
                    mk_sh(ElementType::Bf16, &[k, n]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, &[m, n])),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        }
    };
    let build_ar = |pc: u32, in_s: usize, out_s: usize, m: i64, n: i64| TpuInstructionBundle {
        pc_offset: pc,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![in_s],
        output_slot: out_s,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, &[m, n])],
            output_shape: Some(mk_sh(ElementType::F32, &[m, n])),
            reduce_op_kind: CollectiveReductionOp::Sum,
            ..InstructionAttrs::default()
        },
    };
    let build_slice =
        |pc: u32, in_s: usize, out_s: usize, m: i64, n: i64, st: usize| TpuInstructionBundle {
            pc_offset: pc,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![in_s],
            output_slot: out_s,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[m, n])],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                slice_starts: vec![0, 0],
                slice_limits: vec![2, 2],
                slice_strides: vec![st, st],
                ..InstructionAttrs::default()
            },
        };
    // Rejection guards: stride != 1, non-AllReduce producer, non-dot producer, full-bounds slice
    let mut strided = vec![
        mk_dot2d(0, 0, 1, 3, 8, 4, 8),
        build_ar(1, 3, 4, 8, 8),
        build_slice(2, 4, 5, 8, 8, 2),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut strided, &[5]),
        0
    );
    let mut no_ar_def = vec![build_slice(0, 42, 5, 8, 8, 1)];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut no_ar_def, &[5]),
        0
    );
    let mut bad_ar = vec![mk_dot2d(0, 0, 1, 3, 8, 4, 8), build_slice(1, 3, 5, 8, 8, 1)];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut bad_ar, &[5]),
        0
    );
    let mut no_dot_def = vec![build_ar(0, 42, 4, 8, 8), build_slice(1, 4, 5, 8, 8, 1)];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut no_dot_def, &[5]),
        0
    );
    let mut non_dot_prod = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::NegF32,
            operand_slots: vec![0],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[8, 8])),
                ..InstructionAttrs::default()
            },
        },
        build_ar(1, 3, 4, 8, 8),
        build_slice(2, 4, 5, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut non_dot_prod, &[5]),
        0
    );
    let mut full_sl = vec![
        mk_dot2d(0, 0, 1, 3, 2, 4, 2),
        build_ar(1, 3, 4, 2, 2),
        build_slice(2, 4, 5, 2, 2, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut full_sl, &[5]),
        0
    );

    // 1-dot fallback (`dot2` directly on parameter `0` + multi-dot upstream rejection):
    let mut one_dot = vec![
        mk_dot2d(0, 0, 1, 3, 8, 4, 8),
        build_ar(1, 3, 4, 8, 8),
        build_slice(2, 4, 5, 8, 8, 1),
    ];
    assert_eq!(
        fuse_fp8_converts_and_sliced_diagonal_dots(&mut one_dot, &[5], true, TpuGeneration::V5e,),
        1
    );
    let mut multi_up_dots = vec![
        mk_dot2d(0, 0, 1, 3, 8, 4, 6),
        mk_dot2d(1, 0, 1, 4, 8, 4, 6),
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![4],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[8, 6])],
                output_shape: Some(mk_sh(ElementType::Bf16, &[8, 6])),
                ..InstructionAttrs::default()
            },
        },
        mk_dot2d(3, 5, 2, 6, 8, 6, 8),
        build_ar(4, 6, 7, 8, 8),
        build_slice(5, 7, 8, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut multi_up_dots, &[8]),
        1
    );

    // 2-dot Megatron TP chain (`dot1` with `fused_dag` + `Convert` -> `dot2` -> `AllReduce` -> `Slice`):
    let mut d1_with_dag = mk_dot2d(0, 0, 1, 3, 8, 4, 6);
    d1_with_dag.attrs.fused_dag = Some(FusedElementwiseDag {
        kind: FusionKind::OutputDotEpilogue,
        region_id: FusionRegionId(0),
        output_elems: 48,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: Vec::new(),
        ops: Vec::new(),
    });
    let mut two_dot_tp = vec![
        d1_with_dag,
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[8, 6])],
                output_shape: Some(mk_sh(ElementType::Bf16, &[8, 6])),
                ..InstructionAttrs::default()
            },
        },
        mk_dot2d(2, 4, 2, 5, 8, 6, 8),
        build_ar(3, 5, 6, 8, 8),
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![6],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                input_shapes: Vec::new(),
                output_shape: Some(mk_sh(ElementType::F32, &[8, 8])),
                ..InstructionAttrs::default()
            },
        },
        build_slice(5, 7, 8, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut two_dot_tp, &[8]),
        1
    );
    // Exercise `is_same_shape_spmd_passthrough` rejection branches (arity != 1, extra_output_shapes, target, shape mismatch):
    let base_pt = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("SPMDShardToFullShape"),
            input_shapes: vec![mk_sh(ElementType::F32, &[8, 8])],
            output_shape: Some(mk_sh(ElementType::F32, &[8, 8])),
            ..InstructionAttrs::default()
        },
    };
    assert!(is_same_shape_spmd_passthrough(&base_pt, None));
    let mut empty_in_pt = base_pt.clone();
    empty_in_pt.attrs.input_shapes.clear();
    assert!(is_same_shape_spmd_passthrough(
        &empty_in_pt,
        Some(&[8_i64, 8_i64])
    ));
    assert!(!is_same_shape_spmd_passthrough(&empty_in_pt, None));
    let mut bad_arity = base_pt.clone();
    bad_arity.operand_slots = vec![0, 1];
    assert!(!is_same_shape_spmd_passthrough(&bad_arity, None));
    let mut bad_extra = base_pt.clone();
    bad_extra.attrs.extra_output_shapes = vec![mk_sh(ElementType::F32, &[8, 8])];
    assert!(!is_same_shape_spmd_passthrough(&bad_extra, None));
    let mut bad_target = base_pt.clone();
    bad_target.attrs.custom_call_target = String::from("UnknownCustomTarget");
    assert!(!is_same_shape_spmd_passthrough(&bad_target, None));
    let mut bad_dims = base_pt;
    bad_dims.attrs.output_shape = Some(mk_sh(ElementType::F32, &[16, 8]));
    assert!(!is_same_shape_spmd_passthrough(&bad_dims, None));

    // Exhaustive guard coverage for `is_standard_2d_row_col_dot`, `rewrite_bundle_leading_rows_2d`,
    // and `push_down_2d_slice_across_allreduce_dot_in_bundles`:
    let std_dot = mk_dot2d(0, 0, 1, 2, 8, 6, 8);
    assert!(is_standard_2d_row_col_dot(&std_dot));
    let mut dot_arity1 = std_dot.clone();
    dot_arity1.operand_slots = vec![0];
    assert!(!is_standard_2d_row_col_dot(&dot_arity1));
    let mut dot_left_batch = std_dot.clone();
    dot_left_batch.attrs.dot_lhs_batch_dims = vec![0];
    assert!(!is_standard_2d_row_col_dot(&dot_left_batch));
    let mut dot_right_batch = std_dot.clone();
    dot_right_batch.attrs.dot_rhs_batch_dims = vec![0];
    assert!(!is_standard_2d_row_col_dot(&dot_right_batch));
    let mut dot_mx = std_dot.clone();
    dot_mx.attrs.ironwood_mx_dot = Some(opcode::IronwoodMxBlockScaledDotAttrs {
        lhs_payload_dtype: ElementType::F8E4M3Fn,
        rhs_payload_dtype: ElementType::F8E4M3Fn,
        block_size: crate::types::MxScalingBlockSize::Block32OcpMxV1,
        rows_m: 8,
        inner_k: 32,
        cols_n: 8,
    });
    assert!(!is_standard_2d_row_col_dot(&dot_mx));
    let mut dot_dual = std_dot.clone();
    dot_dual.attrs.dual_gemm_backward = Some(opcode::DualGemmBackwardAttrs {
        kind: crate::types::DualGemmBackwardKind::default(),
        dw_output_slot: 3,
        async_dw_all_reduce_overlap: false,
    });
    assert!(!is_standard_2d_row_col_dot(&dot_dual));
    let mut dot_rank1_lhs = std_dot.clone();
    dot_rank1_lhs.attrs.input_shapes = vec![
        mk_sh(ElementType::F32, &[8]),
        mk_sh(ElementType::F32, &[6, 8]),
    ];
    assert!(!is_standard_2d_row_col_dot(&dot_rank1_lhs));
    let mut dot_rank1_in = std_dot.clone();
    dot_rank1_in.attrs.input_shapes = vec![
        mk_sh(ElementType::F32, &[8, 6]),
        mk_sh(ElementType::F32, &[6]),
    ];
    assert!(!is_standard_2d_row_col_dot(&dot_rank1_in));
    let mut dot_rank1_out = std_dot.clone();
    dot_rank1_out.attrs.output_shape = Some(mk_sh(ElementType::F32, &[8]));
    assert!(!is_standard_2d_row_col_dot(&dot_rank1_out));

    let mut rw_none = std_dot.clone();
    rw_none.attrs.output_shape = None;
    rewrite_bundle_leading_rows_2d(&mut rw_none, 8, 4);
    let mut rw_mismatch = std_dot;
    rw_mismatch.attrs.output_shape = Some(mk_sh(ElementType::F32, &[16, 8]));
    rewrite_bundle_leading_rows_2d(&mut rw_mismatch, 8, 4);

    // Slice arity != 1, limits len != 2, empty ranges (`rl <= rs`, `cl <= cs`), 1D slice out_sh:
    let mut sl_bad_ar = vec![build_slice(0, 0, 1, 8, 8, 1)];
    for b in &mut sl_bad_ar {
        b.operand_slots = vec![0, 1];
    }
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut sl_bad_ar, &[1]),
        0
    );
    let mut sl_bad_lim = vec![build_slice(0, 0, 1, 8, 8, 1)];
    for b in &mut sl_bad_lim {
        b.attrs.slice_limits = vec![4];
    }
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut sl_bad_lim, &[1]),
        0
    );
    for (lims, out_d) in [
        (vec![0_usize, 4_usize], vec![4_i64, 4_i64]),
        (vec![4, 0], vec![4, 4]),
        (vec![4, 4], vec![16]),
    ] {
        let mut sl_e = vec![build_slice(0, 0, 1, 8, 8, 1)];
        for b in &mut sl_e {
            b.attrs.slice_starts = vec![0, 0];
            b.attrs.slice_limits = lims.clone();
            b.attrs.output_shape = Some(mk_sh(ElementType::F32, &out_d));
        }
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut sl_e, &[1]),
            0
        );
    }

    // Ordering (`i >= upper_idx`) and multi-use (`use_counts > 1`) rejections on passthrough, AR, and dot2,
    // AR arity != 1, dot2 with fused_dag, and `r1 > mf` / `c1 > nf` bounds:
    let mut rev_pt = vec![
        build_slice(0, 1, 2, 8, 8, 1),
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[8, 8])),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut rev_pt, &[2]),
        0
    );
    let mut rev_ar = vec![build_slice(0, 1, 2, 8, 8, 1), build_ar(1, 0, 1, 8, 8)];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut rev_ar, &[2]),
        0
    );
    let mut ar_ar2 = vec![build_ar(0, 0, 1, 8, 8), build_slice(1, 1, 2, 8, 8, 1)];
    for b in ar_ar2.iter_mut().take(1) {
        b.operand_slots = vec![0, 0];
    }
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut ar_ar2, &[2]),
        0
    );
    let mut rev_dot = vec![
        build_ar(0, 1, 2, 8, 8),
        mk_dot2d(1, 0, 0, 1, 8, 6, 8),
        build_slice(2, 2, 3, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut rev_dot, &[3]),
        0
    );

    let mut dot_with_dag = vec![
        mk_dot2d(0, 0, 1, 2, 8, 6, 8),
        build_ar(1, 2, 3, 8, 8),
        build_slice(2, 3, 4, 8, 8, 1),
    ];
    for b in dot_with_dag.iter_mut().take(1) {
        b.attrs.fused_dag = Some(FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(0),
            output_elems: 64,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: Vec::new(),
            ops: Vec::new(),
        });
    }
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut dot_with_dag, &[4]),
        0
    );

    for bad_lims in [vec![9_usize, 4_usize], vec![4, 9]] {
        let mut oob_sl = vec![
            mk_dot2d(0, 0, 1, 2, 8, 6, 8),
            build_ar(1, 2, 3, 8, 8),
            build_slice(2, 3, 4, 8, 8, 1),
        ];
        for b in oob_sl.iter_mut().skip(2) {
            b.attrs.slice_limits = bad_lims.clone();
        }
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut oob_sl, &[4]),
            0
        );
    }

    // Upstream dot1 with `SPMDShardToFullShape` passthrough (line 1602), mismatched dot1 shape (`L1563 F`),
    // non-elementwise op (`L1607 is_elem F`), wrong intermediate shape (`L1607 out_ok F`), and live-out intermediate:
    let mut tp_with_pt_and_mismatch_d0 = vec![
        mk_dot2d(0, 0, 1, 9, 4, 4, 4),
        mk_dot2d(1, 0, 1, 3, 8, 4, 6),
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("Sharding"),
                input_shapes: vec![mk_sh(ElementType::F32, &[8, 6])],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                ..InstructionAttrs::default()
            },
        },
        mk_dot2d(3, 4, 2, 5, 8, 6, 8),
        build_ar(4, 5, 6, 8, 8),
        build_slice(5, 6, 7, 8, 8, 1),
    ];
    let mut tp_inter_live_out = vec![
        mk_dot2d(0, 0, 1, 3, 8, 4, 6),
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::NegF32,
            operand_slots: vec![3],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                ..InstructionAttrs::default()
            },
        },
        mk_dot2d(2, 3, 2, 5, 8, 6, 8),
        build_ar(3, 5, 6, 8, 8),
        build_slice(4, 6, 7, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_inter_live_out, &[7]),
        1
    );
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_with_pt_and_mismatch_d0, &[7]),
        1
    );
    let mut tp_unconnected_dot1 = vec![
        mk_dot2d(0, 0, 1, 9, 8, 4, 6),
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                input_shapes: vec![mk_sh(ElementType::F32, &[32, 6])],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                ..InstructionAttrs::default()
            },
        },
        mk_dot2d(2, 3, 2, 5, 8, 6, 8),
        build_ar(3, 5, 6, 8, 8),
        build_slice(4, 6, 7, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_unconnected_dot1, &[7]),
        1
    );
    let mut tp_bad_inter_op = vec![
        mk_dot2d(0, 0, 1, 3, 8, 4, 6),
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Transpose,
            operand_slots: vec![3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                ..InstructionAttrs::default()
            },
        },
        mk_dot2d(2, 4, 2, 5, 8, 6, 8),
        build_ar(3, 5, 6, 8, 8),
        build_slice(4, 6, 7, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_bad_inter_op, &[7]),
        1
    );
    let mut tp_bad_inter_sh = vec![
        mk_dot2d(0, 0, 1, 3, 8, 4, 6),
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::NegF32,
            operand_slots: vec![3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[4, 6])),
                ..InstructionAttrs::default()
            },
        },
        mk_dot2d(2, 3, 2, 5, 8, 6, 8),
        build_ar(3, 5, 6, 8, 8),
        build_slice(4, 6, 7, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_bad_inter_sh, &[7]),
        1
    );
    let mut tp_disjoint_rhs_shard = vec![
        mk_dot2d(0, 0, 1, 3, 8, 4, 6),
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![2],
            output_slot: 8,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDFullToShardShape"),
                input_shapes: vec![mk_sh(ElementType::F32, &[24, 8])],
                output_shape: Some(mk_sh(ElementType::F32, &[6, 8])),
                ..InstructionAttrs::default()
            },
        },
        mk_dot2d(2, 3, 8, 5, 8, 6, 8),
        build_ar(3, 5, 6, 8, 8),
        build_slice(4, 6, 7, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_disjoint_rhs_shard, &[7]),
        1
    );
    let mut tp_ext_cone_leak = vec![
        mk_dot2d(0, 0, 1, 3, 8, 4, 6),
        mk_dot2d(1, 3, 2, 5, 8, 6, 8),
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::NegF32,
            operand_slots: vec![3],
            output_slot: 9,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                ..InstructionAttrs::default()
            },
        },
        build_ar(3, 5, 6, 8, 8),
        build_slice(4, 6, 7, 8, 8, 1),
    ];
    assert_eq!(
        push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_ext_cone_leak, &[7]),
        1
    );
    let mut non_2d_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::NegF32,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, &[8])],
            output_shape: Some(mk_sh(ElementType::F32, &[8])),
            ..InstructionAttrs::default()
        },
    };
    rewrite_bundle_leading_rows_2d(&mut non_2d_bundle, 8, 1);
    assert_eq!(
        non_2d_bundle.attrs.output_shape.map(|s| s.dims),
        Some(vec![8])
    );

    // Cover pre-quantized `F8E4M3Fn -> F32` LHS `Convert` folding (`rank2_dot_contraction.rs:659`)
    let e4m3_lhs_sh = mk_sh(ElementType::F8E4M3Fn, &[4, 4]);
    let f32_mat_sh = mk_sh(ElementType::F32, &[4, 4]);
    let mut e4_lhs_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![0],
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![e4m3_lhs_sh],
                output_shape: Some(f32_mat_sh.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![10, 1],
            output_slot: 12,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f32_mat_sh.clone(), f32_mat_sh.clone()],
                output_shape: Some(f32_mat_sh),
                dot_lhs_contracting_dims: vec![1],
                dot_rhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
        },
    ];
    assert_eq!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut e4_lhs_bundles,
            &[12],
            true,
            TpuGeneration::V6e,
        ),
        1
    );
    assert_eq!(
        e4_lhs_bundles.last().map(|b| b.attrs.lhs_cast_fold),
        Some(crate::types::DotOperandCastFoldKind::Fp8E4m3ToBf16Pair)
    );
}
