//! Large `>= 262_144` parallel binary/compare/select, strided byte slice, and 32-bit int tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_eval_large_parallel_alu_and_strided_byte_slice_branches() {
    // Cover large parallel (`>= 262_144`) zero-f64/zero-i128 binary, broadcast, compare, and select paths:
    let par_n = 262_144_usize;
    let big_f32 = vec![0_u8; par_n * 4];
    let one_f32 = 2.0_f32.to_le_bytes();
    for f_op in [
        TpuOpCode::AddF32,
        TpuOpCode::AddS32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::DivF32,
        TpuOpCode::Rem,
        TpuOpCode::MaxF32,
        TpuOpCode::MinF32,
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(f_op, ElementType::F32, &big_f32, &one_f32).len(),
            par_n * 4
        );
    }
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(TpuOpCode::AddF32, ElementType::F32, &one_f32, &big_f32)
            .len(),
        par_n * 4
    );
    assert_eq!(
        SimulatedTpuHal::try_eval_large_parallel_binary_op(
            TpuOpCode::Pow,
            ElementType::F32,
            &big_f32,
            &one_f32
        ),
        None
    );
    assert_eq!(
        SimulatedTpuHal::try_eval_large_parallel_binary_op(
            TpuOpCode::AddF32,
            ElementType::F32,
            &[0_u8; 3],
            &big_f32
        ),
        None
    );
    assert_eq!(
        SimulatedTpuHal::try_eval_large_parallel_binary_op(
            TpuOpCode::AddF32,
            ElementType::F32,
            &[0_u8; 8],
            &big_f32
        ),
        None
    );
    assert_eq!(
        SimulatedTpuHal::try_eval_large_parallel_binary_op(
            TpuOpCode::AddF32,
            ElementType::F32,
            &big_f32,
            &[0_u8; 8]
        ),
        None
    );
    assert_eq!(
        SimulatedTpuHal::try_eval_large_parallel_binary_op(
            TpuOpCode::AddF32,
            ElementType::F32,
            &[],
            &big_f32
        ),
        None
    );
    assert_eq!(
        SimulatedTpuHal::try_eval_large_parallel_binary_op(
            TpuOpCode::AddF32,
            ElementType::F32,
            &big_f32,
            &[]
        ),
        None
    );

    let one_s32 = 3_i32.to_le_bytes();
    let zero_s32 = 0_i32.to_le_bytes();
    for i_op in [
        TpuOpCode::AddF32,
        TpuOpCode::AddS32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::Rem,
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(i_op, ElementType::S32, &big_f32, &one_s32).len(),
            par_n * 4
        );
    }
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(TpuOpCode::Rem, ElementType::S32, &one_s32, &big_f32).len(),
        par_n * 4
    );
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(TpuOpCode::Rem, ElementType::S32, &big_f32, &zero_s32)
            .len(),
        par_n * 4
    );

    let big_pred = vec![1_u8; par_n];
    for p_op in [TpuOpCode::And, TpuOpCode::Or, TpuOpCode::XorBytes] {
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(p_op, ElementType::Pred, &big_pred, &[0_u8]).len(),
            par_n
        );
    }
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(TpuOpCode::And, ElementType::Pred, &[1_u8], &big_pred)
            .len(),
        par_n
    );
    for bad_pred in [
        (&[][..], &big_pred[..]),
        (&big_pred[..], &[][..]),
        (&[1_u8; 2][..], &big_pred[..]),
        (&big_pred[..], &[1_u8; 2][..]),
    ] {
        assert_eq!(
            SimulatedTpuHal::try_eval_large_parallel_binary_op(
                TpuOpCode::And,
                ElementType::Pred,
                bad_pred.0,
                bad_pred.1
            ),
            None
        );
    }

    let par_dim = i64::try_from(par_n).unwrap_or(262_144);
    let mk_test_1d_sh = |et: ElementType, len: i64| Shape {
        element_type: et,
        dims: vec![len],
        dynamic_dims: vec![false],
        layout: MemoryLayout::default_tpu_tiled(1),
    };
    let bcast_big_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::BroadcastInDim,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![mk_test_1d_sh(ElementType::F32, 1)],
            output_shape: Some(mk_test_1d_sh(ElementType::F32, par_dim)),
            broadcast_dims: vec![0],
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&bcast_big_bundle, ElementType::F32, &[&one_f32])
            .len(),
        par_n * 4
    );

    let sh_s32_par = mk_test_1d_sh(ElementType::S32, par_dim);
    let sh_s32_1 = mk_test_1d_sh(ElementType::S32, 1);
    let sh_pred_par = mk_test_1d_sh(ElementType::Pred, par_dim);
    for (c_opc, c_dir, lhs_b, rhs_b) in [
        (TpuOpCode::CompareEq, "NE", &big_f32[..], &one_s32[..]),
        (TpuOpCode::CompareEq, "LE", &one_s32[..], &big_f32[..]),
        (TpuOpCode::CompareEq, "GE", &big_f32[..], &big_f32[..]),
        (TpuOpCode::CompareEq, "LT", &big_f32[..], &one_s32[..]),
        (TpuOpCode::CompareEq, "GT", &big_f32[..], &one_s32[..]),
        (TpuOpCode::CompareEq, "EQ", &big_f32[..], &one_s32[..]),
        (TpuOpCode::CompareEq, "", &big_f32[..], &one_s32[..]),
        (TpuOpCode::CompareLt, "", &big_f32[..], &one_s32[..]),
        (TpuOpCode::CompareGt, "", &big_f32[..], &one_s32[..]),
    ] {
        let cb = TpuInstructionBundle {
            pc_offset: 0,
            opcode: c_opc,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_s32_par.clone(), sh_s32_1.clone()],
                output_shape: Some(sh_pred_par.clone()),
                comparison_direction: String::from(c_dir),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&cb, ElementType::Pred, &[lhs_b, rhs_b]).len(),
            par_n
        );
    }
    // Guard checks on large S32->Pred compare (`n0 == 0`, `n1 == 0`, mismatched `n0`/`n1`, odd byte len)
    for bad_pair in [[&[][..], &[][..]], [&[0_u8; 8][..], &[0_u8; 3][..]]] {
        let cb_bad = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_s32_1.clone(), sh_s32_1.clone()],
                output_shape: Some(mk_test_1d_sh(ElementType::Pred, 2)),
                ..InstructionAttrs::default()
            },
        };
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(&cb_bad, ElementType::Pred, &bad_pair);
    }

    // Large parallel Select (`c` vector & scalar, `t` vector & scalar, `f` vector & scalar)
    let mut alt_pred = big_pred;
    if let Some(p0) = alt_pred.first_mut() {
        *p0 = 0;
    }
    assert_eq!(
        SimulatedTpuHal::eval_select_or_clamp(
            TpuOpCode::Select,
            ElementType::S32,
            &[&alt_pred, &big_f32, &big_f32]
        )
        .len(),
        par_n * 4
    );
    assert_eq!(
        SimulatedTpuHal::eval_select_or_clamp(
            TpuOpCode::Select,
            ElementType::S32,
            &[&[1_u8], &one_s32, &big_f32]
        )
        .len(),
        par_n * 4
    );
    assert_eq!(
        SimulatedTpuHal::eval_select_or_clamp(
            TpuOpCode::Select,
            ElementType::S32,
            &[&[0_u8], &big_f32, &one_s32]
        )
        .len(),
        par_n * 4
    );
    // Parallel `Reshape`/`BitcastConvert` slab copy (`>= 1 MiB`, `< 1 MiB`, and zero-pad tail)
    let reshape_big = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Reshape,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&reshape_big, ElementType::F32, &[&big_f32]).len(),
        big_f32.len()
    );
    let bitcast_pad = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::BitcastConvert,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            output_shape: Some(mk_test_1d_sh(ElementType::F32, 4)),
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&bitcast_pad, ElementType::F32, &[&one_f32]).len(),
        16
    );
    // Large `Pred -> Pred` parallel comparisons across all directions + scalar broadcast + fallback guards
    let sh_pred_1 = mk_test_1d_sh(ElementType::Pred, 1);
    for (p_opc, p_dir, p_lhs, p_rhs) in [
        (TpuOpCode::CompareEq, "NE", &alt_pred[..], &[1_u8][..]),
        (TpuOpCode::CompareEq, "LE", &[0_u8][..], &alt_pred[..]),
        (TpuOpCode::CompareEq, "GE", &alt_pred[..], &alt_pred[..]),
        (TpuOpCode::CompareEq, "LT", &alt_pred[..], &[1_u8][..]),
        (TpuOpCode::CompareEq, "GT", &alt_pred[..], &[0_u8][..]),
        (TpuOpCode::CompareEq, "EQ", &alt_pred[..], &[1_u8][..]),
        (TpuOpCode::CompareEq, "", &alt_pred[..], &[1_u8][..]),
        (TpuOpCode::CompareLt, "", &alt_pred[..], &[1_u8][..]),
        (TpuOpCode::CompareGt, "", &alt_pred[..], &[0_u8][..]),
    ] {
        let pb = TpuInstructionBundle {
            pc_offset: 0,
            opcode: p_opc,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_pred_par.clone(), sh_pred_1.clone()],
                output_shape: Some(sh_pred_par.clone()),
                comparison_direction: String::from(p_dir),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&pb, ElementType::Pred, &[p_lhs, p_rhs]).len(),
            par_n
        );
    }
    for bad_pred_pair in [
        [&alt_pred[..], &[][..]],
        [&[][..], &alt_pred[..]],
        [&alt_pred[..], &[1_u8, 0_u8][..]],
        [&[1_u8][..], &[0_u8][..]],
    ] {
        let pb_fallback = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_pred_1.clone(), sh_pred_1.clone()],
                output_shape: Some(sh_pred_1.clone()),
                ..InstructionAttrs::default()
            },
        };
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &pb_fallback,
            ElementType::Pred,
            &bad_pred_pair,
        );
    }
    let pb_pred_to_f32 = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CompareEq,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_pred_1.clone(), sh_pred_1],
            output_shape: Some(mk_test_1d_sh(ElementType::F32, 1)),
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &pb_pred_to_f32,
            ElementType::F32,
            &[&[1_u8], &[1_u8]]
        )
        .len(),
        4
    );
    // Additional fallback guard branches for `check_parallel_32bit_pair`, `BroadcastInDim`, `CompareEq`, and `Select`
    assert!(
        SimulatedTpuHal::try_eval_large_parallel_binary_op(
            TpuOpCode::AddF32,
            ElementType::F32,
            &one_f32,
            &[1_u8, 2, 3],
        )
        .is_none()
    );
    let bcast_small_splat = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::BroadcastInDim,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![mk_test_1d_sh(ElementType::F32, 1)],
            output_shape: Some(mk_test_1d_sh(ElementType::F32, 4)),
            broadcast_dims: vec![0],
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&bcast_small_splat, ElementType::F32, &[&one_f32])
            .len(),
        16
    );
    let cb_non_pred = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CompareEq,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_s32_1.clone(), sh_s32_1],
            output_shape: Some(mk_test_1d_sh(ElementType::F32, 1)),
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &cb_non_pred,
            ElementType::F32,
            &[&one_s32, &one_s32]
        )
        .len(),
        4
    );
    let _ = SimulatedTpuHal::eval_select_or_clamp(
        TpuOpCode::Select,
        ElementType::S32,
        &[&[1_u8, 0_u8], &big_f32, &big_f32],
    );
    let _ = SimulatedTpuHal::eval_select_or_clamp(
        TpuOpCode::Select,
        ElementType::S32,
        &[&[1_u8], &[1_u8, 2, 3], &[0_u8; 4]],
    );

    // Cover `try_eval_strided_byte_slice`, `F32 -> Pred` parallel `Compare*`, and `Sharding` CustomCall
    let sh_3d = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 3, 4],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let raw_3d = vec![7_u8; 24 * 4];
    for stride_last in [1_usize, 2_usize] {
        let sl_b = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_3d.clone()],
                output_shape: Some(mk_test_1d_sh(ElementType::F32, 8)),
                slice_starts: vec![0, 0, 0],
                slice_limits: vec![2, 2, 4],
                slice_strides: vec![1, 1, stride_last],
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&sl_b, ElementType::F32, &[&raw_3d]).len(),
            (16 / stride_last) * 4
        );
    }
    // Empty `out_count == 0` slice + fallback guards (`in_et != out_et`, `S4`, 0-D, short `b0`)
    let sl_zero = InstructionAttrs {
        slice_starts: vec![2, 0, 0],
        slice_limits: vec![2, 2, 2],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::try_eval_strided_byte_slice(
            ElementType::F32,
            ElementType::F32,
            &sh_3d,
            &raw_3d,
            &sl_zero,
        ),
        Some(Vec::new())
    );
    assert!(
        SimulatedTpuHal::try_eval_strided_byte_slice(
            ElementType::F32,
            ElementType::Bf16,
            &sh_3d,
            &raw_3d,
            &sl_zero,
        )
        .is_none()
    );
    assert!(
        SimulatedTpuHal::try_eval_strided_byte_slice(
            ElementType::S4,
            ElementType::S4,
            &Shape {
                element_type: ElementType::S4,
                dims: vec![4],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            },
            &[0_u8; 4],
            &sl_zero,
        )
        .is_none()
    );
    assert!(
        SimulatedTpuHal::try_eval_strided_byte_slice(
            ElementType::F32,
            ElementType::F32,
            &Shape {
                element_type: ElementType::F32,
                dims: Vec::new(),
                dynamic_dims: Vec::new(),
                layout: MemoryLayout::default_tpu_tiled(0),
            },
            &raw_3d,
            &sl_zero,
        )
        .is_none()
    );
    assert!(
        SimulatedTpuHal::try_eval_strided_byte_slice(
            ElementType::F32,
            ElementType::F32,
            &sh_3d,
            &[0_u8; 4],
            &sl_zero,
        )
        .is_none()
    );

    let par_n_i64 = i64::try_from(par_n).unwrap_or(0);
    let sh_f32_big = mk_test_1d_sh(ElementType::F32, par_n_i64);
    let sh_pred_big = mk_test_1d_sh(ElementType::Pred, par_n_i64);
    let sh_f32_1 = mk_test_1d_sh(ElementType::F32, 1);
    let varied_f32: Vec<u8> = (0..par_n)
        .flat_map(|i| match i % 3 {
            0 => 0.0_f32.to_le_bytes(),
            1 => 1.0_f32.to_le_bytes(),
            _ => 2.0_f32.to_le_bytes(),
        })
        .collect();
    for (cop, cdir) in [
        (TpuOpCode::CompareEq, "NE"),
        (TpuOpCode::CompareEq, "LE"),
        (TpuOpCode::CompareEq, "GE"),
        (TpuOpCode::CompareEq, "LT"),
        (TpuOpCode::CompareEq, "GT"),
        (TpuOpCode::CompareEq, "EQ"),
        (TpuOpCode::CompareEq, ""),
        (TpuOpCode::CompareLt, ""),
        (TpuOpCode::CompareGt, ""),
    ] {
        let cb_f32 = TpuInstructionBundle {
            pc_offset: 0,
            opcode: cop,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_f32_big.clone(), sh_f32_big.clone()],
                output_shape: Some(sh_pred_big.clone()),
                comparison_direction: String::from(cdir),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &cb_f32,
                ElementType::Pred,
                &[&varied_f32, &one_f32],
            )
            .len(),
            par_n
        );
    }
    let cb_f32_lhs1 = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CompareEq,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_f32_1, sh_f32_big.clone()],
            output_shape: Some(sh_pred_big.clone()),
            comparison_direction: String::from("EQ"),
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &cb_f32_lhs1,
            ElementType::Pred,
            &[&one_f32, &big_f32],
        )
        .len(),
        par_n
    );
    let cb_f32_full = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CompareEq,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_f32_big.clone(), sh_f32_big],
            output_shape: Some(sh_pred_big),
            comparison_direction: String::from("EQ"),
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &cb_f32_full,
            ElementType::Pred,
            &[&big_f32, &big_f32],
        )
        .len(),
        par_n
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::CompareEq,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![
                        mk_test_1d_sh(ElementType::F32, 1),
                        mk_test_1d_sh(ElementType::F32, 1),
                    ],
                    output_shape: Some(mk_test_1d_sh(ElementType::F32, 1)),
                    ..InstructionAttrs::default()
                },
            },
            ElementType::F32,
            &[&one_f32, &one_f32],
        )
        .len(),
        4
    );
    let cc_sharding = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("Sharding"),
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&cc_sharding, ElementType::F32, &[&one_f32]),
        one_f32
    );

    // Cover all 32-bit `U32`/`S32` fast-path branches and fallbacks in `eval_integer_binary_op`
    let u4 = |v: u32| v.to_le_bytes().to_vec();
    let i4 = |v: i32| v.to_le_bytes().to_vec();
    let u8x2 = |a: u32, b: u32| [a.to_le_bytes(), b.to_le_bytes()].concat();
    let i8x2 = |a: i32, b: i32| [a.to_le_bytes(), b.to_le_bytes()].concat();
    // Fallbacks: non-32-bit, empty `b0`, empty `b1`, unaligned `b0`, unaligned `b1`, non-fast opcode
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::AddS32,
            ElementType::U8,
            &[1, 2, 3, 4],
            &[1, 1, 1, 1]
        ),
        vec![2, 3, 4, 5]
    );
    let _ =
        SimulatedTpuHal::eval_integer_binary_op(TpuOpCode::AddS32, ElementType::U32, &[], &u4(1));
    let _ =
        SimulatedTpuHal::eval_integer_binary_op(TpuOpCode::AddS32, ElementType::U32, &u4(1), &[]);
    let _ = SimulatedTpuHal::eval_integer_binary_op(
        TpuOpCode::AddS32,
        ElementType::U32,
        &[1, 2, 3],
        &u4(1),
    );
    let _ = SimulatedTpuHal::eval_integer_binary_op(
        TpuOpCode::AddS32,
        ElementType::U32,
        &u4(1),
        &[1, 2, 3],
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::Concatenate,
            ElementType::U32,
            &u4(1),
            &u4(2)
        ),
        u8x2(1, 2)
    );
    // Fast-path arithmetic, bitwise, scalar-to-vector broadcast (`b0` 1->2 and `b1` 1->2), shifts & rem
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::AddF32,
            ElementType::U32,
            &u4(10),
            &u8x2(3, 5)
        ),
        u8x2(13, 15)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::AddS32,
            ElementType::S32,
            &i8x2(10, -4),
            &i4(3)
        ),
        i8x2(13, -1)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::SubF32,
            ElementType::U32,
            &u4(9),
            &u4(4)
        ),
        u4(5)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::MulF32,
            ElementType::U32,
            &u4(6),
            &u4(7)
        ),
        u4(42)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::And,
            ElementType::U32,
            &u4(0xF0),
            &u4(0x3C)
        ),
        u4(0x30)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::Or,
            ElementType::U32,
            &u4(0xF0),
            &u4(0x0F)
        ),
        u4(0xFF)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::XorBytes,
            ElementType::U32,
            &u4(0xFF),
            &u4(0x0F)
        ),
        u4(0xF0)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::ShiftLeft,
            ElementType::U32,
            &u8x2(3, 3),
            &u8x2(2, 32)
        ),
        u8x2(12, 0)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::ShiftLeft,
            ElementType::S32,
            &i8x2(3, 3),
            &i8x2(2, -1)
        ),
        i8x2(12, 0)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::ShiftRightLogical,
            ElementType::U32,
            &u8x2(16, 16),
            &u8x2(2, 33)
        ),
        u8x2(4, 0)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::ShiftRightLogical,
            ElementType::S32,
            &i8x2(16, 16),
            &i8x2(2, -2)
        ),
        i8x2(4, 0)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::ShiftRightArithmetic,
            ElementType::U32,
            &u8x2(16, 16),
            &u8x2(2, 40)
        ),
        u8x2(4, 0)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::ShiftRightArithmetic,
            ElementType::S32,
            &[-16_i32, -16, 16, -16].map(i32::to_le_bytes).concat(),
            &[2_i32, 35, 35, -1].map(i32::to_le_bytes).concat()
        ),
        [-4_i32, -1, 0, 0].map(i32::to_le_bytes).concat()
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::Rem,
            ElementType::U32,
            &u8x2(17, 17),
            &u8x2(5, 0)
        ),
        u8x2(2, 17)
    );
    assert_eq!(
        SimulatedTpuHal::eval_integer_binary_op(
            TpuOpCode::Rem,
            ElementType::S32,
            &i8x2(-17, i32::MIN),
            &i8x2(5, -1)
        ),
        i8x2(-2, 0)
    );
    // Cover `eval_single_int_binary` non-32-bit (`S16`) shift & sign-extension branches,
    // non-byte-aligned / short-buffer `Slice` fallback, and 2D `Iota` (`inner_stride > 1`)
    let s16_4 = [-16_i16, -16, 16, -16].map(i16::to_le_bytes).concat();
    let sh_s16 = [2_i16, 20, 20, -1].map(i16::to_le_bytes).concat();
    for op in [
        TpuOpCode::ShiftLeft,
        TpuOpCode::ShiftRightArithmetic,
        TpuOpCode::ShiftRightLogical,
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_integer_binary_op(op, ElementType::S16, &s16_4, &sh_s16).len(),
            8
        );
    }
    let sh_s4_4 = Shape {
        element_type: ElementType::S4,
        dims: vec![4],
        dynamic_dims: vec![false],
        layout: MemoryLayout::default_tpu_tiled(1),
    };
    let slice_s4 = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Slice,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_s4_4],
            output_shape: Some(Shape {
                element_type: ElementType::S4,
                dims: vec![1],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }),
            slice_starts: vec![1],
            slice_limits: vec![3],
            slice_strides: vec![2],
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &slice_s4,
            ElementType::S4,
            &[&[0x31, 0x75, 0x42, 0x10]]
        )
        .len(),
        1
    );
    let slice_short_f32 = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Slice,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![mk_test_1d_sh(ElementType::F32, 4)],
            output_shape: Some(mk_test_1d_sh(ElementType::F32, 1)),
            slice_starts: vec![1],
            slice_limits: vec![3],
            slice_strides: vec![2],
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&slice_short_f32, ElementType::F32, &[&[0_u8; 8]])
            .len(),
        4
    );
    let iota_2d_sh = Shape {
        element_type: ElementType::S32,
        dims: vec![2, 2],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let iota_2d = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Iota,
        operand_slots: Vec::new(),
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            output_shape: Some(iota_2d_sh.clone()),
            iota_dim: 0,
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&iota_2d, ElementType::S32, &[]),
        [0_i32, 0, 1, 1].map(i32::to_le_bytes).concat()
    );
    let mut iota_2d_u32 = iota_2d;
    iota_2d_u32.attrs.iota_dim = 1;
    iota_2d_u32.attrs.output_shape = Some(Shape {
        element_type: ElementType::U32,
        ..iota_2d_sh.clone()
    });
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&iota_2d_u32, ElementType::U32, &[]).len(),
        16
    );
    let iota_2d_f32 = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Iota,
        operand_slots: Vec::new(),
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            output_shape: Some(Shape {
                element_type: ElementType::F32,
                ..iota_2d_sh
            }),
            iota_dim: 0,
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&iota_2d_f32, ElementType::F32, &[]).len(),
        16
    );
}
