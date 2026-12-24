//! Exhaustive Phase 8 dtype/op evaluator and `StridedReductionPlan` schedule tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::{InstructionAttrs, TpuInstructionBundle};

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase8_eval_all_ops_dtypes_and_multi_output_exhaustive() {
    let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
        element_type: et,
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
        dims,
    };
    let mk_bundle = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
        pc_offset: 0,
        opcode,
        sync_flag_id: 0,
        operand_slots: vec![0, 1],
        output_slot: 2,
        attrs,
    };

    // 1. Float RngBitGenerator + unary Sort/TopK (lines 958..965)
    let f_seed = ElementType::F32.pack_from_f64_slice(&[7.0, 2.0]);
    for uop in [TpuOpCode::RngBitGenerator, TpuOpCode::Sort, TpuOpCode::TopK] {
        assert_eq!(
            SimulatedTpuHal::eval_unary_op(uop, ElementType::F32, &f_seed).len(),
            8
        );
    }

    // 2. eval_dot_general F64 path (1206..1209) & Pad with interior dilation
    let f64_dot = SimulatedTpuHal::eval_dot_general(
        ElementType::F64,
        &[1.0, 2.0, 3.0, 4.0],
        &[1.0, 0.0, 0.0, 1.0],
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F64, vec![2, 2]),
                mk_sh(ElementType::F64, vec![2, 2]),
            ],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(f64_dot.len(), 32);
    let pad_in = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let pad_val = ElementType::F32.pack_from_f64_slice(&[-9.0]);
    let pad_b = mk_bundle(
        TpuOpCode::Pad,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![4]),
                mk_sh(ElementType::F32, vec![]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![7])),
            pad_edge_low: vec![0],
            pad_edge_high: vec![0],
            pad_interior: vec![1],
            ..InstructionAttrs::default()
        },
    );
    let pad_out =
        SimulatedTpuHal::eval_bundle_with_attrs(&pad_b, ElementType::F32, &[&pad_in, &pad_val]);
    assert_eq!(pad_out.len(), 28);

    // 3. Reduce N-D & 1-D with And / Min / Product (1329..1366 & 2860..2875)
    let pred_in = ElementType::Pred.pack_from_f64_slice(&[1.0, 0.0, 1.0, 1.0]);
    for (op, et) in [
        (TpuOpCode::And, ElementType::Pred),
        (TpuOpCode::Or, ElementType::S32),
        (TpuOpCode::ReduceMin, ElementType::F32),
        (TpuOpCode::ReduceSumF32, ElementType::F32),
    ] {
        let bundle_matrix = mk_bundle(
            op,
            InstructionAttrs {
                input_shapes: vec![mk_sh(et, vec![2, 2])],
                output_shape: Some(mk_sh(et, vec![2])),
                reduce_dims: vec![1],
                reduce_op_kind: CollectiveReductionOp::Product,
                ..InstructionAttrs::default()
            },
        );
        let raw_in = et.pack_from_f64_slice(&[1.0, 0.0, 1.0, 1.0]);
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(&bundle_matrix, et, &[&raw_in]);
        let bundle_vector = mk_bundle(
            op,
            InstructionAttrs {
                reduce_op_kind: CollectiveReductionOp::Product,
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(&bundle_vector, et, &[&pred_in]);
    }

    // 4. Integer shift overflow (<0, >=32 on pos & neg) & integer Concatenate/Gather/DynamicSlice (1483..1564)
    let i_lhs = ElementType::S32.pack_from_i128_slice(&[-8, 8, -4, 4]);
    let i_rhs = ElementType::S32.pack_from_i128_slice(&[-1, 32, 35, 2]);
    for sh_op in [
        TpuOpCode::ShiftLeft,
        TpuOpCode::ShiftRightArithmetic,
        TpuOpCode::ShiftRightLogical,
        TpuOpCode::Concatenate,
        TpuOpCode::Gather,
        TpuOpCode::DynamicSlice,
    ] {
        let _ = SimulatedTpuHal::eval_integer_binary_op(sh_op, ElementType::S32, &i_lhs, &i_rhs);
    }

    // 5. Float binary And / Or / XorBytes / CompareEq / CompareLt / CompareGt & Concatenate 0-D + S32 N-D
    let f_lhs = ElementType::F32.pack_from_f64_slice(&[3.0, 1.0]);
    let f_rhs = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0]);
    for bop in [
        TpuOpCode::And,
        TpuOpCode::Or,
        TpuOpCode::XorBytes,
        TpuOpCode::CompareEq,
        TpuOpCode::CompareLt,
        TpuOpCode::CompareGt,
    ] {
        let _ = SimulatedTpuHal::eval_binary_op(bop, ElementType::F32, &f_lhs, &f_rhs);
    }
    let _ = SimulatedTpuHal::eval_reduce_with_attrs(
        TpuOpCode::And,
        ElementType::F32,
        &[1.0, 0.0, 1.0, 1.0],
        &InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2])],
            reduce_dims: vec![1],
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_concatenate_nd(
        ElementType::F32,
        ElementType::F32,
        &[&f_lhs, &f_rhs],
        &InstructionAttrs {
            output_shape: Some(mk_sh(ElementType::F32, vec![])),
            ..InstructionAttrs::default()
        },
    );
    let s_a = ElementType::S32.pack_from_i128_slice(&[1, 2]);
    let s_b = ElementType::S32.pack_from_i128_slice(&[3, 4]);
    let _ = SimulatedTpuHal::eval_concatenate_nd(
        ElementType::S32,
        ElementType::S32,
        &[&s_a, &s_b],
        &InstructionAttrs {
            concat_dim: 0,
            input_shapes: vec![
                mk_sh(ElementType::S32, vec![2]),
                mk_sh(ElementType::S32, vec![2]),
            ],
            output_shape: Some(mk_sh(ElementType::S32, vec![4])),
            ..InstructionAttrs::default()
        },
    );

    // 6. ReduceWindow with pad_edge_low, pad_edge_high (`shifted / b_dil >= in_ext`), Min & Product
    let rw_vals = vec![1.0, 2.0, 3.0, 4.0];
    for rkind in [CollectiveReductionOp::Min, CollectiveReductionOp::Product] {
        let _ = SimulatedTpuHal::eval_reduce_window_nd(
            ElementType::F32,
            &rw_vals,
            Some(2.0),
            &InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                output_shape: Some(mk_sh(ElementType::F32, vec![5])),
                window_dims: vec![2],
                window_strides: vec![1],
                pad_edge_low: vec![1],
                pad_edge_high: vec![3],
                lhs_dilation: vec![2],
                rhs_dilation: vec![2],
                reduce_op_kind: rkind,
                ..InstructionAttrs::default()
            },
        );
    }

    // 7. Gather N-D (start_index_map-only, operand_batching_dims-only, no output_shape, >=2D fallback)
    let g_mat = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    let g_idx = ElementType::S32.pack_from_i128_slice(&[2, 0, 1, 2]);
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&g_mat, &g_idx],
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 3]),
                mk_sh(ElementType::S32, vec![2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
            gather_start_index_map: vec![1],
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&g_mat, &g_idx],
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 3]),
                mk_sh(ElementType::S32, vec![2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
            gather_operand_batching_dims: vec![0],
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&g_mat, &g_idx],
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 3]),
                mk_sh(ElementType::S32, vec![2, 1]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
            gather_offset_dims: vec![1],
            gather_start_index_map: Vec::new(),
            gather_index_vector_dim: 1,
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&g_mat, &g_idx],
        &InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3])],
            gather_offset_dims: vec![1],
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&g_mat, &g_idx],
        &InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3])],
            ..InstructionAttrs::default()
        },
    );

    // 8. Reverse via broadcast_dims / permutation / reduce_dims + DotGeneral S32 fallback + CompareEq Inf/NaN
    for (et, bdims, perm, rdims) in [
        (ElementType::S32, vec![0_usize, 9], Vec::new(), Vec::new()),
        (ElementType::S32, Vec::new(), vec![0_usize], Vec::new()),
        (ElementType::F32, Vec::new(), Vec::new(), vec![0_usize]),
    ] {
        let rb = mk_bundle(
            TpuOpCode::Reverse,
            InstructionAttrs {
                input_shapes: vec![mk_sh(et, vec![4])],
                output_shape: Some(mk_sh(et, vec![4])),
                broadcast_dims: bdims,
                permutation: perm,
                reduce_dims: rdims,
                ..InstructionAttrs::default()
            },
        );
        let raw = et.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(&rb, et, &[&raw]);
    }
    let dot_s32 = mk_bundle(
        TpuOpCode::DotGeneralF32,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::S32, vec![2, 2]),
                mk_sh(ElementType::S32, vec![2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::S32, vec![2, 2])),
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(&dot_s32, ElementType::S32, &[&i_lhs, &i_lhs]);

    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_bundle(TpuOpCode::Reverse, InstructionAttrs::default()),
        ElementType::F32,
        &[&f_lhs],
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_bundle(TpuOpCode::Sort, InstructionAttrs::default()),
        ElementType::F32,
        &[&f_lhs],
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_bundle(
            TpuOpCode::Sort,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                ..InstructionAttrs::default()
            },
        ),
        ElementType::F32,
        &[&f_lhs],
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_bundle(
            TpuOpCode::Scatter,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2]),
                    mk_sh(ElementType::S32, vec![1, 1]),
                    mk_sh(ElementType::F32, vec![1]),
                ],
                scatter_dims_to_operand_dims: vec![0],
                collapsed_slice_dims: vec![0],
                scatter_overwrite: true,
                ..InstructionAttrs::default()
            },
        ),
        ElementType::F32,
        &[
            &f_lhs,
            &ElementType::S32.pack_from_i128_slice(&[0]),
            &ElementType::F32.pack_from_f64_slice(&[9.0]),
        ],
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_bundle(TpuOpCode::Scatter, InstructionAttrs::default()),
        ElementType::F32,
        &[&f_lhs],
    );

    let inf_nan_a =
        ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::INFINITY, 1.0, f64::NAN]);
    let inf_nan_b = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, 2.0, f64::NAN, 1.0]);
    for (cop, cdir) in [
        (TpuOpCode::CompareEq, ""),
        (TpuOpCode::CompareLt, ""),
        (TpuOpCode::CompareGt, ""),
        (TpuOpCode::CompareEq, "NE"),
        (TpuOpCode::CompareEq, "LE"),
        (TpuOpCode::CompareEq, "GE"),
        (TpuOpCode::CompareEq, "LT"),
        (TpuOpCode::CompareEq, "GT"),
        (TpuOpCode::CompareEq, "EQ"),
    ] {
        let cb = mk_bundle(
            cop,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![4]),
                    mk_sh(ElementType::F32, vec![4]),
                ],
                output_shape: Some(mk_sh(ElementType::Pred, vec![4])),
                comparison_direction: String::from(cdir),
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &cb,
            ElementType::F32,
            &[&inf_nan_a, &inf_nan_b],
        );
        let cb_i = mk_bundle(
            cop,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::S32, vec![4]),
                    mk_sh(ElementType::S32, vec![4]),
                ],
                output_shape: Some(mk_sh(ElementType::Pred, vec![4])),
                comparison_direction: String::from(cdir),
                ..InstructionAttrs::default()
            },
        );
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(&cb_i, ElementType::S32, &[&i_lhs, &i_rhs]);
    }

    // 9. eval_multi_output_bundle_with_attrs: TopK, Sort (GT, GE, sub_comp GT/GE, equal keys), and ArgMax/ArgMin
    let tk_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 5.0, 1.0, 2.0]);
    let tk_b = mk_bundle(
        TpuOpCode::TopK,
        InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2])],
            output_shape: Some(mk_sh(ElementType::F32, vec![2, 1])),
            extra_output_shapes: vec![mk_sh(ElementType::S32, vec![2, 1])],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_multi_output_bundle_with_attrs(&tk_b, ElementType::F32, &[&tk_vals])
            .len(),
        2
    );

    let sort_keys = ElementType::F32.pack_from_f64_slice(&[2.0, 2.0, 1.0, 4.0]);
    let sort_idxs = ElementType::S32.pack_from_i128_slice(&[0, 1, 2, 3]);
    for (desc_dir, sub_op, sub_dir) in [
        ("LT", TpuOpCode::CompareLt, "LT"),
        ("GT", TpuOpCode::CompareLt, "LT"),
        ("GE", TpuOpCode::CompareLt, "LT"),
        ("", TpuOpCode::CompareGt, "LT"),
        ("", TpuOpCode::CompareEq, "GT"),
        ("", TpuOpCode::CompareEq, "GE"),
    ] {
        let sub_cmp = mk_bundle(
            sub_op,
            InstructionAttrs {
                comparison_direction: String::from(sub_dir),
                ..InstructionAttrs::default()
            },
        );
        let sb = mk_bundle(
            TpuOpCode::Sort,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 2]),
                    mk_sh(ElementType::S32, vec![2, 2]),
                    mk_sh(ElementType::F32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
                extra_output_shapes: vec![
                    mk_sh(ElementType::S32, vec![2, 2]),
                    mk_sh(ElementType::F32, vec![2, 2]),
                ],
                reduce_dims: vec![1],
                comparison_direction: String::from(desc_dir),
                sub_computations: vec![vec![sub_cmp]],
                ..InstructionAttrs::default()
            },
        );
        let s_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &sb,
            ElementType::F32,
            &[&sort_keys, &sort_idxs, &sort_keys],
        );
        assert_eq!(s_outs.len(), 3);
    }

    let am_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 5.0, 1.0, f64::NAN]);
    let am_idxs = ElementType::S32.pack_from_i128_slice(&[3, 1, 2, 0]);
    let init_zero = ElementType::S32.pack_from_i128_slice(&[0]);
    for (init_f, dir_sub, rdims) in [
        (f64::NEG_INFINITY, "GT", vec![1_usize]),
        (f64::INFINITY, "LT", vec![0, 1]),
        (0.0, "LT", vec![0_usize]),
        (0.0, "LE", vec![0_usize]),
        (0.0, "GT", vec![1_usize]),
    ] {
        let init_b = ElementType::F32.pack_from_f64_slice(&[init_f]);
        let sub_b = mk_bundle(
            TpuOpCode::CompareEq,
            InstructionAttrs {
                comparison_direction: String::from(dir_sub),
                ..InstructionAttrs::default()
            },
        );
        let rb = mk_bundle(
            TpuOpCode::ReduceSumF32,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, vec![2, 2]),
                    mk_sh(ElementType::S32, vec![2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, vec![2])),
                extra_output_shapes: vec![mk_sh(ElementType::S32, vec![2])],
                reduce_dims: rdims,
                sub_computations: vec![vec![sub_b]],
                ..InstructionAttrs::default()
            },
        );
        let r_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &rb,
            ElementType::F32,
            &[&am_vals, &am_idxs, &init_b, &init_zero],
        );
        assert_eq!(r_outs.len(), 2);
        // Also test < 4 operands fallback (`operands.len() >= 4` == false)
        let _ = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &rb,
            ElementType::F32,
            &[&am_vals, &am_idxs],
        );
    }

    let fb_multi = mk_bundle(
        TpuOpCode::AddF32,
        InstructionAttrs {
            extra_output_shapes: vec![mk_sh(ElementType::F32, vec![2])],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &fb_multi,
            ElementType::F32,
            &[&f_lhs, &f_rhs],
        )
        .len(),
        2
    );
    let fb_single = mk_bundle(TpuOpCode::AddF32, InstructionAttrs::default());
    assert_eq!(
        SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &fb_single,
            ElementType::F32,
            &[&f_lhs, &f_rhs],
        )
        .len(),
        1
    );

    // Gather with implicit index_vector_dim == idx_rank, 3-way & dim>0 Concatenate, and +inf vs -inf CompareEq
    let g_implicit = mk_bundle(
        TpuOpCode::Gather,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![4]),
                mk_sh(ElementType::S32, vec![2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![2])),
            collapsed_slice_dims: vec![0],
            gather_start_index_map: vec![0],
            gather_index_vector_dim: 1,
            slice_limits: vec![1],
            ..InstructionAttrs::default()
        },
    );
    let g_idx = ElementType::S32.pack_from_i128_slice(&[3, 1]);
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&g_implicit, ElementType::F32, &[&f_lhs, &g_idx])
            .len(),
        8
    );
    let cat_dim1 = mk_bundle(
        TpuOpCode::Concatenate,
        InstructionAttrs {
            concat_dim: 1,
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 1]),
                mk_sh(ElementType::F32, vec![2, 1]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(&cat_dim1, ElementType::F32, &[&f_lhs, &f_rhs]);
    let cat_3op = mk_bundle(TpuOpCode::Concatenate, InstructionAttrs::default());
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &cat_3op,
        ElementType::F32,
        &[&f_lhs, &f_rhs, &f_lhs],
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(&cat_3op, ElementType::F32, &[&f_lhs, &f_rhs]);
    let _ = SimulatedTpuHal::eval_reduce_with_attrs(
        TpuOpCode::And,
        ElementType::F32,
        &[1.0, 1.0],
        &InstructionAttrs::default(),
    );
    let or_red = mk_bundle(
        TpuOpCode::Or,
        InstructionAttrs {
            reduce_dims: vec![0],
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(&or_red, ElementType::F32, &[&f_lhs]);
    let or_bin = mk_bundle(TpuOpCode::Or, InstructionAttrs::default());
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(&or_bin, ElementType::S32, &[&f_lhs, &f_rhs]);
    let red_short = mk_bundle(
        TpuOpCode::ReduceSumF32,
        InstructionAttrs {
            extra_output_shapes: vec![mk_sh(ElementType::F32, vec![1])],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &red_short,
            ElementType::F32,
            &[&f_lhs],
        )
        .len(),
        2
    );
    let inf_a = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::INFINITY]);
    let inf_b = ElementType::F32.pack_from_f64_slice(&[f64::INFINITY, f64::NEG_INFINITY]);
    let cmp_inf = mk_bundle(
        TpuOpCode::CompareEq,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2]),
                mk_sh(ElementType::F32, vec![2]),
            ],
            output_shape: Some(mk_sh(ElementType::Pred, vec![2])),
            comparison_direction: String::from("EQ"),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        ElementType::Pred.unpack_to_i128_vec(&SimulatedTpuHal::eval_bundle_with_attrs(
            &cmp_inf,
            ElementType::Pred,
            &[&inf_a, &inf_b],
        )),
        vec![1, 0]
    );

    // ArgMax distinct finite >/< comparisons, tie-breaking, NaN arrival after finite, second NaN, and finite after NaN
    let nan_tie_vals =
        ElementType::F32.pack_from_f64_slice(&[2.0, 4.0, 1.0, 4.0, 4.0, f64::NAN, f64::NAN, 5.0]);
    let rev_idxs = ElementType::S32.pack_from_i128_slice(&[5, 4, 3, 1, 2]);
    let sub_gt = mk_bundle(
        TpuOpCode::CompareGt,
        InstructionAttrs {
            comparison_direction: String::from("GT"),
            ..InstructionAttrs::default()
        },
    );
    let rb_nan = mk_bundle(
        TpuOpCode::ReduceSumF32,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![8]),
                mk_sh(ElementType::S32, vec![8]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![])),
            extra_output_shapes: vec![mk_sh(ElementType::S32, vec![])],
            reduce_dims: vec![0],
            sub_computations: vec![vec![sub_gt]],
            ..InstructionAttrs::default()
        },
    );
    let nan_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
        &rb_nan,
        ElementType::F32,
        &[
            &nan_tie_vals,
            &rev_idxs,
            &ElementType::F32.pack_from_f64_slice(&[f64::NEG_INFINITY]),
            &ElementType::S32.pack_from_i128_slice(&[0]),
        ],
    );
    assert_eq!(nan_outs.len(), 2);

    let argmin_vals = ElementType::F32.pack_from_f64_slice(&[5.0, 2.0, 8.0]);
    let argmin_idxs = ElementType::S32.pack_from_i128_slice(&[0, 1, 2]);
    let argmin_cmp = mk_bundle(
        TpuOpCode::CompareLt,
        InstructionAttrs {
            comparison_direction: String::from("LT"),
            ..InstructionAttrs::default()
        },
    );
    let rb_min = mk_bundle(
        TpuOpCode::ReduceSumF32,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![3]),
                mk_sh(ElementType::S32, vec![3]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![])),
            extra_output_shapes: vec![mk_sh(ElementType::S32, vec![])],
            reduce_dims: vec![0],
            sub_computations: vec![vec![argmin_cmp]],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
            &rb_min,
            ElementType::F32,
            &[
                &argmin_vals,
                &argmin_idxs,
                &ElementType::F32.pack_from_f64_slice(&[f64::INFINITY]),
                &ElementType::S32.pack_from_i128_slice(&[0]),
            ],
        )
        .len(),
        2
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_strided_reduction_plan_all_cases_dtypes_and_ops() {
    let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
        element_type: et,
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
        dims,
    };

    // Case 0: FullScalar (reduce_dims empty) + unit-dims [1, 1] + size-1 reduced axis [4, 1]
    let empty_attrs = InstructionAttrs::default();
    let plan_full = StridedReductionPlan::from_attrs(11, &empty_attrs);
    assert_eq!(
        plan_full.kind,
        StridedReductionKind::FullScalar {
            in_elems: 11,
            repeat_len: 11,
        }
    );
    assert_ne!(format!("{plan_full:?}"), "");

    let unit_attrs = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![1, 1])],
        reduce_dims: vec![0, 1],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        StridedReductionPlan::from_attrs(1, &unit_attrs).kind,
        StridedReductionKind::InnerContiguous {
            outer: 1,
            reduce_len: 1,
        }
    );

    let kept_only_attrs = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![4, 1])],
        reduce_dims: vec![1],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        StridedReductionPlan::from_attrs(4, &kept_only_attrs).kind,
        StridedReductionKind::InnerContiguous {
            outer: 4,
            reduce_len: 1,
        }
    );

    let all_red_attrs = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![3, 4])],
        reduce_dims: vec![0, 1],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        StridedReductionPlan::from_attrs(12, &all_red_attrs).kind,
        StridedReductionKind::InnerContiguous {
            outer: 1,
            reduce_len: 12,
        }
    );

    // Case A: InnerContiguous [3, 10] -> [3] (both >= 8 unroll & remainder + short buffer)
    let case_a_attrs = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![3, 2, 5])],
        reduce_dims: vec![1, 2],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        StridedReductionPlan::from_attrs(30, &case_a_attrs).kind,
        StridedReductionKind::InnerContiguous {
            outer: 3,
            reduce_len: 10,
        }
    );

    // Case B: Outer [1, 4, 5] & Middle [2, 3, 4] (+ short buffer)
    let case_b_outer = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2, 5])],
        reduce_dims: vec![0, 1],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        StridedReductionPlan::from_attrs(20, &case_b_outer).kind,
        StridedReductionKind::MiddleContiguous {
            outer: 1,
            reduce_len: 4,
            inner: 5,
        }
    );
    let case_b_mid = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![2, 3, 4])],
        reduce_dims: vec![1],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        StridedReductionPlan::from_attrs(24, &case_b_mid).kind,
        StridedReductionKind::MiddleContiguous {
            outer: 2,
            reduce_len: 3,
            inner: 4,
        }
    );
    let short_mid_bytes =
        emulator::pack_f32_to_bytes(ElementType::F32, &[1.0_f32, 2.0, 3.0, 4.0, 5.0]);
    let short_mid_out = SimulatedTpuHal::eval_reduce_raw_bytes(
        TpuOpCode::ReduceSumF32,
        ElementType::F32,
        ElementType::F32,
        &short_mid_bytes,
        &case_b_mid,
    );
    assert_eq!(short_mid_out.len(), 2 * 4 * 4);

    let short_inner_out = SimulatedTpuHal::eval_reduce_raw_bytes(
        TpuOpCode::ReduceSumF32,
        ElementType::F32,
        ElementType::F32,
        &short_mid_bytes,
        &case_a_attrs,
    );
    assert_eq!(short_inner_out.len(), 3 * 4);

    // Case C: GeneralMultiAxis [2, 3, 2, 4] reducing [0, 2] -> [3, 4]
    let vals_4d: Vec<f64> = (1..=48).map(f64::from).collect();
    for op_kind in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Max,
    ] {
        let opcode = match op_kind {
            CollectiveReductionOp::Max => TpuOpCode::ReduceMax,
            CollectiveReductionOp::Min => TpuOpCode::ReduceMin,
            CollectiveReductionOp::Product | CollectiveReductionOp::Sum => TpuOpCode::ReduceSumF32,
        };
        for (in_et, out_et) in [
            (ElementType::F32, ElementType::F32),
            (ElementType::Bf16, ElementType::Bf16),
            (ElementType::Bf16, ElementType::F32),
            (ElementType::F64, ElementType::F64),
            (ElementType::S32, ElementType::S32),
            (ElementType::S64, ElementType::S64),
            (ElementType::F16, ElementType::F16),
        ] {
            let attrs_4d = InstructionAttrs {
                input_shapes: vec![mk_sh(in_et, vec![2, 3, 2, 4])],
                reduce_dims: vec![0, 2],
                reduce_op_kind: op_kind,
                ..InstructionAttrs::default()
            };
            let raw_in = if matches!(in_et, ElementType::S32 | ElementType::S64) {
                let ints: Vec<i128> = (1..=48).map(|v| (v % 5) + 1).collect();
                in_et.pack_from_i128_slice(&ints)
            } else {
                let small_f: Vec<f64> = vals_4d.iter().map(|v| (v % 5.0) + 0.5).collect();
                in_et.pack_from_f64_slice(&small_f)
            };
            let out_raw =
                SimulatedTpuHal::eval_reduce_raw_bytes(opcode, in_et, out_et, &raw_in, &attrs_4d);
            assert_eq!(out_raw.len(), 12 * out_et.byte_size());

            // Also exercise Case A and Case B on every dtype and reduction op
            let attrs_a = InstructionAttrs {
                input_shapes: vec![mk_sh(in_et, vec![4, 12])],
                reduce_dims: vec![1],
                reduce_op_kind: op_kind,
                ..InstructionAttrs::default()
            };
            let out_a =
                SimulatedTpuHal::eval_reduce_raw_bytes(opcode, in_et, out_et, &raw_in, &attrs_a);
            assert_eq!(out_a.len(), 4 * out_et.byte_size());

            let attrs_b = InstructionAttrs {
                input_shapes: vec![mk_sh(in_et, vec![2, 3, 8])],
                reduce_dims: vec![1],
                reduce_op_kind: op_kind,
                ..InstructionAttrs::default()
            };
            let out_b =
                SimulatedTpuHal::eval_reduce_raw_bytes(opcode, in_et, out_et, &raw_in, &attrs_b);
            assert_eq!(out_b.len(), 16 * out_et.byte_size());
        }
    }
}
