//! Radix `argsort`, fast-path fallback guards, `BroadcastInDim`, `Iota`, and 2D row scatter tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_eval_radix_sort_broadcast_iota_and_scatter_fallbacks() {
    use crate::compiler::opcode::{
        FlashAttentionFusionAttr, FusedElementwiseDag, FusedExternalInputStride,
        FusedMicroInstruction, FusedOperandSource, SlicedDiagonalDotAttr,
        SparseCoreEmbeddingUpdateAttr,
    };
    use crate::types::{AccumulationTreeOrder, AttentionMaskKind, GqaHeadRatio};
    let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
        element_type: et,
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
        dims,
    };
    let mk_b = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
        pc_offset: 0,
        opcode,
        sync_flag_id: 0,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        attrs,
    };
    let qkv = ElementType::F32.pack_from_f64_slice(&[1.0, 0.5, 0.25, 0.75]);

    // Exercise Threefry `blocks8 < 2` with `clamped_out >= 65_536`
    let mut tf_u32 = vec![0_u32; 65_536];
    SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([1, 2], 8, 65_536, &mut tf_u32);
    let mut tf_f32 = vec![0.0_f32; 65_536];
    SimulatedTpuHal::eval_threefry2x32_uniform_f32([1, 2], 8, 65_536, 9, 0.0, 1.0, &mut tf_f32);
    SimulatedTpuHal::eval_threefry2x32_normal_f32([1, 2], 8, 65_536, &mut tf_f32);
    let mut tf_i32 = vec![0_i32; 65_536];
    SimulatedTpuHal::eval_threefry2x32_randint_i32([1, 2], 8, 65_536, 0, 10, &mut tf_i32);

    // Exercise fused DAG `Rem`/`And`/`Or`/`XorBytes`/`Not`, `repeat_inner == 2`, and empty `dag.ops`
    let empty_dag = FusedElementwiseDag {
        kind: crate::types::FusionKind::LoopElementwise,
        region_id: crate::types::FusionRegionId(10),
        num_local_regs: 1,
        output_reg: 0,
        output_elems: 4,
        external_strides: Vec::new(),
        ops: Vec::new(),
    };
    assert_eq!(
        SimulatedTpuHal::eval_fused_elementwise_dag_f32_to_bytes(&empty_dag, &[]).len(),
        16
    );
    let logic_dag = FusedElementwiseDag {
        kind: crate::types::FusionKind::LoopElementwise,
        region_id: crate::types::FusionRegionId(11),
        num_local_regs: 6,
        output_reg: 5,
        output_elems: 4,
        external_strides: vec![
            FusedExternalInputStride {
                repeat_inner: 2,
                mod_len: 4,
            },
            FusedExternalInputStride::contiguous(4),
        ],
        ops: vec![
            FusedMicroInstruction {
                opcode: TpuOpCode::Rem,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::InlineConstF32(2.0_f32.to_bits()),
                src2: FusedOperandSource::InlineConstF32(0),
                dst_reg: 0,
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::And,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::InlineConstF32(0),
                dst_reg: 1,
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::Or,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::InlineConstF32(0),
                dst_reg: 2,
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::XorBytes,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::InlineConstF32(0),
                dst_reg: 3,
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::Not,
                src0: FusedOperandSource::LocalReg(3),
                src1: FusedOperandSource::InlineConstF32(0),
                src2: FusedOperandSource::InlineConstF32(0),
                dst_reg: 5,
                cmp_dir: 0,
            },
        ],
    };
    let a_in = [0.0_f32, 1.0, 0.0, 1.0];
    let b_in = [0.0_f32, 1.0, 0.0, 1.0];
    assert_eq!(
        SimulatedTpuHal::eval_fused_elementwise_dag_f32_to_bytes(
            &logic_dag,
            &[FusedExtInputView::F32(&a_in), FusedExtInputView::F32(&b_in)],
        )
        .len(),
        16
    );
    // Unaligned & short-byte `FusedElementwise` bundle inputs (`6001..6035`)
    let aligned_backing = [0_u8; 9];
    let unaligned_8 = aligned_backing.get(1..9).unwrap_or(&[]);
    let fused_b = mk_b(
        TpuOpCode::FusedElementwise,
        InstructionAttrs {
            fused_dag: Some(logic_dag),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &fused_b,
            ElementType::F32,
            &[unaligned_8, &[0_u8; 3]],
        )
        .len(),
        16
    );

    // Sort short-buffer fallbacks (`2935..3142`) and descending tie-break (`3059`)
    for et in [
        ElementType::F32,
        ElementType::Bf16,
        ElementType::S32,
        ElementType::U32,
    ] {
        let s_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(et, vec![2])],
            comparison_direction: String::from("GT"),
            ..InstructionAttrs::default()
        };
        assert_ne!(
            SimulatedTpuHal::eval_sort_nd(et, et, &[&[0_u8; 1]], &s_attrs).len(),
            0
        );
    }
    assert_eq!(
        SimulatedTpuHal::eval_sort_nd(
            ElementType::S4,
            ElementType::S4,
            &[&[0x12_u8]],
            &InstructionAttrs::default(),
        )
        .len(),
        2
    );

    // Non-F32 `Rem` (`4405, 4410`) & `Convert` `F32 -> F64` (`6113..6118`)
    let rem_bf16 = mk_b(
        TpuOpCode::Rem,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::Bf16, vec![2]),
                mk_sh(ElementType::Bf16, vec![2]),
            ],
            output_shape: Some(mk_sh(ElementType::Bf16, vec![2])),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &rem_bf16,
            ElementType::Bf16,
            &[&[0_u8, 0x40, 0_u8, 0x40], &[0_u8, 0x3F, 0_u8, 0x3F]],
        )
        .len(),
        4
    );
    let conv_f64 = mk_b(
        TpuOpCode::Convert,
        InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
            output_shape: Some(mk_sh(ElementType::F64, vec![2])),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&conv_f64, ElementType::F64, &[&[0_u8; 8]]).len(),
        16
    );

    // `Gather` fast-path rejection & rank-2 f64 fallback branches (`4845..5116`)
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::Bf16,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4]],
        &InstructionAttrs::default(),
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::S4,
        ElementType::S4,
        &[&[0_u8; 4], &[0_u8; 4]],
        &InstructionAttrs::default(),
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4]],
        &InstructionAttrs::default(),
    );
    let g_r2 = InstructionAttrs {
        input_shapes: vec![
            mk_sh(ElementType::F32, vec![2, 2]),
            mk_sh(ElementType::S32, vec![1]),
        ],
        ..InstructionAttrs::default()
    };
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 4], &[0_u8; 4]], // short `b0` -> falls through `4863` into `5096..5116`!
        &g_r2,
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 3]], // unaligned `b1` (`b1.len() % 4 != 0`)
        &g_r2,
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4]],
        &InstructionAttrs {
            collapsed_slice_dims: vec![1],
            ..g_r2.clone()
        },
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4]],
        &InstructionAttrs {
            gather_slice_sizes: vec![2, 2],
            ..g_r2
        },
    );
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4]],
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![0, 2]),
                mk_sh(ElementType::S32, vec![1]),
            ],
            ..InstructionAttrs::default()
        },
    );
    let big_gather_tbl = vec![0_u8; 2 * 1_048_576];
    let _ = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&big_gather_tbl, &[0_u8; 4]], // 1 row of `1 MiB` -> `total_out_bytes >= 1_048_576 && indices.len() < 64`
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 262_144]),
                mk_sh(ElementType::S32, vec![1]),
            ],
            ..InstructionAttrs::default()
        },
    );

    // `Scatter` fast-path rejection & `rows >= 16_384 && indices.len() < 1_024` branches (`5160..5485`)
    let sc_base = InstructionAttrs {
        input_shapes: vec![
            mk_sh(ElementType::F32, vec![2, 2]),
            mk_sh(ElementType::S32, vec![1]),
            mk_sh(ElementType::F32, vec![1, 2]),
        ],
        ..InstructionAttrs::default()
    };
    let _ = SimulatedTpuHal::eval_scatter_nd(
        ElementType::Bf16,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
        &sc_base,
    );
    let _ = SimulatedTpuHal::eval_scatter_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 2]),
                mk_sh(ElementType::S32, vec![1]),
                mk_sh(ElementType::Bf16, vec![1, 2]),
            ],
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_scatter_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
        &InstructionAttrs {
            scatter_input_batching_dims: vec![0],
            ..sc_base.clone()
        },
    );
    let _ = SimulatedTpuHal::eval_scatter_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
        &InstructionAttrs {
            scatter_dims_to_operand_dims: vec![1],
            ..sc_base.clone()
        },
    );
    let _ = SimulatedTpuHal::eval_scatter_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
        &InstructionAttrs {
            scatter_inserted_window_dims: vec![1],
            ..sc_base.clone()
        },
    );
    let _ = SimulatedTpuHal::eval_scatter_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 4], &[0_u8; 8]],
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![0, 2]),
                mk_sh(ElementType::S32, vec![1]),
                mk_sh(ElementType::F32, vec![1, 2]),
            ],
            ..InstructionAttrs::default()
        },
    );
    let _ = SimulatedTpuHal::eval_scatter_nd(
        ElementType::F32,
        ElementType::F32,
        &[&[0_u8; 4], &[0_u8; 4], &[0_u8; 8]], // short `b0`
        &sc_base,
    );
    let big_sc_tbl = vec![0_u8; 16_384 * 4];
    let _ = SimulatedTpuHal::eval_scatter_nd(
        ElementType::F32,
        ElementType::F32,
        &[&big_sc_tbl, &[0_u8; 4], &[0_u8; 4]], // `rows >= 16_384` and `indices.len() == 1 < 1_024`
        &InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![16_384, 1]),
                mk_sh(ElementType::S32, vec![1]),
                mk_sh(ElementType::F32, vec![1, 1]),
            ],
            ..InstructionAttrs::default()
        },
    );

    // `SparseCoreEmbeddingUpdateFused` negative indices & bundle fallback (`5575, 5671, 5975, 5984`)
    let sc_emb_attr = SparseCoreEmbeddingUpdateAttr {
        table_rows: 4,
        feature_width: 2,
        scatter_overwrite: false,
        has_probe_gather: true,
        probe_col_start: 0,
        probe_col_limit: 2,
        probe_col_stride: 1,
    };
    let neg1 = (-1_i32).to_le_bytes();
    let pos1 = 1_i32.to_le_bytes();
    assert!(
        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
            &sc_emb_attr,
            ElementType::F32,
            ElementType::S32,
            ElementType::S32,
            &[&[0_u8; 32], &neg1, &[0_u8; 8], &pos1],
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    assert!(
        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
            &sc_emb_attr,
            ElementType::F32,
            ElementType::S32,
            ElementType::S32,
            &[&[0_u8; 32], &pos1, &[0_u8; 8], &neg1],
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    let sc_emb_b = mk_b(
        TpuOpCode::SparseCoreEmbeddingUpdateFused,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![4, 2]),
                mk_sh(ElementType::S32, vec![1]),
                mk_sh(ElementType::F32, vec![1, 2]),
                mk_sh(ElementType::S32, vec![1]),
            ],
            sparsecore_embedding_update: Some(Box::new(sc_emb_attr)),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &sc_emb_b,
            ElementType::F32,
            &[&[0_u8; 32], &neg1, &[0_u8; 8], &pos1],
        )
        .len(),
        32
    );

    // `BroadcastInDim` missing `input_shapes`, `s_ext != d_ext`, type mismatch, and short `b0` (`6171..6226`)
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, vec![4])),
                ..InstructionAttrs::default()
            },
        ),
        ElementType::F32,
        &[&[0_u8; 2]], // short `b0` (`< 16`)
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![3])],
                output_shape: Some(mk_sh(ElementType::F32, vec![4])),
                broadcast_dims: vec![0],
                ..InstructionAttrs::default()
            },
        ),
        ElementType::F32,
        &[&[0_u8; 12]],
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, vec![2])],
                output_shape: Some(mk_sh(ElementType::Bf16, vec![2, 2])),
                broadcast_dims: vec![1],
                ..InstructionAttrs::default()
            },
        ),
        ElementType::Bf16,
        &[&[0_u8; 8]],
    );

    // `DotGeneralF32` `dot_fp8_quantize.any()` positive & guard rejection branches (`6360..6390`)
    let fp8_ok = InstructionAttrs {
        input_shapes: vec![
            mk_sh(ElementType::F32, vec![2, 2]),
            mk_sh(ElementType::F32, vec![2, 2]),
        ],
        output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
        dot_fp8_quantize: crate::compiler::opcode::DotFp8QuantizeOperands::Both,
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(TpuOpCode::DotGeneralF32, fp8_ok.clone()),
            ElementType::F32,
            &[&qkv, &qkv],
        )
        .len(),
        16
    );
    for bad_fp8 in [
        InstructionAttrs {
            dot_lhs_batch_dims: vec![0],
            ..fp8_ok.clone()
        },
        InstructionAttrs {
            dot_rhs_batch_dims: vec![0],
            ..fp8_ok.clone()
        },
        InstructionAttrs {
            dot_lhs_contracting_dims: vec![0],
            ..fp8_ok.clone()
        },
        InstructionAttrs {
            dot_rhs_contracting_dims: vec![1],
            ..fp8_ok.clone()
        },
        InstructionAttrs {
            input_shapes: Vec::new(),
            ..fp8_ok.clone()
        },
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![4]),
                mk_sh(ElementType::F32, vec![2, 2]),
            ],
            ..fp8_ok
        },
    ] {
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_b(TpuOpCode::DotGeneralF32, bad_fp8),
            ElementType::F32,
            &[&qkv, &qkv],
        );
    }

    // `Iota`: 2D `S32`/`U32` (`inner_stride` fold), parallel `>= 262_144` `F32`, and `Bf16` fallback (`6473..6527`)
    for et in [ElementType::S32, ElementType::U32, ElementType::Bf16] {
        let iota_2d = mk_b(
            TpuOpCode::Iota,
            InstructionAttrs {
                output_shape: Some(mk_sh(et, vec![2, 2])),
                iota_dim: 0,
                ..InstructionAttrs::default()
            },
        );
        assert_ne!(
            SimulatedTpuHal::eval_bundle_with_attrs(&iota_2d, et, &[]).len(),
            0
        );
    }
    let iota_par = mk_b(
        TpuOpCode::Iota,
        InstructionAttrs {
            output_shape: Some(mk_sh(ElementType::F32, vec![262_144])),
            iota_dim: 0,
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&iota_par, ElementType::F32, &[]).len(),
        262_144 * 4
    );

    // Exercise `mutate_typed_row_scatter_2d_in_place` and `apply_validated_sparsecore_update_in_place`
    // across zero rows, `F32`, and `F64` (`overwrite` + `Sum`/`Max`/`Min`/`Product` + short slice)
    SimulatedTpuHal::mutate_typed_row_scatter_2d_in_place(
        ElementType::F32,
        &mut [],
        &[0],
        &[],
        0,
        0,
        false,
        CollectiveReductionOp::Sum,
    );
    for (et, overwrite, red_op) in [
        (ElementType::F32, false, CollectiveReductionOp::Sum),
        (ElementType::F64, true, CollectiveReductionOp::Sum),
        (ElementType::F64, false, CollectiveReductionOp::Sum),
        (ElementType::F64, false, CollectiveReductionOp::Max),
        (ElementType::F64, false, CollectiveReductionOp::Min),
        (ElementType::F64, false, CollectiveReductionOp::Product),
    ] {
        let sc_a = SparseCoreEmbeddingUpdateAttr {
            table_rows: 2,
            feature_width: 2,
            scatter_overwrite: overwrite,
            has_probe_gather: false,
            probe_col_start: 0,
            probe_col_limit: 2,
            probe_col_stride: 1,
        };
        let mut tbl_b = et.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let upd_b = et.pack_from_f64_slice(&[0.5, -0.5]);
        SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
            &sc_a,
            et,
            &mut tbl_b,
            &[1, 5],
            &upd_b,
            red_op,
        );
        SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
            &sc_a,
            et,
            &mut tbl_b,
            &[0],
            &[],
            red_op,
        );
    }

    // Exercise 4-pass 8-bit LSD radix `argsort` (`n >= 64`) + parallel multi-row 2D `Sort` (`8 x 128`)
    // including signed `-0.0`, `+0.0`, `-Inf`, `+Inf`, and `NaN` total order + `SortComparatorKind`
    let mut special_2d = Vec::with_capacity(8 * 128);
    for r in 0..8_u16 {
        for c in 0..128_u16 {
            let v = match c % 7 {
                0 => -0.0_f32,
                1 => 0.0_f32,
                2 => f32::NEG_INFINITY,
                3 => f32::INFINITY,
                4 => f32::NAN,
                5 => -(f32::from(c) + f32::from(r)),
                _ => f32::from(c) * 0.25,
            };
            special_2d.push(v);
        }
    }
    let raw_2d: Vec<u8> = special_2d.iter().flat_map(|v| v.to_le_bytes()).collect();
    for comp_kind in [
        crate::compiler::opcode::SortComparatorKind::AscendingTotalOrder,
        crate::compiler::opcode::SortComparatorKind::DescendingTotalOrder,
    ] {
        let sort_2d_attrs = InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::F32, vec![8, 128])],
            output_shape: Some(mk_sh(ElementType::F32, vec![8, 128])),
            reduce_dims: vec![1],
            sort_comparator: Some(comp_kind),
            ..InstructionAttrs::default()
        };
        let sorted_b = SimulatedTpuHal::eval_sort_nd(
            ElementType::F32,
            ElementType::F32,
            &[&raw_2d],
            &sort_2d_attrs,
        );
        assert_eq!(sorted_b.len(), 8 * 128 * 4);
    }

    // Cover radix single-bucket pass skip (`counts.contains(&n)`), small 2D `[4, 8]` (`total_lanes >= 4 && total_elems < 1024`),
    // `TpuOpCode::Sort` bundle dispatch with `SortComparatorKind::DescendingTotalOrder`,
    // `eval_typed_row_scatter_2d` `>= 1 MiB` slab path, `mutate_typed_row_scatter_2d_in_place` `rows == 0` / `cols == 0`,
    // and partial `replica_groups` fallback in `SpmdCollectiveRendezvousEngine::execute_rendezvous_slices`:
    let uniform_mantissa_4x64: Vec<u8> = (0_u16..(4 * 64))
        .flat_map(|i| (1.0_f32 + f32::from(i % 4)).to_le_bytes())
        .collect();
    let small_4x64_attrs = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![4, 64])],
        output_shape: Some(mk_sh(ElementType::F32, vec![4, 64])),
        reduce_dims: vec![1],
        sort_comparator: Some(crate::compiler::opcode::SortComparatorKind::DescendingTotalOrder),
        ..InstructionAttrs::default()
    };
    let sort_bundle_desc = mk_b(TpuOpCode::Sort, small_4x64_attrs);
    let desc_outs = SimulatedTpuHal::eval_multi_output_bundle_with_attrs(
        &sort_bundle_desc,
        ElementType::F32,
        &[&uniform_mantissa_4x64],
    );
    assert_eq!(desc_outs.first().map(Vec::len), Some(4 * 64 * 4));

    let tiny_4x8: Vec<u8> = vec![0_u8; 4 * 8 * 4];
    let tiny_4x8_attrs = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![4, 8])],
        output_shape: Some(mk_sh(ElementType::F32, vec![4, 8])),
        reduce_dims: vec![1],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_sort_nd(
            ElementType::F32,
            ElementType::F32,
            &[&tiny_4x8],
            &tiny_4x8_attrs
        )
        .len(),
        4 * 8 * 4
    );

    let large_scatter_tbl = vec![0_u8; 8 * 1024 * 1024];
    let large_scatter_out = SimulatedTpuHal::eval_typed_row_scatter_2d(
        ElementType::F32,
        &large_scatter_tbl,
        &[1],
        &[1_u8; 1024 * 4],
        2048,
        1024,
        true,
        CollectiveReductionOp::Sum,
    );
    assert_eq!(large_scatter_out.len(), 8 * 1024 * 1024);
    SimulatedTpuHal::mutate_typed_row_scatter_2d_in_place(
        ElementType::F32,
        &mut [],
        &[0],
        &[],
        0,
        4,
        true,
        CollectiveReductionOp::Sum,
    );
    SimulatedTpuHal::mutate_typed_row_scatter_2d_in_place(
        ElementType::F32,
        &mut [],
        &[0],
        &[],
        4,
        0,
        true,
        CollectiveReductionOp::Sum,
    );

    let partial_grp_attrs = InstructionAttrs {
        replica_groups: vec![vec![0, 1, 99]],
        ..InstructionAttrs::default()
    };
    let partial_grp_res = SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
        TpuOpCode::AllReduceSumF32,
        ElementType::F32,
        &[&[0_u8; 16], &[0_u8; 16], &[0_u8; 16], &[0_u8; 16]],
        &partial_grp_attrs,
    );
    assert_eq!(partial_grp_res.len(), 4);
}
