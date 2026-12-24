//! Unit tests for direct bundle `FlashAttentionPatternFusionPass` and 4D slice folding.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::large_stack_arrays,
    clippy::similar_names
)]
fn test_flash_attention_direct_bundle_pass_and_4d_slice_refinement() {
    /// Single-step mutation callback applied to an instruction bundle list under test.
    type BundleMutator = Box<dyn FnOnce(&mut Vec<TpuInstructionBundle>)>;
    let mk_sh = |et: ElementType, dims: &[i64]| -> Shape {
        Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims: dims.to_vec(),
        }
    };
    let mk_b = |op: TpuOpCode,
                ops: &[usize],
                out: usize,
                attrs: InstructionAttrs|
     -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: op,
            operand_slots: ops.to_vec(),
            output_slot: out,
            sync_flag_id: 0,
            attrs,
        }
    };
    let mk_const_f32 = |out: usize, v: f32| -> TpuInstructionBundle {
        mk_b(
            TpuOpCode::Constant,
            &[],
            out,
            InstructionAttrs {
                constant_bytes: v.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::F32, &[1])),
                ..InstructionAttrs::default()
            },
        )
    };

    // 3. Direct bundle-level `FlashAttentionPatternFusionPass` tests:
    // Build a canonical rank-2 SDPA bundle list (slots 0=Q_bf16, 1=K, 2=V, 3=Mask) exercising:
    // - `Convert(Bf16 -> F32)` on Q (`962-969`)
    // - `MulF32(Q, scale_const)` (`952-955`)
    // - `DotGeneralF32` rank-2 with EMPTY contracting_dims (`726-732`, `925-931`)
    // - `MulF32(scale_const, dot1)` (`901-906`)
    // - Explicit mask `Select` with empty `input_shapes` (`874-878`)
    // - `ReduceSumF32` with `CollectiveReductionOp::Max` (`831-832`)
    // - `MaxF32(reduce_max, -1e32)` (`m1 <= -1e30` at `823-825`)
    // - `dot2` with `output_shape = None` (`578-582`)
    // - VMEM overflow fallback (`565`, `1023`)
    let sh_2d_qd = mk_sh(ElementType::F32, &[4, 8]);
    let sh_2d_qd_bf16 = mk_sh(ElementType::Bf16, &[4, 8]);
    let sh_2d_qk = mk_sh(ElementType::F32, &[4, 4]);
    let sh_2d_kd = mk_sh(ElementType::F32, &[8, 4]);
    let make_r2_bundles = || -> Vec<TpuInstructionBundle> {
        vec![
            mk_const_f32(10, 0.5),
            mk_const_f32(11, -1.0e9),
            mk_const_f32(12, -1.0e32),
            // slot 13: Convert Q (slot 0, Bf16 -> F32)
            mk_b(
                TpuOpCode::Convert,
                &[0],
                13,
                InstructionAttrs {
                    input_shapes: vec![sh_2d_qd_bf16.clone()],
                    output_shape: Some(sh_2d_qd.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 14: MulF32(Q, c)
            mk_b(
                TpuOpCode::MulF32,
                &[13, 10],
                14,
                InstructionAttrs {
                    input_shapes: vec![sh_2d_qd.clone(), mk_sh(ElementType::F32, &[1])],
                    output_shape: Some(sh_2d_qd.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 15: Transpose K (slot 1 `[4, 8] -> [8, 4]`)
            mk_b(
                TpuOpCode::Transpose,
                &[1],
                15,
                InstructionAttrs {
                    input_shapes: vec![sh_2d_qd.clone()],
                    output_shape: Some(sh_2d_kd.clone()),
                    permutation: vec![1, 0],
                    ..InstructionAttrs::default()
                },
            ),
            // slot 16: dot1 = DotGeneralF32(14, 15) with EMPTY contracting dims on rank-2
            mk_b(
                TpuOpCode::DotGeneralF32,
                &[14, 15],
                16,
                InstructionAttrs {
                    input_shapes: vec![sh_2d_qd.clone(), sh_2d_kd.clone()],
                    output_shape: Some(sh_2d_qk.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 17: MulF32(scale_const, dot1)
            mk_b(
                TpuOpCode::MulF32,
                &[10, 16],
                17,
                InstructionAttrs {
                    output_shape: Some(sh_2d_qk.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 18: Select(mask=3, 17, -1e9) with empty `input_shapes`
            mk_b(
                TpuOpCode::Select,
                &[3, 17, 11],
                18,
                InstructionAttrs::default(),
            ),
            // slot 19: ReduceSumF32 with CollectiveReductionOp::Max
            mk_b(
                TpuOpCode::ReduceSumF32,
                &[18],
                19,
                InstructionAttrs {
                    reduce_dims: vec![1],
                    reduce_op_kind: crate::types::CollectiveReductionOp::Max,
                    ..InstructionAttrs::default()
                },
            ),
            // slot 20: MaxF32(19, -1e32) (`m1` scalar clamp)
            mk_b(
                TpuOpCode::MaxF32,
                &[19, 12],
                20,
                InstructionAttrs::default(),
            ),
            // slot 21: SubF32(18, 20)
            mk_b(
                TpuOpCode::SubF32,
                &[18, 20],
                21,
                InstructionAttrs::default(),
            ),
            // slot 22: ExpF32(21)
            mk_b(TpuOpCode::ExpF32, &[21], 22, InstructionAttrs::default()),
            // slot 23: ReduceSumF32(22)
            mk_b(
                TpuOpCode::ReduceSumF32,
                &[22],
                23,
                InstructionAttrs {
                    reduce_dims: vec![1],
                    ..InstructionAttrs::default()
                },
            ),
            // slot 24: DivF32(22, 23)
            mk_b(
                TpuOpCode::DivF32,
                &[22, 23],
                24,
                InstructionAttrs::default(),
            ),
            // slot 25: F32 Convert on probs (`quantize_probs_bf16 = false` branch at `751`)
            mk_b(
                TpuOpCode::Convert,
                &[24],
                25,
                InstructionAttrs {
                    output_shape: Some(sh_2d_qk.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 26: dot2 = DotGeneralF32(25, V=2) with EMPTY contracting dims & `output_shape = None`
            mk_b(
                TpuOpCode::DotGeneralF32,
                &[25, 2],
                26,
                InstructionAttrs {
                    input_shapes: vec![sh_2d_qk.clone(), sh_2d_qd.clone()],
                    output_shape: None,
                    ..InstructionAttrs::default()
                },
            ),
        ]
    };

    // Short bundle stream `< 6`
    let mut short_b = vec![mk_const_f32(0, 1.0)];
    assert_eq!(
        FlashAttentionPatternFusionPass
            .fuse_instruction_bundles(&mut short_b, &[0], 16_384)
            .fused_attention_ops,
        0
    );

    // VMEM fallback (`scoped_vmem_limit_kib = 1` vs `head_dim = 256`)
    let mut vmem_fb = make_r2_bundles();
    for b in &mut vmem_fb {
        for sh in &mut b.attrs.input_shapes {
            if sh.dims == [4, 8] {
                sh.dims = vec![64, 256];
            } else if sh.dims == [8, 4] {
                sh.dims = vec![256, 64];
            } else if sh.dims == [4, 4] {
                sh.dims = vec![64, 64];
            }
        }
    }
    let fb_rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles(&mut vmem_fb, &[26], 1);
    assert_eq!(fb_rep.vmem_fallback_count, 1);

    // Full rank-2 fusion with `fold_epilogue_slices = false`
    let mut ok_r2 = make_r2_bundles();
    let ok_rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles_with_options(
        &mut ok_r2,
        &[26],
        16_384,
        false,
    );
    assert_eq!(ok_rep.fused_attention_ops, 1);

    // Direct `Convert(F32 -> Bf16)` on softmax probs (`quantize_probs_bf16 = true`)
    let mut ok_r2_bf16 = make_r2_bundles();
    if let Some(b15) = ok_r2_bf16.get_mut(15) {
        b15.attrs.output_shape = Some(mk_sh(ElementType::Bf16, &[4, 4]));
    }
    assert_eq!(
        FlashAttentionPatternFusionPass
            .fuse_instruction_bundles(&mut ok_r2_bf16, &[26], 16_384)
            .fused_attention_ops,
        1
    );

    // Rejection mutations across `try_match_at_dot2` (`714..1013`)
    let set_b = |idx: usize, f: Box<dyn FnOnce(&mut TpuInstructionBundle)>| -> BundleMutator {
        Box::new(move |bs: &mut Vec<TpuInstructionBundle>| {
            if let Some(b) = bs.get_mut(idx) {
                f(b);
            }
        })
    };
    let mut_cases: Vec<BundleMutator> = vec![
        set_b(16, Box::new(|b| b.operand_slots = vec![25])), // `dot2.operand_slots.len() != 2`
        set_b(16, Box::new(|b| b.attrs.input_shapes.clear())), // `715`
        set_b(16, Box::new(|b| b.attrs.input_shapes.truncate(1))), // `718`
        set_b(
            16,
            Box::new(move |b| {
                if let Some(s0) = b.attrs.input_shapes.first_mut() {
                    *s0 = mk_sh(ElementType::F32, &[4]);
                }
            }),
        ), // `721: rank == 1`
        set_b(
            16,
            Box::new(move |b| {
                if let Some(s1) = b.attrs.input_shapes.get_mut(1) {
                    *s1 = mk_sh(ElementType::F32, &[1, 4, 8]);
                }
            }),
        ), // `721: v_sh rank != rank`
        set_b(16, Box::new(|b| b.attrs.dot_lhs_batch_dims = vec![0])), // `736`
        set_b(16, Box::new(|b| b.attrs.dot_rhs_batch_dims = vec![0])), // `737`
        set_b(16, Box::new(|b| b.attrs.dot_lhs_contracting_dims = vec![0])), // `738`
        set_b(16, Box::new(|b| b.attrs.dot_rhs_contracting_dims = vec![1])), // `739`
        set_b(15, Box::new(|b| b.operand_slots.clear())), // `749: conv_b empty ops -> div_b is Convert -> 766`
        set_b(
            16,
            Box::new(|b| {
                if let Some(s0) = b.operand_slots.first_mut() {
                    *s0 = 999;
                }
            }),
        ), // `764: div_slot missing`
        set_b(14, Box::new(|b| b.operand_slots = vec![22])), // `766: div_b len != 2`
        set_b(
            14,
            Box::new(|b| {
                if let Some(s1) = b.operand_slots.get_mut(1) {
                    *s1 = 999;
                }
            }),
        ), // `774: denom_slot missing`
        set_b(13, Box::new(|b| b.opcode = TpuOpCode::NegF32)), // `776: denom_b opcode`
        set_b(13, Box::new(|b| b.attrs.reduce_dims = vec![0])), // `777: denom_b reduce_dims`
        set_b(13, Box::new(|b| b.operand_slots = vec![18])), // `782: denom_b operand != exp_slot`
        Box::new(|bs| {
            if let Some(b14) = bs.get_mut(14)
                && let Some(s0) = b14.operand_slots.first_mut()
            {
                *s0 = 999;
            }
            if let Some(b13) = bs.get_mut(13) {
                b13.operand_slots = vec![999];
            }
        }), // `789: exp_slot missing`
        set_b(12, Box::new(|b| b.opcode = TpuOpCode::NegF32)), // `792: exp_b opcode`
        set_b(12, Box::new(|b| b.operand_slots = vec![999])), // `797: shifted_slot missing`
        set_b(11, Box::new(|b| b.opcode = TpuOpCode::AddF32)), // `800/841: shifted_b != SubF32`
        set_b(11, Box::new(|b| b.operand_slots = vec![18])), // `800/841: shifted_b len != 2`
        set_b(10, Box::new(|b| b.operand_slots = vec![19])), // `817: clamp_b len != 2 -> max_b is MaxF32 -> 833`
        set_b(10, Box::new(|b| b.operand_slots = vec![19, 10])), // `823 F: neither clamp arg <= -1e30`
        set_b(
            11,
            Box::new(|b| {
                if let Some(s1) = b.operand_slots.get_mut(1) {
                    *s1 = 999;
                }
            }),
        ), // `828: max_b missing`
        set_b(
            9,
            Box::new(|b| b.attrs.reduce_op_kind = crate::types::CollectiveReductionOp::Sum),
        ), // `832 F, 833 T`
        set_b(9, Box::new(|b| b.attrs.reduce_dims = vec![0])),   // `834`
        set_b(9, Box::new(|b| b.operand_slots = vec![17])),      // `835`
        Box::new(|bs| {
            if let Some(b8) = bs.get_mut(8) {
                b8.operand_slots = vec![3, 17];
            }
            if let Some(b9) = bs.get_mut(9) {
                b9.operand_slots = vec![18];
            }
        }), // `855 F -> dot1_slot = 18 (Select) -> 913`
        set_b(8, Box::new(|b| b.operand_slots = vec![3, 17, 10])), // `860 F (-0.5 > -1e4)`
        set_b(7, Box::new(|b| b.operand_slots = vec![16])), // `890 F -> dot1_slot = 17 (Mul) -> 913`
        set_b(
            7,
            Box::new(|b| {
                b.opcode = TpuOpCode::DivF32;
                b.operand_slots = vec![10, 16];
            }),
        ), // `901 F`
        set_b(7, Box::new(|b| b.operand_slots = vec![16, 16])), // `902 F`
        set_b(7, Box::new(|b| b.operand_slots = vec![10, 999])), // `911: dot1 missing`
        set_b(6, Box::new(|b| b.operand_slots = vec![14])), // `913: dot1 len != 2`
        set_b(6, Box::new(|b| b.attrs.input_shapes.clear())), // `917`
        set_b(6, Box::new(|b| b.attrs.input_shapes.truncate(1))), // `920`
        set_b(
            6,
            Box::new(move |b| {
                if let Some(s0) = b.attrs.input_shapes.first_mut() {
                    *s0 = mk_sh(ElementType::F32, &[4]);
                }
            }),
        ), // `922: q_sh rank`
        set_b(
            6,
            Box::new(move |b| {
                if let Some(s1) = b.attrs.input_shapes.get_mut(1) {
                    *s1 = mk_sh(ElementType::F32, &[4]);
                }
            }),
        ), // `922: k_sh rank`
        set_b(6, Box::new(|b| b.attrs.dot_lhs_batch_dims = vec![0])), // `935`
        set_b(6, Box::new(|b| b.attrs.dot_rhs_batch_dims = vec![0])), // `936`
        set_b(6, Box::new(|b| b.attrs.dot_lhs_contracting_dims = vec![0])), // `937`
        set_b(6, Box::new(|b| b.attrs.dot_rhs_contracting_dims = vec![1])), // `981: !k_layout_valid`
        set_b(
            16,
            Box::new(|b| {
                // `v_was_transposed = true` (`985`)
                if let Some(s1) = b.operand_slots.get_mut(1) {
                    *s1 = 15;
                }
            }),
        ),
        set_b(
            5,
            Box::new(move |b| {
                // `k_shape.dims != v_shape.dims` (`985`)
                b.attrs.input_shapes = vec![mk_sh(ElementType::F32, &[5, 8])];
            }),
        ),
        Box::new(move |bs| {
            // `head_dim == 0` (`1011`)
            if let Some(b3) = bs.get_mut(3) {
                b3.attrs.input_shapes = vec![mk_sh(ElementType::Bf16, &[4, 0])];
            }
            if let Some(b4) = bs.get_mut(4)
                && let Some(s0) = b4.attrs.input_shapes.first_mut()
            {
                *s0 = mk_sh(ElementType::F32, &[4, 0]);
            }
        }),
    ];
    for mutate in mut_cases {
        let mut cand = make_r2_bundles();
        mutate(&mut cand);
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles(&mut cand, &[26], 16_384)
                .fused_attention_ops,
            0
        );
    }

    // Optional Q-peel non-matching guards (`972 F`, `980 F`, `988 F`, `989 F`, `990 F`) that
    // leave `q_slot` unpeeled and still fuse cleanly into `FlashAttentionFused`.
    let q_unpeeled_cases: Vec<BundleMutator> = vec![
        set_b(4, Box::new(|b| b.operand_slots = vec![13])),
        set_b(4, Box::new(|b| b.operand_slots = vec![13, 13])),
        set_b(3, Box::new(|b| b.operand_slots.clear())),
        set_b(3, Box::new(|b| b.attrs.input_shapes.clear())),
        set_b(
            3,
            Box::new(move |b| {
                b.attrs.input_shapes = vec![mk_sh(ElementType::Bf16, &[4, 9])];
            }),
        ),
    ];
    for mutate in q_unpeeled_cases {
        let mut cand = make_r2_bundles();
        mutate(&mut cand);
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles(&mut cand, &[26], 16_384)
                .fused_attention_ops,
            1
        );
    }

    // Rank-3 `batch_size == 0` (`1011`) and `v_head_dim != head_dim` (`1011`)
    let mut r3_zero_batch = make_r2_bundles();
    let sh_3d_0 = mk_sh(ElementType::F32, &[0, 4, 8]);
    let sh_3d_qk = mk_sh(ElementType::F32, &[0, 4, 4]);
    if let Some(b3) = r3_zero_batch.get_mut(3) {
        b3.attrs.input_shapes = vec![mk_sh(ElementType::Bf16, &[0, 4, 8])];
    }
    if let Some(b4) = r3_zero_batch.get_mut(4)
        && let Some(s0) = b4.attrs.input_shapes.first_mut()
    {
        *s0 = sh_3d_0.clone();
    }
    if let Some(b5) = r3_zero_batch.get_mut(5) {
        b5.attrs.input_shapes = vec![sh_3d_0.clone()];
        b5.attrs.permutation = vec![0, 2, 1];
    }
    if let Some(b6) = r3_zero_batch.get_mut(6) {
        b6.attrs.input_shapes = vec![sh_3d_0.clone(), mk_sh(ElementType::F32, &[0, 8, 4])];
        b6.attrs.dot_lhs_batch_dims = vec![0];
        b6.attrs.dot_rhs_batch_dims = vec![0];
        b6.attrs.dot_lhs_contracting_dims = vec![2];
        b6.attrs.dot_rhs_contracting_dims = vec![1];
    }
    if let Some(b9) = r3_zero_batch.get_mut(9) {
        b9.attrs.reduce_dims = vec![2];
    }
    if let Some(b13) = r3_zero_batch.get_mut(13) {
        b13.attrs.reduce_dims = vec![2];
    }
    if let Some(b16) = r3_zero_batch.get_mut(16) {
        b16.attrs.input_shapes = vec![sh_3d_qk, sh_3d_0];
        b16.attrs.dot_lhs_batch_dims = vec![0];
        b16.attrs.dot_rhs_batch_dims = vec![0];
        b16.attrs.dot_lhs_contracting_dims = vec![2];
        b16.attrs.dot_rhs_contracting_dims = vec![1];
    }
    assert_eq!(
        FlashAttentionPatternFusionPass
            .fuse_instruction_bundles(&mut r3_zero_batch, &[26], 16_384)
            .fused_attention_ops,
        0
    );

    let mut r2_v_dim_mis = make_r2_bundles();
    if let Some(b3) = r2_v_dim_mis.get_mut(3) {
        b3.attrs.input_shapes = vec![mk_sh(ElementType::Bf16, &[4, 16])];
    }
    if let Some(b4) = r2_v_dim_mis.get_mut(4)
        && let Some(s0) = b4.attrs.input_shapes.first_mut()
    {
        *s0 = mk_sh(ElementType::F32, &[4, 16]);
    }
    assert_eq!(
        FlashAttentionPatternFusionPass
            .fuse_instruction_bundles(&mut r2_v_dim_mis, &[26], 16_384)
            .fused_attention_ops,
        0
    );

    // Unmasked, unscaled SDPA (`878 F`, `971 F`), missing `scores_after_mask` in `index` (`877 F`, `912 F`),
    // and rank-3 empty `dot_*_contracting_dims` rejections (`750 F`, `755 F`, `949 F`, `954 F`):
    let sh_3d_qd = mk_sh(ElementType::F32, &[1, 4, 8]);
    let sh_3d_qk_ok = mk_sh(ElementType::F32, &[1, 4, 4]);
    let make_r3_minimal = || -> Vec<TpuInstructionBundle> {
        vec![
            mk_b(
                TpuOpCode::Convert,
                &[0],
                9,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::Bf16, &[1, 4, 8])],
                    output_shape: Some(sh_3d_qd.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::DotGeneralF32,
                &[9, 1],
                10,
                InstructionAttrs {
                    input_shapes: vec![sh_3d_qd.clone(), sh_3d_qd.clone()],
                    output_shape: Some(sh_3d_qk_ok.clone()),
                    dot_lhs_batch_dims: vec![0],
                    dot_rhs_batch_dims: vec![0],
                    dot_lhs_contracting_dims: vec![2],
                    dot_rhs_contracting_dims: vec![2],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::ReduceMax,
                &[10],
                11,
                InstructionAttrs {
                    reduce_dims: vec![2],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::SubF32,
                &[10, 11],
                12,
                InstructionAttrs::default(),
            ),
            mk_b(TpuOpCode::ExpF32, &[12], 13, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::ReduceSumF32,
                &[13],
                14,
                InstructionAttrs {
                    reduce_dims: vec![2],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::DivF32,
                &[13, 14],
                15,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::DotGeneralF32,
                &[15, 2],
                16,
                InstructionAttrs {
                    input_shapes: vec![sh_3d_qk_ok.clone(), sh_3d_qd.clone()],
                    output_shape: Some(sh_3d_qd.clone()),
                    dot_lhs_batch_dims: vec![0],
                    dot_rhs_batch_dims: vec![0],
                    dot_lhs_contracting_dims: vec![2],
                    dot_rhs_contracting_dims: vec![1],
                    ..InstructionAttrs::default()
                },
            ),
        ]
    };
    let mut r3_ok = make_r3_minimal();
    assert_eq!(
        FlashAttentionPatternFusionPass
            .fuse_instruction_bundles(&mut r3_ok, &[16], 16_384)
            .fused_attention_ops,
        1
    );
    for r3_mut in [
        |bs: &mut Vec<TpuInstructionBundle>| {
            if let Some(b7) = bs.get_mut(7) {
                b7.attrs.dot_lhs_contracting_dims.clear();
                b7.attrs.dot_rhs_contracting_dims.clear();
            }
        },
        |bs: &mut Vec<TpuInstructionBundle>| {
            if let Some(b1) = bs.get_mut(1) {
                b1.attrs.dot_lhs_contracting_dims.clear();
                b1.attrs.dot_rhs_contracting_dims.clear();
            }
        },
        |bs: &mut Vec<TpuInstructionBundle>| {
            if let Some(b2) = bs.get_mut(2) {
                b2.operand_slots = vec![0];
            }
            if let Some(b3) = bs.get_mut(3) {
                b3.operand_slots = vec![0, 11];
            }
        },
    ] {
        let mut r3_bad = make_r3_minimal();
        r3_mut(&mut r3_bad);
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles(&mut r3_bad, &[16], 16_384)
                .fused_attention_ops,
            0
        );
    }

    // 4. `fold_single_consumer_4d_slices` & `prune_dead_pure_bundles` edge branches (`641..692`, `1067..1085`)
    let fa_base = mk_b(
        TpuOpCode::FlashAttentionFused,
        &[0, 1, 2],
        10,
        InstructionAttrs::default(),
    );
    let mut slice_test = vec![
        // Already has `slice_limits` (`642`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            8,
            InstructionAttrs {
                slice_limits: vec![1, 1, 1, 1],
                ..InstructionAttrs::default()
            },
        ),
        // Multi-consumer `use_counts != Some(1)` (`644`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            9,
            InstructionAttrs::default(),
        ),
        mk_b(TpuOpCode::AddF32, &[9, 9], 90, InstructionAttrs::default()),
        // Single consumer that is NOT `Slice` (`649 F`)
        fa_base,
        mk_b(TpuOpCode::NegF32, &[10], 91, InstructionAttrs::default()),
        // Single consumer `Slice` with invalid starts/limits/strides (`661..674`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            11,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Slice,
            &[11],
            92,
            InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![1, 1],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            12,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Slice,
            &[12],
            93,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            13,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Slice,
            &[13],
            94,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 1, 1],
                slice_strides: vec![2, 1, 1, 1],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            14,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Slice,
            &[14],
            95,
            InstructionAttrs {
                slice_starts: vec![1, 0, 0, 0],
                slice_limits: vec![1, 1, 1, 1],
                slice_strides: vec![1, 1, 1, 1],
                ..InstructionAttrs::default()
            },
        ),
        // Valid 4D `Slice` with EMPTY `slice_strides` AND `output_shape = None` (`660 T`, `682 F`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            15,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Slice,
            &[15],
            96,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 1, 1],
                slice_strides: Vec::new(),
                output_shape: None,
                ..InstructionAttrs::default()
            },
        ),
    ];
    FlashAttentionPatternFusionPass::fold_single_consumer_4d_slices(
        &mut slice_test,
        &[8, 90, 91, 92, 93, 94, 95, 96],
    );

    // Chained secondary `Slice` refinement (`refine_folded_4d_slice_window` + `Reshape` peeling)
    let fa_2x8 = FlashAttentionFusionAttr {
        batch_size: 2,
        num_q_heads: 8,
        num_kv_heads: 2,
        gqa_ratio: GqaHeadRatio::new(8, 2).unwrap_or(GqaHeadRatio(4)),
        q_seq_len: 32,
        kv_seq_len: 32,
        head_dim: 16,
        scale_bits: 0.25_f32.to_bits(),
        mask_kind: AttentionMaskKind::CausalLowerTriangular,
        quantize_probs_bf16: true,
    };
    let sh_2d_sub = mk_sh(ElementType::F32, &[8, 4]);
    let sh_4d_sub = mk_sh(ElementType::F32, &[1, 1, 8, 4]);
    // Direct unit tests for `refine_folded_4d_slice_window` guard branches
    assert!(
        FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
            &[0, 0],
            &[1, 1, 8, 8],
            &mk_b(TpuOpCode::Slice, &[1], 2, InstructionAttrs::default()),
        )
        .is_none()
    );
    assert!(
        FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
            &[0, 0, 0, 0],
            &[1, 1],
            &mk_b(TpuOpCode::Slice, &[1], 2, InstructionAttrs::default()),
        )
        .is_none()
    );
    assert!(
        FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
            &[0, 0, 0, 0],
            &[1, 1, 16, 16],
            &mk_b(TpuOpCode::NegF32, &[1], 2, InstructionAttrs::default()),
        )
        .is_none()
    );
    assert!(
        FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
            &[0, 0, 0, 0],
            &[1, 1, 16, 16],
            &mk_b(TpuOpCode::Slice, &[1, 2], 3, InstructionAttrs::default()),
        )
        .is_none()
    );
    for bad_attrs in [
        InstructionAttrs {
            slice_starts: vec![0, 0],
            slice_limits: vec![4, 4],
            slice_strides: vec![2, 1],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![0, 0],
            slice_limits: vec![4],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![4, 0],
            slice_limits: vec![4, 4],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![0, 0],
            slice_limits: vec![20, 4],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![0, 0],
            slice_limits: vec![4, 20],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![0, 0, 0],
            slice_limits: vec![1, 1, 1],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![0, 0, 0, 0],
            slice_limits: vec![2, 1, 4, 4],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![0, 0, 0, 0],
            slice_limits: vec![1, 2, 4, 4],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![0, 0, 0, 0],
            slice_limits: vec![1, 1, 20, 4],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            slice_starts: vec![0, 0, 0, 0],
            slice_limits: vec![1, 1, 4, 20],
            ..InstructionAttrs::default()
        },
    ] {
        assert!(
            FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
                &[0, 0, 0, 0],
                &[1, 1, 16, 16],
                &mk_b(TpuOpCode::Slice, &[1], 2, bad_attrs),
            )
            .is_none()
        );
    }
    // 2D slice when `b1 - b0 > 1` or `h1 - h0 > 1`
    let valid_2d_sl = mk_b(
        TpuOpCode::Slice,
        &[1],
        2,
        InstructionAttrs {
            slice_starts: vec![0, 0],
            slice_limits: vec![4, 4],
            slice_strides: vec![1, 1],
            ..InstructionAttrs::default()
        },
    );
    assert!(
        FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
            &[0, 0, 0, 0],
            &[2, 1, 16, 16],
            &valid_2d_sl,
        )
        .is_none()
    );
    assert!(
        FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
            &[0, 0, 0, 0],
            &[1, 2, 16, 16],
            &valid_2d_sl,
        )
        .is_none()
    );

    let mut chained_bundles = vec![
        // Case A: `FA -> Slice(4D) -> Reshape -> Slice(2D)` with `Some(output_shape)`
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            10,
            InstructionAttrs {
                flash_attention: Some(fa_2x8),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[10],
            11,
            InstructionAttrs {
                slice_starts: vec![1, 2, 0, 0],
                slice_limits: vec![2, 3, 32, 16],
                slice_strides: vec![1, 1, 1, 1],
                output_shape: Some(mk_sh(ElementType::F32, &[1, 1, 32, 16])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[11],
            12,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[32, 16])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[12],
            13,
            InstructionAttrs {
                slice_starts: vec![4, 2],
                slice_limits: vec![12, 6],
                slice_strides: Vec::new(),
                output_shape: Some(sh_2d_sub),
                ..InstructionAttrs::default()
            },
        ),
        // Case B: `FA -> Slice(4D) -> Slice(4D)` with `output_shape = None`
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            20,
            InstructionAttrs {
                flash_attention: Some(fa_2x8),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[20],
            21,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![2, 4, 32, 16],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[21],
            22,
            InstructionAttrs {
                slice_starts: vec![0, 1, 0, 0],
                slice_limits: vec![1, 2, 8, 4],
                slice_strides: vec![1, 1, 1, 1],
                output_shape: None,
                ..InstructionAttrs::default()
            },
        ),
        // Case C: `FA -> Slice(4D)` consumed by multi-use (`!single_consumer`) and non-Slice
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            30,
            InstructionAttrs {
                flash_attention: Some(fa_2x8),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[30],
            31,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 8, 4],
                output_shape: Some(sh_4d_sub),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::NegF32, &[31], 32, InstructionAttrs::default()),
    ];
    FlashAttentionPatternFusionPass::fold_single_consumer_4d_slices(
        &mut chained_bundles,
        &[13, 22, 32],
    );
    assert_eq!(
        chained_bundles.first().map(|b| &b.attrs.slice_limits),
        Some(&vec![2, 3, 12, 6])
    );
    assert_eq!(
        chained_bundles.get(4).map(|b| &b.attrs.slice_limits),
        Some(&vec![1, 2, 8, 4])
    );

    // `prune_dead_pure_bundles` with side-effecting `Send` and nested `sub_computations`
    let mut prune_list = vec![
        mk_const_f32(1, 2.0),
        mk_const_f32(2, 3.0),
        mk_b(TpuOpCode::Send, &[1], 3, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::While,
            &[],
            4,
            InstructionAttrs {
                sub_computations: vec![vec![mk_b(
                    TpuOpCode::NegF32,
                    &[2],
                    5,
                    InstructionAttrs::default(),
                )]],
                ..InstructionAttrs::default()
            },
        ),
    ];
    prune_dead_pure_bundles(&mut prune_list, &[4]);
    assert_eq!(prune_list.len(), 4);
}
