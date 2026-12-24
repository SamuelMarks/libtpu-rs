//! SPMD collectives, `ThreeFry`/`Philox` PRNG, fused elementwise DAG, and bundle tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Closes 100% line, function, and branch coverage across [`SpmdCollectiveRendezvousEngine`] sub-byte / `F64` / unaligned fallbacks, [`FusedExtInputView::read_strided`],
///
/// `Threefry` planar/uniform/normal/randint odd & empty lane tails, `eval_erf_inv_f64` zero-derivative guard, [`SimulatedTpuHal::eval_fused_elementwise_dag_f32`] micro-ops, `F64` unary/binary evaluators, and [`SimulatedTpuHal::eval_bundle_with_attrs`] arms.
#[test]
#[allow(clippy::too_many_lines)]
fn test_eval_collectives_prng_fused_dag_and_bundle_branches() {
    use crate::compiler::{
        FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction, FusedOperandSource,
        PrngKeyInputMode, RngDistributionFusionAttr,
    };
    use crate::types::{FusionKind, FusionRegionId};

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

    // 1. SpmdCollectiveRendezvousEngine::reduce_group_native_bytes unaligned byte_len guards
    for et in [ElementType::F32, ElementType::Bf16, ElementType::S32] {
        assert_eq!(
            SpmdCollectiveRendezvousEngine::reduce_group_native_bytes(
                et,
                CollectiveReductionOp::Sum,
                &[&[1_u8][..]],
                &[0],
            ),
            None
        );
    }

    // Unaligned F32 fallback in execute_rendezvous (L535 F)
    let unaligned_f32 = SpmdCollectiveRendezvousEngine::execute_rendezvous(
        TpuOpCode::AllReduceSumF32,
        ElementType::F32,
        &[vec![1_u8, 2, 3], vec![4_u8, 5, 6]],
        &InstructionAttrs::default(),
    );
    assert_eq!(unaligned_f32.len(), 2);

    // Sub-byte S4 CollectivePermute with valid and out-of-range source_target_pairs (L509 F, L609..621)
    let s4_rep0 = ElementType::S4.pack_from_f64_slice(&[1.0, 2.0]);
    let s4_rep1 = ElementType::S4.pack_from_f64_slice(&[3.0, 4.0]);
    let perm_attrs = InstructionAttrs {
        source_target_pairs: vec![(0, 1), (99, 0), (0, 99)],
        ..InstructionAttrs::default()
    };
    let s4_perm = SpmdCollectiveRendezvousEngine::execute_rendezvous(
        TpuOpCode::CollectivePermute,
        ElementType::S4,
        &[s4_rep0, s4_rep1],
        &perm_attrs,
    );
    assert_eq!(s4_perm.len(), 2);

    // F64 general collective evaluation across AllReduce (Max/Min/Product/Sum), AllGather,
    // ReduceScatter, CollectivePermute (ring), AllToAll, plus empty valid_members group
    let f64_r0 = ElementType::F64.pack_from_f64_slice(&[2.0, 4.0]);
    let f64_r1 = ElementType::F64.pack_from_f64_slice(&[3.0, 5.0]);
    for red_kind in [
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Sum,
    ] {
        let attrs = InstructionAttrs {
            reduce_op_kind: red_kind,
            replica_groups: vec![vec![99], vec![0, 1]],
            ..InstructionAttrs::default()
        };
        let res = SpmdCollectiveRendezvousEngine::execute_rendezvous(
            TpuOpCode::AllReduceSumF32,
            ElementType::F64,
            &[f64_r0.clone(), f64_r1.clone()],
            &attrs,
        );
        assert_eq!(res.len(), 2);
    }
    for op in [
        TpuOpCode::AllGather,
        TpuOpCode::ReduceScatter,
        TpuOpCode::CollectivePermute,
        TpuOpCode::AllToAll,
    ] {
        let res = SpmdCollectiveRendezvousEngine::execute_rendezvous(
            op,
            ElementType::F64,
            &[f64_r0.clone(), f64_r1.clone()],
            &InstructionAttrs::default(),
        );
        assert_eq!(res.len(), 2);
    }

    // 2. FusedExtInputView::read_strided short-slice fallback & PredBytes true/false
    let stride8 = FusedExternalInputStride {
        repeat_inner: 1,
        mod_len: 8,
    };
    assert_eq!(FusedExtInputView::F32(&[3.5]).read_strided(5, stride8), 3.5);
    assert_eq!(
        FusedExtInputView::PredBytes(&[1]).read_strided(0, stride8),
        1.0
    );
    assert_eq!(
        FusedExtInputView::PredBytes(&[0]).read_strided(5, stride8),
        0.0
    );

    // 3. Threefry odd/short/zero output_elems tails + erf_inv_f64 zero-deriv + 4-byte ScalarSeed
    for (hl, oe) in [(8_usize, 15_usize), (8, 7), (2, 3), (1, 0)] {
        let mut u_buf = vec![0_u32; 16];
        SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([1, 2], hl, oe, &mut u_buf);
        let mut f_unif = vec![0.0_f32; 16];
        SimulatedTpuHal::eval_threefry2x32_uniform_f32([1, 2], hl, oe, 9, 0.0, 1.0, &mut f_unif);
        let mut f_norm = vec![0.0_f32; 16];
        SimulatedTpuHal::eval_threefry2x32_normal_f32([1, 2], hl, oe, &mut f_norm);
        let mut i_rand = vec![0_i32; 16];
        SimulatedTpuHal::eval_threefry2x32_randint_i32([1, 2], hl, oe, -5, 5, &mut i_rand);
    }
    assert!(SimulatedTpuHal::eval_erf_inv_f64(1.0 - 1e-12).is_infinite());
    assert_eq!(
        SimulatedTpuHal::decode_prng_key_bytes(
            PrngKeyInputMode::ScalarSeed,
            &[&7_u32.to_le_bytes()]
        ),
        [0, 7]
    );

    // 4. eval_threefry2x32_fused_bundle missing arms (default 1-operand, KeySplit->f32, UniformF32 iota, NormalF32 iota)
    let default_prng = SimulatedTpuHal::eval_bundle_with_attrs(
        &mk_bundle(TpuOpCode::Threefry2x32Fused, InstructionAttrs::default()),
        ElementType::U32,
        &[&9_u32.to_le_bytes()],
    );
    assert_eq!(default_prng.len(), 16);

    for stream_mode in [
        crate::compiler::ThreefryStreamCombineMode::PlanarConcat,
        crate::compiler::ThreefryStreamCombineMode::PartitionableXor,
    ] {
        for fusion in [
            RngDistributionFusionAttr::KeySplit {
                key_mode: PrngKeyInputMode::ScalarSeed,
                num_keys: 2,
                convert_to_f32: true,
            },
            RngDistributionFusionAttr::UniformF32 {
                key_mode: PrngKeyInputMode::ScalarSeed,
                half_lanes: 4,
                output_elems: 4,
                iota_counters: true,
                mantissa_shift: 9,
                const_minval_bits: Some(0.0_f32.to_bits()),
                const_maxval_bits: Some(1.0_f32.to_bits()),
            },
            RngDistributionFusionAttr::NormalF32 {
                key_mode: PrngKeyInputMode::ScalarSeed,
                half_lanes: 4,
                output_elems: 4,
                iota_counters: true,
            },
            RngDistributionFusionAttr::RandIntI32 {
                key_mode: PrngKeyInputMode::ScalarSeed,
                half_lanes: 4,
                output_elems: 4,
                const_minval: Some(-5),
                const_maxval: Some(5),
            },
        ] {
            let b = mk_bundle(
                TpuOpCode::Threefry2x32Fused,
                InstructionAttrs {
                    prng_fusion: Some(fusion),
                    prng_stream_mode: stream_mode,
                    ..InstructionAttrs::default()
                },
            );
            assert_eq!(
                SimulatedTpuHal::eval_threefry2x32_fused_bundle(&b, &[&9_u32.to_le_bytes()]).len(),
                16
            );
        }
    }
    assert_eq!(
        SimulatedTpuHal::eval_threefry2x32_explicit_stream_u32([1, 2], &[0, 0], &[0, 1], 2, true)
            .len(),
        2
    );
    let mut wrap_u = [0.0_f32; 4];
    SimulatedTpuHal::eval_threefry2x32_uniform_f32([1, 2], 2, 4, 9, 0.0, 1.0, &mut wrap_u);
    SimulatedTpuHal::eval_threefry2x32_normal_f32([1, 2], 2, 4, &mut wrap_u);
    let mut wrap_ri = [0_i32; 4];
    SimulatedTpuHal::eval_threefry2x32_randint_i32([1, 2], 2, 4, 0, 8, &mut wrap_ri);

    // 5. eval_fused_elementwise_dag_f32 empty guards, implicit stride fallback, and all unary/binary micro-ops
    let mut scratch = Vec::new();
    let mut dag_out = [0.0_f32; 4];
    let empty_ops_dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(1),
        output_elems: 4,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: Vec::new(),
        ops: Vec::new(),
    };
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(
        &FusedElementwiseDag {
            output_elems: 0,
            ..empty_ops_dag.clone()
        },
        &[],
        &mut scratch,
        &mut dag_out,
    );
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(
        &empty_ops_dag,
        &[],
        &mut scratch,
        &mut dag_out,
    );

    let sign_inputs = [f32::NAN, 1.25_f32, -0.75_f32, 0.0_f32];
    let pos_inputs = [0.25_f32, 1.5_f32, 0.5_f32, 0.75_f32];
    let mut ops = vec![
        FusedMicroInstruction {
            opcode: TpuOpCode::Sign,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::InlineConstF32(0),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        },
        FusedMicroInstruction {
            opcode: TpuOpCode::SubF32,
            dst_reg: 1,
            src0: FusedOperandSource::ExternalInput(1),
            src1: FusedOperandSource::InlineConstF32(0.1_f32.to_bits()),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        },
        FusedMicroInstruction {
            opcode: TpuOpCode::MinF32,
            dst_reg: 1,
            src0: FusedOperandSource::LocalReg(1),
            src1: FusedOperandSource::ExternalInput(1),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        },
        FusedMicroInstruction {
            opcode: TpuOpCode::Pow,
            dst_reg: 1,
            src0: FusedOperandSource::ExternalInput(1),
            src1: FusedOperandSource::InlineConstF32(2.0_f32.to_bits()),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        },
        FusedMicroInstruction {
            opcode: TpuOpCode::Atan2,
            dst_reg: 1,
            src0: FusedOperandSource::LocalReg(1),
            src1: FusedOperandSource::ExternalInput(1),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        },
    ];
    for uop in [
        TpuOpCode::NegF32,
        TpuOpCode::Abs,
        TpuOpCode::Floor,
        TpuOpCode::Ceil,
        TpuOpCode::RoundNearestEven,
        TpuOpCode::RoundNearestAfz,
        TpuOpCode::Sqrt,
        TpuOpCode::Rsqrt,
        TpuOpCode::Cbrt,
        TpuOpCode::ExpF32,
        TpuOpCode::Expm1,
        TpuOpCode::Log,
        TpuOpCode::Log1p,
        TpuOpCode::TanhF32,
        TpuOpCode::Logistic,
        TpuOpCode::Sine,
        TpuOpCode::Cosine,
        TpuOpCode::Tan,
        TpuOpCode::Asin,
        TpuOpCode::Acos,
        TpuOpCode::Atan,
        TpuOpCode::Erf,
        TpuOpCode::Erfc,
        TpuOpCode::ErfInv,
        TpuOpCode::Sinh,
        TpuOpCode::Cosh,
        TpuOpCode::Asinh,
        TpuOpCode::Acosh,
        TpuOpCode::Atanh,
        TpuOpCode::Identity,
    ] {
        ops.push(FusedMicroInstruction {
            opcode: uop,
            dst_reg: 1,
            src0: FusedOperandSource::ExternalInput(1),
            src1: FusedOperandSource::InlineConstF32(0),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        });
    }
    let full_dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(2),
        output_elems: 4,
        num_local_regs: 2,
        output_reg: 1,
        external_strides: Vec::new(),
        ops,
    };
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(
        &full_dag,
        &[
            FusedExtInputView::F32(&sign_inputs),
            FusedExtInputView::F32(&pos_inputs),
        ],
        &mut scratch,
        &mut dag_out,
    );

    // 6. F64 unary & binary opcodes (L2679..2750, L3643..3659)
    let f64_in = ElementType::F64.pack_from_f64_slice(&[0.25, 0.5]);
    for uop in [
        TpuOpCode::TanhF32,
        TpuOpCode::Erf,
        TpuOpCode::ErfInv,
        TpuOpCode::Log,
        TpuOpCode::Sqrt,
        TpuOpCode::Rsqrt,
        TpuOpCode::Sine,
        TpuOpCode::Cosine,
        TpuOpCode::Ceil,
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_unary_op(uop, ElementType::F64, &f64_in).len(),
            16
        );
    }
    for bop in [
        TpuOpCode::SubF32,
        TpuOpCode::DivF32,
        TpuOpCode::MaxF32,
        TpuOpCode::MinF32,
    ] {
        let b = mk_bundle(
            bop,
            InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F64, vec![2]),
                    mk_sh(ElementType::F64, vec![2]),
                ],
                output_shape: Some(mk_sh(ElementType::F64, vec![2])),
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&b, ElementType::F64, &[&f64_in, &f64_in])
                .len(),
            16
        );
    }

    // 7. eval_bundle_with_attrs: FusedElementwise (None + Pred), DiagonalExtract, TraceSum,
    // OuterProductF32, Slice (empty starts + strided bounds), DotGeneralF32 (Bf16 dag skip + Pred extra), Concatenate
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::FusedElementwise, InstructionAttrs::default()),
            ElementType::F32,
            &[&[1_u8, 2, 3, 4]],
        ),
        vec![1, 2, 3, 4]
    );
    let pred_dag_bundle = mk_bundle(
        TpuOpCode::FusedElementwise,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::Pred, vec![4]),
                mk_sh(ElementType::F32, vec![4]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![4])),
            fused_dag: Some(full_dag.clone()),
            ..InstructionAttrs::default()
        },
    );
    let f32_4 = ElementType::F32.pack_from_f64_slice(&[0.25, 0.5, 0.75, 0.5]);
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &pred_dag_bundle,
            ElementType::F32,
            &[&[1_u8, 0, 1, 0], &f32_4],
        )
        .len(),
        16
    );

    let mat2x2_attrs = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![2, 2])],
        output_shape: Some(mk_sh(ElementType::F32, vec![2])),
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::DiagonalExtract, mat2x2_attrs.clone()),
            ElementType::F32,
            &[&f32_4],
        )
        .len(),
        8
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::TraceSum, mat2x2_attrs),
            ElementType::F32,
            &[&f32_4],
        )
        .len(),
        4
    );
    let vec2 = ElementType::F32.pack_from_f64_slice(&[2.0, 3.0]);
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::OuterProductF32, InstructionAttrs::default()),
            ElementType::F32,
            &[&vec2, &vec2],
        )
        .len(),
        16
    );

    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Slice, InstructionAttrs::default()),
            ElementType::F32,
            &[&f32_4],
        ),
        f32_4
    );
    let strided_slice_attrs = InstructionAttrs {
        input_shapes: vec![mk_sh(ElementType::F32, vec![4])],
        slice_starts: vec![1],
        slice_limits: vec![3],
        slice_strides: vec![2],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_bundle(TpuOpCode::Slice, strided_slice_attrs),
            ElementType::F32,
            &[&f32_4],
        )
        .len(),
        4
    );

    // DotGeneralF32 with fused_dag: (a) out_elem_type == Bf16 (skip dag), (b) out_elem_type == F32 with Pred extra operand
    let dot_bf16_dag = mk_bundle(
        TpuOpCode::DotGeneralF32,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 2]),
                mk_sh(ElementType::F32, vec![2, 2]),
            ],
            output_shape: Some(mk_sh(ElementType::Bf16, vec![2, 2])),
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            fused_dag: Some(full_dag.clone()),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &dot_bf16_dag,
            ElementType::Bf16,
            &[&f32_4, &f32_4],
        )
        .len(),
        8
    );
    let dot_pred_dag = mk_bundle(
        TpuOpCode::DotGeneralF32,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2, 2]),
                mk_sh(ElementType::F32, vec![2, 2]),
                mk_sh(ElementType::Pred, vec![4]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![2, 2])),
            dot_lhs_contracting_dims: vec![1],
            dot_rhs_contracting_dims: vec![0],
            fused_dag: Some(full_dag),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &dot_pred_dag,
            ElementType::F32,
            &[&f32_4, &f32_4, &[1_u8, 0, 1, 0]],
        )
        .len(),
        16
    );

    // Concatenate with concat_dim == 0 && operands.len() == 2 && !input_shapes.is_empty() (L4989 T)
    let concat_b = mk_bundle(
        TpuOpCode::Concatenate,
        InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F32, vec![2]),
                mk_sh(ElementType::F32, vec![2]),
            ],
            output_shape: Some(mk_sh(ElementType::F32, vec![4])),
            concat_dim: 0,
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&concat_b, ElementType::F32, &[&vec2, &vec2]).len(),
        16
    );

    // 8. `FusedExtInputView::Bf16Bytes` (`read_strided` contiguous/scalar/empty, `load_strip` contiguous/truncated/strided)
    // and `eval_fused_elementwise_dag_to_typed_bytes` (`ElementType::Bf16`, single-thread + `>= 262_144` parallel):
    let bf16_pair = ElementType::Bf16.pack_from_f64_slice(&[1.5, -2.0]);
    let contig_s2 = FusedExternalInputStride::contiguous(2);
    assert_eq!(
        FusedExtInputView::Bf16Bytes(&bf16_pair).read_strided(1, contig_s2),
        -2.0_f32
    );
    assert_eq!(
        FusedExtInputView::Bf16Bytes(&bf16_pair[..2]).read_strided(1, contig_s2),
        1.5_f32
    );
    assert_eq!(
        FusedExtInputView::Bf16Bytes(&[]).read_strided(0, contig_s2),
        0.0_f32
    );

    let bf16_add_dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(77),
        output_elems: 4,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![
            FusedExternalInputStride::contiguous(4),
            FusedExternalInputStride::scalar(4),
        ],
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::AddF32,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::ExternalInput(1),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        }],
    };
    let bf16_4 = ElementType::Bf16.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let bf16_1 = ElementType::Bf16.pack_from_f64_slice(&[0.5]);
    // Contiguous + scalar `Bf16Bytes` via `eval_bundle_with_attrs`:
    let bf16_dag_bundle = mk_bundle(
        TpuOpCode::FusedElementwise,
        InstructionAttrs {
            input_shapes: vec![mk_sh(ElementType::Bf16, vec![4])],
            output_shape: Some(mk_sh(ElementType::Bf16, vec![4])),
            fused_dag: Some(bf16_add_dag.clone()),
            ..InstructionAttrs::default()
        },
    );
    let bf16_out = SimulatedTpuHal::eval_bundle_with_attrs(
        &bf16_dag_bundle,
        ElementType::Bf16,
        &[&bf16_4, &bf16_1],
    );
    assert_eq!(
        ElementType::Bf16.unpack_to_f64_vec(&bf16_out),
        vec![1.5, 2.5, 3.5, 4.5]
    );
    // Truncated contiguous `Bf16Bytes` fallback (`sl.len() < b_off + b_len`):
    assert_eq!(
        SimulatedTpuHal::eval_fused_elementwise_dag_to_typed_bytes(
            &bf16_add_dag,
            &[
                FusedExtInputView::Bf16Bytes(&bf16_4[..4]),
                FusedExtInputView::Bf16Bytes(&bf16_1),
            ],
            ElementType::Bf16,
        )
        .len(),
        8
    );
    // Parallel `>= 262_144` `ElementType::Bf16` output quantization path:
    let big_n = 262_144_usize;
    let big_bf16_dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(78),
        output_elems: big_n,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![FusedExternalInputStride::scalar(big_n)],
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::NegF32,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::InlineConstF32(0),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        }],
    };
    let big_out = SimulatedTpuHal::eval_fused_elementwise_dag_to_typed_bytes(
        &big_bf16_dag,
        &[FusedExtInputView::Bf16Bytes(&bf16_1)],
        ElementType::Bf16,
    );
    assert_eq!(big_out.len(), big_n * 2);

    // Vectorized `eval_fast_vectorizable_exp_f32_strip` normal, subnormal, overflow, Inf, NaN,
    // and non-IEEE (`V4V5eHardwareEup`) profile branches:
    let exp_dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(79),
        output_elems: 5,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![FusedExternalInputStride::contiguous(5)],
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::ExpF32,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::InlineConstF32(0),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        }],
    };
    let mut scratch = Vec::new();
    let clean_in = [-100.0_f32, -2.0, 0.0, 1.5, f32::NEG_INFINITY];
    let mut clean_out = [0.0_f32; 5];
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(
        &exp_dag,
        &[FusedExtInputView::F32(&clean_in)],
        &mut scratch,
        &mut clean_out,
    );
    assert!((clean_out[2] - 1.0_f32).abs() <= 1.0e-7);
    assert!((clean_out[3] - 1.5_f32.exp()).abs() <= 1.0e-6);
    assert_eq!(clean_out[4], 0.0_f32);

    let extreme_in = [-1.0_f32, 95.0, f32::INFINITY, f32::NAN, 88.722_84];
    let mut extreme_out = [0.0_f32; 5];
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(
        &exp_dag,
        &[FusedExtInputView::F32(&extreme_in)],
        &mut scratch,
        &mut extreme_out,
    );
    assert!((extreme_out[0] - (-1.0_f32).exp()).abs() <= 1.0e-6);
    assert_eq!(extreme_out[1], f32::INFINITY);
    assert_eq!(extreme_out[2], f32::INFINITY);
    assert!(extreme_out[3].is_nan());
    assert_eq!(extreme_out[4], f32::INFINITY);

    {
        let _guard =
            ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V4V5eHardwareEup);
        let mut eup_out = [0.0_f32; 5];
        SimulatedTpuHal::eval_fused_elementwise_dag_f32(
            &exp_dag,
            &[FusedExtInputView::F32(&clean_in)],
            &mut scratch,
            &mut eup_out,
        );
        assert!((eup_out[2] - 1.0_f32).abs() <= 1.0e-4);
    }

    // Cover `FusedExtInputView::Bf16Bytes` scalar (`repeat_inner > 1`) AND short modular (`repeat_inner == 1 && mod_len < total`) stride fallbacks
    let bf16_scalar_dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(80),
        output_elems: 4,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![FusedExternalInputStride {
            repeat_inner: 1,
            mod_len: 2,
        }],
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::Abs,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::InlineConstF32(0),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        }],
    };
    let mut bf16_pair = Vec::with_capacity(4);
    bf16_pair.extend_from_slice(&half::bf16::from_f32(-2.0_f32).to_le_bytes());
    bf16_pair.extend_from_slice(&half::bf16::from_f32(-3.0_f32).to_le_bytes());
    let mut bf16_scalar_out = [0.0_f32; 4];
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(
        &bf16_scalar_dag,
        &[FusedExtInputView::Bf16Bytes(&bf16_pair)],
        &mut scratch,
        &mut bf16_scalar_out,
    );
    assert_eq!(bf16_scalar_out, [2.0_f32, 3.0_f32, 2.0_f32, 3.0_f32]);

    let mut bf16_rep_dag = bf16_scalar_dag;
    bf16_rep_dag.external_strides = vec![FusedExternalInputStride::scalar(4)];
    SimulatedTpuHal::eval_fused_elementwise_dag_f32(
        &bf16_rep_dag,
        &[FusedExtInputView::Bf16Bytes(&bf16_pair[..2])],
        &mut scratch,
        &mut bf16_scalar_out,
    );
    assert_eq!(bf16_scalar_out, [2.0_f32; 4]);

    // Cover `dot_conv_contractions` BF16 unary `Sign` branches (`< 128`, odd length, `< 0.0`, `== 0.0`, `> 0.0`)
    assert_eq!(
        SimulatedTpuHal::eval_unary_op(TpuOpCode::Sign, ElementType::Bf16, &[0_u8; 4]).len(),
        4
    );
    assert_eq!(
        SimulatedTpuHal::eval_unary_op(TpuOpCode::Sign, ElementType::Bf16, &[0_u8; 129]).len(),
        128
    );
    let mut mixed_sign_bf16 = Vec::with_capacity(128);
    for idx in 0..64_usize {
        let v = match idx % 3 {
            0 => 2.0_f32,
            1 => -3.0_f32,
            _ => 0.0_f32,
        };
        mixed_sign_bf16.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    let sign_res =
        SimulatedTpuHal::eval_unary_op(TpuOpCode::Sign, ElementType::Bf16, &mixed_sign_bf16);
    assert_eq!(
        &sign_res[0..2],
        &half::bf16::from_f32(1.0_f32).to_le_bytes()
    );
    assert_eq!(
        &sign_res[2..4],
        &half::bf16::from_f32(-1.0_f32).to_le_bytes()
    );
    assert_eq!(
        &sign_res[4..6],
        &half::bf16::from_f32(0.0_f32).to_le_bytes()
    );

    // Cover `windowed_reductions_pad` BF16 binary length/broadcast guard branches
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::AddF32,
            ElementType::Bf16,
            &[0_u8; 3],
            &[0_u8; 4]
        )
        .len(),
        4
    );
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::AddF32,
            ElementType::Bf16,
            &[0_u8; 4],
            &[0_u8; 3]
        )
        .len(),
        4
    );
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(TpuOpCode::AddF32, ElementType::Bf16, &[], &[0_u8; 512])
            .len(),
        512
    );
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(TpuOpCode::AddF32, ElementType::Bf16, &[0_u8; 512], &[])
            .len(),
        512
    );
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::AddF32,
            ElementType::Bf16,
            &[0_u8; 4],
            &[0_u8; 512]
        )
        .len(),
        512
    );
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::AddF32,
            ElementType::Bf16,
            &[0_u8; 512],
            &[0_u8; 4]
        )
        .len(),
        512
    );
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::AddF32,
            ElementType::Bf16,
            &[0_u8; 4],
            &[0_u8; 4]
        )
        .len(),
        4
    );

    // Cover `bundle_dispatch_tail` `CustomCall` `pallas_ragged_paged_attention` (valid `Ok` and invalid fallthrough)
    let mk_sh = |dims: &[i64], et: ElementType| {
        Shape::new(et, dims.to_vec(), None, None).unwrap_or_else(|_| Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        })
    };
    let paged_bundle_ok = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            custom_call_target: String::from("pallas_ragged_paged_attention"),
            input_shapes: vec![
                mk_sh(&[1, 2, 8], ElementType::F32),
                mk_sh(&[2, 16, 4, 8], ElementType::F32),
                mk_sh(&[1, 1], ElementType::S32),
                mk_sh(&[1], ElementType::S32),
            ],
            output_shape: Some(mk_sh(&[1, 2, 8], ElementType::F32)),
            ..InstructionAttrs::default()
        },
    };
    let q_raw = vec![0_u8; 2 * 8 * 4];
    let kv_raw = vec![0_u8; 2 * 16 * 4 * 8 * 4];
    let bt_raw = 0_i32.to_le_bytes();
    let cl_raw = 4_i32.to_le_bytes();
    let paged_out = SimulatedTpuHal::eval_bundle_with_attrs(
        &paged_bundle_ok,
        ElementType::F32,
        &[&q_raw, &kv_raw, &bt_raw, &cl_raw],
    );
    assert_eq!(paged_out.len(), 2 * 8 * 4);
    let paged_err_fallthrough =
        SimulatedTpuHal::eval_bundle_with_attrs(&paged_bundle_ok, ElementType::F32, &[&q_raw]);
    assert_eq!(paged_err_fallthrough.len(), q_raw.len());

    // Cover `sparsecore_linalg_eval` open-addressed `slot_table` collision, OOB table slice zero-fill,
    // and bloom-collision `entry.0 == usize::MAX` miss (`break None`).
    let sc_probe_attr = crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr {
        table_rows: 256,
        feature_width: 4,
        scatter_overwrite: false,
        has_probe_gather: true,
        probe_col_start: 0,
        probe_col_limit: 4,
        probe_col_stride: 1,
    };
    let mut probe_raw_coll = Vec::new();
    for pid in [0_i32, 64, 128] {
        probe_raw_coll.extend_from_slice(&pid.to_le_bytes());
    }
    let short_tbl = vec![0_u8; 2 * 4 * 4];
    let step_two_rows = vec![0_u8; 2 * 4 * 4];
    let probed_coll = SimulatedTpuHal::eval_probed_sparsecore_embedding_update(
        &sc_probe_attr,
        ElementType::F32,
        ElementType::S32,
        &short_tbl,
        &[192, 0],
        &step_two_rows,
        &probe_raw_coll,
        CollectiveReductionOp::Sum,
    );
    assert_eq!(probed_coll.map_or(0, |v| v.len()), 3 * 4 * 4);
}
