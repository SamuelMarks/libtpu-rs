//! Unit tests for typed `FusedElementwise`, linear algebra, `Select`/`Clamp`, and `DotGeneral`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises `try_step_fused_elementwise_typed`, `try_step_linalg_special_typed`, and `try_step_typed_ternary`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_fused_elementwise_linalg_special_and_ternary() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::Bytes(vec![0, 1]),
        TypedRegisterSlot::F32(vec![1.0, 2.0]),
        TypedRegisterSlot::F32(vec![10.0, 20.0]),
        TypedRegisterSlot::F32(vec![5.0]),
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
        TypedRegisterSlot::F32(Vec::new()),
        TypedRegisterSlot::Bytes(Vec::new()),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0]),
        TypedRegisterSlot::default(),
    ];

    assert!(!vm.try_step_fused_elementwise_typed(
        &make_bundle(TpuOpCode::FusedElementwise, &[1], 9),
        &mut regs,
        &mut pool
    ));
    let dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(1),
        output_elems: 2,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![
            FusedExternalInputStride::contiguous(2),
            FusedExternalInputStride::contiguous(2),
            FusedExternalInputStride::contiguous(2),
        ],
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::Select,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::ExternalInput(1),
            src2: FusedOperandSource::ExternalInput(2),
            cmp_dir: 0,
        }],
    };
    let mut fb = make_bundle(TpuOpCode::FusedElementwise, &[0, 1, 2], 9);
    fb.attrs.fused_dag = Some(dag);
    fb.attrs.input_shapes = vec![
        make_shape(ElementType::Pred, &[2]),
        make_shape(ElementType::F32, &[2]),
        make_shape(ElementType::F32, &[2]),
    ];
    assert!(vm.try_step_fused_elementwise_typed(&fb, &mut regs, &mut pool));
    let mut fb_bf16 = fb.clone();
    fb_bf16.operand_slots = vec![0, 1, 0];
    fb_bf16.attrs.input_shapes = vec![
        make_shape(ElementType::Pred, &[2]),
        make_shape(ElementType::F32, &[2]),
    ];
    fb_bf16.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2]));
    assert!(vm.try_step_fused_elementwise_typed(&fb_bf16, &mut regs, &mut pool));
    let mut fb_oob = fb.clone();
    fb_oob.operand_slots = vec![0, 99, 2];
    assert!(!vm.try_step_fused_elementwise_typed(&fb_oob, &mut regs, &mut pool));
    let mut fb_bad = fb;
    fb_bad.operand_slots = vec![0, 7, 2];
    assert!(!vm.try_step_fused_elementwise_typed(&fb_bad, &mut regs, &mut pool));

    assert!(!vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::DiagonalExtract, &[8], 9),
        ElementType::S32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::DiagonalExtract, &[8], 9),
        ElementType::F32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::DiagonalExtract, &[], 9),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::DiagonalExtract, &[99], 9),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::DiagonalExtract, &[7], 9),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::DiagonalExtract, &[8], 9),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut d1d = make_bundle(TpuOpCode::DiagonalExtract, &[8], 9);
    d1d.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    assert!(!vm.try_step_linalg_special_typed(
        &d1d,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    for (op, dims) in [
        (TpuOpCode::DiagonalExtract, &[2_i64, 2][..]),
        (TpuOpCode::DiagonalExtract, &[0, 2][..]),
        (TpuOpCode::TraceSum, &[2, 2][..]),
    ] {
        let mut db = make_bundle(op, &[8], 9);
        db.attrs.input_shapes = vec![make_shape(ElementType::F32, dims)];
        assert!(vm.try_step_linalg_special_typed(
            &db,
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }
    assert!(vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::OuterProductF32, &[1, 4], 9),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::OuterProductF32, &[1], 9),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    for ops in [[99, 1], [1, 99], [7, 1], [1, 7]] {
        assert!(!vm.try_step_linalg_special_typed(
            &make_bundle(TpuOpCode::OuterProductF32, &ops, 9),
            ElementType::F32,
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }
    assert!(!vm.try_step_linalg_special_typed(
        &make_bundle(TpuOpCode::AddF32, &[1, 2], 9),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
}

/// Exercises `try_step_typed_ternary` (`Select` and `Clamp`) across all broadcast and guard arms.
#[test]
fn test_typed_ternary_select_and_clamp_all_branches() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::Bytes(vec![0, 1]),
        TypedRegisterSlot::Bytes(vec![1]),
        TypedRegisterSlot::F32(vec![1.0, 2.0]),
        TypedRegisterSlot::F32(vec![5.0]),
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
        TypedRegisterSlot::F32(Vec::new()),
        TypedRegisterSlot::Bytes(Vec::new()),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::default(),
    ];

    assert!(!vm.try_step_typed_ternary(
        &make_bundle(TpuOpCode::Select, &[0, 2], 8),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_ternary(
        &make_bundle(TpuOpCode::Select, &[0, 2, 2], 8),
        ElementType::S64,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_ternary(
        &make_bundle(TpuOpCode::Select, &[0, 2, 99], 8),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    for (ops, ok) in [
        ([0, 2, 2], true),
        ([1, 2, 2], true),
        ([0, 3, 2], true),
        ([0, 2, 3], true),
        ([0, 7, 2], false),
        ([0, 2, 7], false),
        ([6, 5, 5], false),
        ([0, 4, 4], false),
        ([7, 2, 4], false),
        ([7, 4, 2], false),
    ] {
        assert_eq!(
            vm.try_step_typed_ternary(
                &make_bundle(TpuOpCode::Select, &ops, 8),
                ElementType::F32,
                &mut regs,
                &mut pool
            ),
            ok
        );
    }

    for (ops, ok) in [
        ([2, 2, 2], true),
        ([3, 2, 2], true),
        ([2, 3, 2], true),
        ([2, 2, 3], true),
        ([7, 2, 2], false),
        ([2, 7, 2], false),
        ([2, 2, 7], false),
        ([5, 5, 5], false),
        ([2, 4, 4], false),
        ([4, 2, 4], false),
        ([4, 4, 2], false),
    ] {
        assert_eq!(
            vm.try_step_typed_ternary(
                &make_bundle(TpuOpCode::Clamp, &ops, 8),
                ElementType::F32,
                &mut regs,
                &mut pool
            ),
            ok
        );
    }
    assert!(!vm.try_step_typed_ternary(
        &make_bundle(TpuOpCode::AddF32, &[2, 2, 2], 8),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
}

/// Exercises `try_step_dot_general_typed` across 2D, 3D batched, transpose modes, epilogue DAGs, and guards.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_dot_general_2d_3d_transposes_epilogue_and_guards() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        TypedRegisterSlot::F32(vec![1.0, 0.5, 2.0, 1.5, 3.0, 2.5]),
        TypedRegisterSlot::F32(vec![1.0; 12]),
        TypedRegisterSlot::Bytes(vec![1, 0, 1, 0]),
        TypedRegisterSlot::F32(vec![0.25; 4]),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::default(),
    ];

    let base = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 6);
    assert!(!vm.try_step_dot_general_typed(
        &base,
        ElementType::S32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_dot_general_typed(
        &base,
        ElementType::F32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_dot_general_typed(
        &make_bundle(TpuOpCode::DotGeneralF32, &[0], 6),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_dot_general_typed(
        &base,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    let mut d2 = base;
    d2.attrs.precision_mode = PrecisionMode::HighestF32;
    d2.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[2, 3]),
        make_shape(ElementType::F32, &[3, 2]),
    ];
    d2.attrs.dot_lhs_contracting_dims = vec![1];
    d2.attrs.dot_rhs_contracting_dims = vec![0];
    assert!(vm.try_step_dot_general_typed(
        &d2,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    for (ldims, rdims, lc, rc, ok) in [
        ([3_i64, 2], [3_i64, 2], 0_usize, 0_usize, true),
        ([2, 3], [2, 3], 1, 1, true),
        ([3, 2], [2, 3], 0, 1, true),
        ([2, 3], [3, 2], 2, 0, false),
        ([2, 3], [3, 2], 1, 2, false),
        ([2, 3], [2, 2], 1, 0, false),
    ] {
        let mut b = d2.clone();
        b.attrs.input_shapes = vec![
            make_shape(ElementType::F32, &ldims),
            make_shape(ElementType::F32, &rdims),
        ];
        b.attrs.dot_lhs_contracting_dims = vec![lc];
        b.attrs.dot_rhs_contracting_dims = vec![rc];
        assert_eq!(
            vm.try_step_dot_general_typed(
                &b,
                ElementType::F32,
                ElementType::F32,
                &mut regs,
                &mut pool
            ),
            ok
        );
    }

    for (lb, rb, lsh, rsh, lc, rc, ok) in [
        (
            &[0_usize][..],
            &[0_usize][..],
            &[2_i64, 2, 3][..],
            &[2_i64, 3, 2][..],
            &[2_usize][..],
            &[1_usize][..],
            true,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 3, 2][..],
            &[2, 3, 2][..],
            &[1][..],
            &[1][..],
            true,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 2, 3][..],
            &[2, 2, 3][..],
            &[2][..],
            &[2][..],
            true,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 3, 2][..],
            &[2, 2, 3][..],
            &[1][..],
            &[2][..],
            true,
        ),
        (
            &[1][..],
            &[0][..],
            &[2, 2, 3][..],
            &[2, 3, 2][..],
            &[2][..],
            &[1][..],
            false,
        ),
        (
            &[0][..],
            &[1][..],
            &[2, 2, 3][..],
            &[2, 3, 2][..],
            &[2][..],
            &[1][..],
            false,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 3][..],
            &[2, 3, 2][..],
            &[2][..],
            &[1][..],
            false,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 2, 3][..],
            &[3, 2][..],
            &[2][..],
            &[1][..],
            false,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 2, 3][..],
            &[1, 3, 2][..],
            &[2][..],
            &[1][..],
            false,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 2, 3][..],
            &[2, 3, 2][..],
            &[][..],
            &[1][..],
            false,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 2, 3][..],
            &[2, 3, 2][..],
            &[2][..],
            &[][..],
            false,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 2, 3][..],
            &[2, 3, 2][..],
            &[0][..],
            &[1][..],
            false,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 2, 3][..],
            &[2, 3, 2][..],
            &[2][..],
            &[0][..],
            false,
        ),
        (
            &[0][..],
            &[0][..],
            &[2, 2, 3][..],
            &[2, 2, 2][..],
            &[2][..],
            &[1][..],
            false,
        ),
        (
            &[][..],
            &[0][..],
            &[2, 3][..],
            &[3, 2][..],
            &[1][..],
            &[0][..],
            false,
        ),
        (
            &[][..],
            &[][..],
            &[2, 3][..],
            &[1, 3, 2][..],
            &[1][..],
            &[0][..],
            false,
        ),
        (
            &[][..],
            &[][..],
            &[2, 3][..],
            &[3, 2][..],
            &[][..],
            &[0][..],
            false,
        ),
        (
            &[][..],
            &[][..],
            &[2, 3][..],
            &[3, 2][..],
            &[1][..],
            &[][..],
            false,
        ),
    ] {
        let mut b = make_bundle(TpuOpCode::DotGeneralF32, &[2, 2], 6);
        b.attrs.dot_lhs_batch_dims = lb.to_vec();
        b.attrs.dot_rhs_batch_dims = rb.to_vec();
        b.attrs.input_shapes = vec![
            make_shape(ElementType::F32, lsh),
            make_shape(ElementType::F32, rsh),
        ];
        b.attrs.dot_lhs_contracting_dims = lc.to_vec();
        b.attrs.dot_rhs_contracting_dims = rc.to_vec();
        assert_eq!(
            vm.try_step_dot_general_typed(
                &b,
                ElementType::F32,
                ElementType::F32,
                &mut regs,
                &mut pool
            ),
            ok
        );
    }

    let mut d_ep = d2;
    d_ep.operand_slots = vec![0, 1, 3, 4];
    assert!(!vm.try_step_dot_general_typed(
        &d_ep,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    d_ep.attrs
        .input_shapes
        .push(make_shape(ElementType::Pred, &[4]));
    d_ep.attrs
        .input_shapes
        .push(make_shape(ElementType::F32, &[4]));
    d_ep.attrs.fused_dag = Some(FusedElementwiseDag {
        kind: FusionKind::OutputDotEpilogue,
        region_id: FusionRegionId(2),
        output_elems: 4,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![
            FusedExternalInputStride::contiguous(4),
            FusedExternalInputStride::contiguous(4),
            FusedExternalInputStride::contiguous(4),
        ],
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::Select,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(1),
            src1: FusedOperandSource::ExternalInput(0),
            src2: FusedOperandSource::ExternalInput(2),
            cmp_dir: 0,
        }],
    });
    assert!(vm.try_step_dot_general_typed(
        &d_ep,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
}

/// Exercises remaining `try_step_dot_general_typed` shape/element/promotion guards.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_dot_general_remaining_guards() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::F32(vec![1.0; 4]),
        TypedRegisterSlot::F32(vec![1.0; 6]),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::default(),
    ];

    let mut d = make_bundle(TpuOpCode::DotGeneralF32, &[0, 0], 3);
    d.attrs.dot_lhs_contracting_dims = vec![1];
    d.attrs.dot_rhs_contracting_dims = vec![0];
    d.attrs.input_shapes = vec![
        make_shape(ElementType::S32, &[2, 2]),
        make_shape(ElementType::F32, &[2, 2]),
    ];
    assert!(!vm.try_step_dot_general_typed(
        &d,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    d.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[2, 2]),
        make_shape(ElementType::S32, &[2, 2]),
    ];
    assert!(!vm.try_step_dot_general_typed(
        &d,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    d.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[2, 2]),
        make_shape(ElementType::F32, &[2, 2]),
    ];
    let mut d_oob = d.clone();
    d_oob.operand_slots = vec![0, 99];
    assert!(!vm.try_step_dot_general_typed(
        &d_oob,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut d_np = d.clone();
    d_np.operand_slots = vec![2, 0];
    assert!(!vm.try_step_dot_general_typed(
        &d_np,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut dot_bad_lhs_count = d.clone();
    dot_bad_lhs_count.operand_slots = vec![1, 0];
    assert!(!vm.try_step_dot_general_typed(
        &dot_bad_lhs_count,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut dot_high_prec = d.clone();
    dot_high_prec.attrs.precision_mode = PrecisionMode::HighBf16ThreePass;
    assert!(!vm.try_step_dot_general_typed(
        &dot_high_prec,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut dot_bad_rhs_size = d;
    dot_bad_rhs_size.operand_slots = vec![0, 1];
    assert!(!vm.try_step_dot_general_typed(
        &dot_bad_rhs_size,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    let mut dot_bf16 = make_bundle(TpuOpCode::DotGeneralF32, &[0, 0], 3);
    dot_bf16.attrs.dot_lhs_contracting_dims = vec![1];
    dot_bf16.attrs.dot_rhs_contracting_dims = vec![0];
    dot_bf16.attrs.input_shapes = vec![
        make_shape(ElementType::Bf16, &[2, 2]),
        make_shape(ElementType::Bf16, &[2, 2]),
    ];
    let mut bf16_regs = vec![
        TypedRegisterSlot::Bytes(vec![0x80_u8, 0x3F, 0x80, 0x3F, 0x80, 0x3F, 0x80, 0x3F]),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
    ];
    assert!(vm.try_step_dot_general_typed(
        &dot_bf16,
        ElementType::Bf16,
        ElementType::F32,
        &mut bf16_regs,
        &mut pool
    ));

    // Cover `ironwood_mx_dot.is_some()`, `dot_fp8_quantize.any()`, `S8 x S8` (`!homogeneous_supported && !can_fused_pair`),
    // `out_et == S32`, `l_batch.len() > 1`, empty/non-contiguous/multi-axis `l_free`/`r_free`,
    // and unpromotable epilogue operand (`!reg_promote_f32`).
    let mut d_mx = dot_bf16.clone();
    d_mx.attrs.ironwood_mx_dot = Some(crate::compiler::opcode::IronwoodMxBlockScaledDotAttrs {
        lhs_payload_dtype: ElementType::F8E4M3Fn,
        rhs_payload_dtype: ElementType::F8E4M3Fn,
        block_size: crate::types::MxScalingBlockSize::Block32OcpMxV1,
        rows_m: 2,
        inner_k: 32,
        cols_n: 2,
    });
    assert!(!vm.try_step_dot_general_typed(
        &d_mx,
        ElementType::Bf16,
        ElementType::F32,
        &mut bf16_regs,
        &mut pool,
    ));

    let mut d_fp8q = dot_bf16.clone();
    d_fp8q.attrs.dot_fp8_quantize = crate::compiler::opcode::DotFp8QuantizeOperands::RhsOnly;
    assert!(!vm.try_step_dot_general_typed(
        &d_fp8q,
        ElementType::Bf16,
        ElementType::F32,
        &mut bf16_regs,
        &mut pool,
    ));

    assert!(!vm.try_step_dot_general_typed(
        &dot_bf16,
        ElementType::Bf16,
        ElementType::S32,
        &mut bf16_regs,
        &mut pool,
    ));

    let mut d_s8 = dot_bf16.clone();
    d_s8.attrs.input_shapes = vec![
        make_shape(ElementType::S8, &[2, 2]),
        make_shape(ElementType::S8, &[2, 2]),
    ];
    assert!(!vm.try_step_dot_general_typed(
        &d_s8,
        ElementType::S8,
        ElementType::F32,
        &mut bf16_regs,
        &mut pool,
    ));

    let mut d_batch2 = dot_bf16.clone();
    d_batch2.attrs.dot_lhs_batch_dims = vec![0, 1];
    d_batch2.attrs.dot_rhs_batch_dims = vec![0, 1];
    assert!(!vm.try_step_dot_general_typed(
        &d_batch2,
        ElementType::Bf16,
        ElementType::F32,
        &mut bf16_regs,
        &mut pool,
    ));

    let mut d_empty_free = dot_bf16.clone();
    d_empty_free.attrs.input_shapes = vec![
        make_shape(ElementType::Bf16, &[2]),
        make_shape(ElementType::Bf16, &[2, 2]),
    ];
    d_empty_free.attrs.dot_lhs_contracting_dims = vec![0];
    assert!(!vm.try_step_dot_general_typed(
        &d_empty_free,
        ElementType::Bf16,
        ElementType::F32,
        &mut bf16_regs,
        &mut pool,
    ));

    let mut d_gap_lfree = dot_bf16.clone();
    d_gap_lfree.attrs.input_shapes = vec![
        make_shape(ElementType::Bf16, &[2, 2, 2]),
        make_shape(ElementType::Bf16, &[2, 2]),
    ];
    d_gap_lfree.attrs.dot_lhs_contracting_dims = vec![1];
    assert!(!vm.try_step_dot_general_typed(
        &d_gap_lfree,
        ElementType::Bf16,
        ElementType::F32,
        &mut bf16_regs,
        &mut pool,
    ));

    let mut rhs_noncontig_dot = dot_bf16.clone();
    rhs_noncontig_dot.attrs.input_shapes = vec![
        make_shape(ElementType::Bf16, &[2, 2]),
        make_shape(ElementType::Bf16, &[2, 2, 2]),
    ];
    rhs_noncontig_dot.attrs.dot_rhs_contracting_dims = vec![1];
    assert!(!vm.try_step_dot_general_typed(
        &rhs_noncontig_dot,
        ElementType::Bf16,
        ElementType::F32,
        &mut bf16_regs,
        &mut pool,
    ));

    // Multi-axis contiguous `l_free = [0, 1]` and `r_free = [1, 2]` (`windows(2).all(...) == true`)
    let mut d_3d_contig = make_bundle(TpuOpCode::DotGeneralF32, &[0, 0], 3);
    d_3d_contig.attrs.input_shapes = vec![
        make_shape(ElementType::Bf16, &[2, 2, 2]),
        make_shape(ElementType::Bf16, &[2, 2, 2]),
    ];
    d_3d_contig.attrs.dot_lhs_contracting_dims = vec![2];
    d_3d_contig.attrs.dot_rhs_contracting_dims = vec![0];
    let mut regs_3d = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 8 * 2]),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
    ];
    assert!(vm.try_step_dot_general_typed(
        &d_3d_contig,
        ElementType::Bf16,
        ElementType::F32,
        &mut regs_3d,
        &mut pool,
    ));

    // Epilogue operand failing `reg_promote_f32` (3-byte `Bytes` slot for `ElementType::F32`)
    let mut d_bad_epi = make_bundle(TpuOpCode::DotGeneralF32, &[0, 0, 2], 3);
    d_bad_epi.attrs.input_shapes = vec![
        make_shape(ElementType::Bf16, &[2, 2]),
        make_shape(ElementType::Bf16, &[2, 2]),
        make_shape(ElementType::F32, &[4]),
    ];
    d_bad_epi.attrs.dot_lhs_contracting_dims = vec![1];
    d_bad_epi.attrs.dot_rhs_contracting_dims = vec![0];
    d_bad_epi.attrs.fused_dag = Some(FusedElementwiseDag {
        kind: FusionKind::OutputDotEpilogue,
        region_id: FusionRegionId(91),
        output_elems: 4,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: vec![
            FusedExternalInputStride::contiguous(4),
            FusedExternalInputStride::contiguous(4),
        ],
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::AddF32,
            dst_reg: 0,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::ExternalInput(1),
            src2: FusedOperandSource::InlineConstF32(0),
            cmp_dir: 0,
        }],
    });
    let mut regs_bad_epi = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 8]),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::Bytes(vec![0_u8; 3]),
        TypedRegisterSlot::default(),
    ];
    assert!(!vm.try_step_dot_general_typed(
        &d_bad_epi,
        ElementType::Bf16,
        ElementType::F32,
        &mut regs_bad_epi,
        &mut pool,
    ));

    // Cover `out_et == ElementType::Bf16` with `fused_dag.is_some()` (`bundle.attrs.fused_dag.is_none() == false`),
    // `out_et == ElementType::Bf16` on `S8 x S8` (`can_fused_pair | is_bf16_homog == false`),
    // and heterogeneous `Bf16 x F32` (`!homogeneous_supported && can_fused_pair`).
    assert!(!vm.try_step_dot_general_typed(
        &d_bad_epi,
        ElementType::Bf16,
        ElementType::Bf16,
        &mut regs_bad_epi,
        &mut pool,
    ));
    assert!(!vm.try_step_dot_general_typed(
        &d_s8,
        ElementType::S8,
        ElementType::Bf16,
        &mut bf16_regs,
        &mut pool,
    ));
    let mut d_het_ok = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 3);
    d_het_ok.attrs.input_shapes = vec![
        make_shape(ElementType::Bf16, &[2, 2]),
        make_shape(ElementType::F32, &[2, 2]),
    ];
    d_het_ok.attrs.dot_lhs_contracting_dims = vec![1];
    d_het_ok.attrs.dot_rhs_contracting_dims = vec![0];
    d_het_ok.attrs.rhs_cast_fold = crate::types::DotOperandCastFoldKind::F32MasterWeightToBf16Pair;
    let mut regs_het = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 8]),
        TypedRegisterSlot::Bytes(vec![0_u8; 16]),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
    ];
    let _ = vm.try_step_dot_general_typed(
        &d_het_ok,
        ElementType::Bf16,
        ElementType::F32,
        &mut regs_het,
        &mut pool,
    );

    // Verify `k == 1` outer-product (`[6, 1] @ [1, 6]`, `cosine_similarity_matrix`) preserves full `F32`
    // precision under `DefaultBf16` (no `BF16` truncation of `sqrt(30.0)`) and rejects mixed/BF16-out `k == 1`.
    let norm_val = 30.0_f32.sqrt();
    let mut k1_f32 = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 2);
    k1_f32.attrs.precision_mode = PrecisionMode::DefaultBf16;
    k1_f32.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[2, 1]),
        make_shape(ElementType::F32, &[1, 2]),
    ];
    k1_f32.attrs.dot_lhs_contracting_dims = vec![1];
    k1_f32.attrs.dot_rhs_contracting_dims = vec![0];
    let mut vec_bytes = Vec::with_capacity(8);
    vec_bytes.extend_from_slice(&norm_val.to_le_bytes());
    vec_bytes.extend_from_slice(&2.0_f32.to_le_bytes());
    let mut regs_k1 = vec![
        TypedRegisterSlot::Bytes(vec_bytes.clone()),
        TypedRegisterSlot::Bytes(vec_bytes),
        TypedRegisterSlot::default(),
    ];
    assert!(vm.try_step_dot_general_typed(
        &k1_f32,
        ElementType::F32,
        ElementType::F32,
        &mut regs_k1,
        &mut pool,
    ));
    let k1_slice = regs_k1
        .get(2)
        .map_or(&[][..], TypedRegisterSlot::as_f32_slice);
    assert!(
        k1_slice
            .first()
            .is_some_and(|&v| (v - 30.0_f32).abs() <= 1.0e-5)
    );

    let mut d_het_k1 = d_het_ok;
    d_het_k1.attrs.input_shapes = vec![
        make_shape(ElementType::Bf16, &[2, 1]),
        make_shape(ElementType::F32, &[1, 2]),
    ];
    assert!(!vm.try_step_dot_general_typed(
        &d_het_k1,
        ElementType::Bf16,
        ElementType::F32,
        &mut regs_het,
        &mut pool,
    ));
    assert!(!vm.try_step_dot_general_typed(
        &k1_f32,
        ElementType::F32,
        ElementType::Bf16,
        &mut regs_k1,
        &mut pool,
    ));

    let mut large_f32 = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 2);
    large_f32.attrs.precision_mode = PrecisionMode::HighestF32;
    large_f32.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[512, 2]),
        make_shape(ElementType::F32, &[2, 512]),
    ];
    large_f32.attrs.dot_lhs_contracting_dims = vec![1];
    large_f32.attrs.dot_rhs_contracting_dims = vec![0];
    let mut regs_large = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 512 * 2 * 4]),
        TypedRegisterSlot::Bytes(vec![0_u8; 2 * 512 * 4]),
        TypedRegisterSlot::default(),
    ];
    assert!(vm.try_step_dot_general_typed(
        &large_f32,
        ElementType::F32,
        ElementType::F32,
        &mut regs_large,
        &mut pool,
    ));
    assert_eq!(
        regs_large.get(2).map_or(0, |s| s.as_le_bytes_slice().len()),
        512 * 512 * 4
    );
}
