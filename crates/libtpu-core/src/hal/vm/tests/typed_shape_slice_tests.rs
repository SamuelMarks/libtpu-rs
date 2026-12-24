//! Unit tests for typed `BitcastConvert`, `Transpose`, `BroadcastInDim`, `Slice`, and integer ALU.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises `BitcastConvert`, `Convert`, `Transpose`, and scalar `BroadcastInDim` typed fast-paths.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_bitcast_convert_transpose_and_scalar_broadcast() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::U32(vec![3, 4]),
        TypedRegisterSlot::I32(vec![-3, 4]),
        TypedRegisterSlot::F32(vec![1.5, 2.5, 3.5, 4.5]),
        TypedRegisterSlot::Bytes(vec![0, 1]),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::default(),
    ];

    let oob = make_bundle(TpuOpCode::BitcastConvert, &[99], 5);
    assert!(!vm.try_step_typed_convert_or_shape(
        &oob,
        ElementType::F32,
        ElementType::U32,
        &mut regs,
        &mut pool
    ));

    let bc = make_bundle(TpuOpCode::BitcastConvert, &[2], 5);
    assert!(!vm.try_step_typed_convert_or_shape(
        &bc,
        ElementType::F64,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_convert_or_shape(
        &bc,
        ElementType::F32,
        ElementType::F64,
        &mut regs,
        &mut pool
    ));
    for out_et in [ElementType::F32, ElementType::U32, ElementType::S32] {
        assert!(vm.try_step_typed_convert_or_shape(
            &bc,
            ElementType::F32,
            out_et,
            &mut regs,
            &mut pool
        ));
    }
    let bc_bad = make_bundle(TpuOpCode::BitcastConvert, &[4], 5);
    assert!(!vm.try_step_typed_convert_or_shape(
        &bc_bad,
        ElementType::F32,
        ElementType::U32,
        &mut regs,
        &mut pool
    ));

    for (slot, in_et, out_et) in [
        (0, ElementType::U32, ElementType::F32),
        (1, ElementType::S32, ElementType::F32),
        (2, ElementType::F32, ElementType::S32),
        (2, ElementType::F32, ElementType::U32),
        (0, ElementType::U32, ElementType::S32),
        (1, ElementType::S32, ElementType::U32),
        (3, ElementType::Pred, ElementType::F32),
        (3, ElementType::Pred, ElementType::S32),
        (3, ElementType::Pred, ElementType::U32),
    ] {
        let cv = make_bundle(TpuOpCode::Convert, &[slot], 5);
        assert!(vm.try_step_typed_convert_or_shape(&cv, in_et, out_et, &mut regs, &mut pool));
        if in_et != ElementType::Pred {
            let cv_bad = make_bundle(TpuOpCode::Convert, &[4], 5);
            assert!(
                !vm.try_step_typed_convert_or_shape(&cv_bad, in_et, out_et, &mut regs, &mut pool)
            );
        }
    }
    let cv_unsup = make_bundle(TpuOpCode::Convert, &[0], 5);
    assert!(!vm.try_step_typed_convert_or_shape(
        &cv_unsup,
        ElementType::F64,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    let mut tr = make_bundle(TpuOpCode::Transpose, &[2], 5);
    assert!(!vm.try_step_typed_convert_or_shape(
        &tr,
        ElementType::S32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_convert_or_shape(
        &tr,
        ElementType::F32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_convert_or_shape(
        &tr,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    tr.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    assert!(!vm.try_step_typed_convert_or_shape(
        &tr,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    tr.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
    tr.attrs.permutation = vec![1, 0];
    assert!(vm.try_step_typed_convert_or_shape(
        &tr,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    tr.attrs.input_shapes = vec![make_shape(ElementType::F32, &[3, 3])];
    assert!(!vm.try_step_typed_convert_or_shape(
        &tr,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    tr.operand_slots = vec![4];
    assert!(!vm.try_step_typed_convert_or_shape(
        &tr,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    for (slot, et, ok) in [
        (2, ElementType::F32, true),
        (0, ElementType::U32, true),
        (1, ElementType::S32, true),
        (3, ElementType::Pred, true),
        (0, ElementType::F64, false),
        (4, ElementType::F32, false),
        (4, ElementType::U32, false),
        (4, ElementType::S32, false),
    ] {
        let mut br = make_bundle(TpuOpCode::BroadcastInDim, &[slot], 5);
        br.attrs.input_shapes = vec![make_shape(et, &[1])];
        br.attrs.output_shape = Some(make_shape(et, &[4]));
        assert_eq!(
            vm.try_step_typed_convert_or_shape(&br, et, et, &mut regs, &mut pool),
            ok
        );
    }
}

/// Exercises 2D row/column `BroadcastInDim` and 1D/2D `Slice` typed fast-paths and guards.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_broadcast_2d_row_col_and_slice_1d_2d() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::F32(vec![1.0, 2.0]),
        TypedRegisterSlot::F32(vec![10.0, 20.0, 30.0]),
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        TypedRegisterSlot::U32(vec![10, 20, 30, 40]),
        TypedRegisterSlot::I32(vec![-1, -2, -3, -4]),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::default(),
    ];

    let br_mis = make_bundle(TpuOpCode::BroadcastInDim, &[0], 6);
    assert!(!vm.try_step_typed_convert_or_shape(
        &br_mis,
        ElementType::F32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_convert_or_shape(
        &br_mis,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    for (slot, in_dims, out_dims, bdims, et, ok) in [
        (
            0,
            &[2_i64][..],
            &[2_i64, 3][..],
            &[0_usize][..],
            ElementType::F32,
            true,
        ),
        (1, &[2][..], &[2, 3][..], &[0][..], ElementType::F32, false),
        (
            0,
            &[2, 1][..],
            &[2, 3][..],
            &[0, 1][..],
            ElementType::F32,
            true,
        ),
        (
            0,
            &[2, 1][..],
            &[2, 3][..],
            &[1, 0][..],
            ElementType::F32,
            false,
        ),
        (
            0,
            &[3, 1][..],
            &[2, 3][..],
            &[0, 1][..],
            ElementType::F32,
            false,
        ),
        (
            0,
            &[2, 2][..],
            &[2, 3][..],
            &[0, 1][..],
            ElementType::F32,
            false,
        ),
        (
            1,
            &[2, 1][..],
            &[2, 3][..],
            &[0, 1][..],
            ElementType::F32,
            false,
        ),
        (1, &[3][..], &[2, 3][..], &[1][..], ElementType::F32, true),
        (
            1,
            &[1, 3][..],
            &[2, 3][..],
            &[0, 1][..],
            ElementType::F32,
            true,
        ),
        (
            1,
            &[1, 2][..],
            &[2, 3][..],
            &[0, 1][..],
            ElementType::F32,
            false,
        ),
        (
            0,
            &[1, 3][..],
            &[2, 3][..],
            &[0, 1][..],
            ElementType::F32,
            false,
        ),
        (3, &[2][..], &[2, 3][..], &[0][..], ElementType::U32, false),
        (5, &[2][..], &[2, 3][..], &[0][..], ElementType::F32, false),
    ] {
        let mut br = make_bundle(TpuOpCode::BroadcastInDim, &[slot], 6);
        br.attrs.input_shapes = vec![make_shape(et, in_dims)];
        br.attrs.output_shape = Some(make_shape(et, out_dims));
        br.attrs.broadcast_dims = bdims.to_vec();
        assert_eq!(
            vm.try_step_typed_convert_or_shape(&br, et, et, &mut regs, &mut pool),
            ok
        );
    }

    let mut sl2 = make_bundle(TpuOpCode::Slice, &[2], 6);
    sl2.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 3])];
    sl2.attrs.slice_starts = vec![0, 1];
    sl2.attrs.slice_limits = vec![2, 3];
    sl2.attrs.slice_strides = vec![1, 1];
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl2,
        ElementType::S32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl2,
        ElementType::F32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(vm.try_step_typed_convert_or_shape(
        &sl2,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut sl2_short = sl2.clone();
    sl2_short.operand_slots = vec![0];
    assert!(vm.try_step_typed_convert_or_shape(
        &sl2_short,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut sl2_bad = sl2.clone();
    sl2_bad.attrs.slice_limits = vec![2];
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl2_bad,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut sl2_str = sl2.clone();
    sl2_str.attrs.slice_strides = vec![1, 2];
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl2_str,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut sl2_no_in = sl2.clone();
    sl2_no_in.attrs.input_shapes.clear();
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl2_no_in,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut sl2_1d = sl2.clone();
    sl2_1d.attrs.input_shapes = vec![make_shape(ElementType::F32, &[6])];
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl2_1d,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut sl2_np = sl2;
    sl2_np.operand_slots = vec![5];
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl2_np,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    for (slot, et, ok) in [
        (3, ElementType::U32, true),
        (4, ElementType::S32, true),
        (2, ElementType::F32, true),
        (5, ElementType::U32, false),
        (5, ElementType::S32, false),
        (5, ElementType::F32, false),
        (2, ElementType::F64, false),
    ] {
        let mut sl1 = make_bundle(TpuOpCode::Slice, &[slot], 6);
        sl1.attrs.slice_starts = vec![1];
        sl1.attrs.slice_limits = vec![3];
        assert_eq!(
            vm.try_step_typed_convert_or_shape(&sl1, et, et, &mut regs, &mut pool),
            ok
        );
    }
    let mut sl1_g = make_bundle(TpuOpCode::Slice, &[2], 6);
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl1_g,
        ElementType::F32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    sl1_g.attrs.slice_starts = vec![0];
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl1_g,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    sl1_g.attrs.slice_limits = vec![1];
    sl1_g.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 3])];
    assert!(!vm.try_step_typed_convert_or_shape(
        &sl1_g,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    let mut br_3d = make_bundle(TpuOpCode::BroadcastInDim, &[0], 6);
    br_3d.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2])];
    br_3d.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 3, 4]));
    assert!(!vm.try_step_typed_convert_or_shape(
        &br_3d,
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
}

/// Exercises `try_step_typed_unary_ext` (`F32`, `F64`, `U32`, `S32`) and `try_step_typed_bundle` 1-operand math.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_unary_ext_and_f32_math_all_ops() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::F32(vec![0.25, 0.5]),
        TypedRegisterSlot::F64(vec![0.25, 0.5]),
        TypedRegisterSlot::U32(vec![0, 7]),
        TypedRegisterSlot::I32(vec![-5, 7]),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::default(),
    ];

    let id_b = make_bundle(TpuOpCode::Identity, &[0], 5);
    assert!(vm.try_step_typed_unary_ext(&id_b, ElementType::F32, 0, &mut regs, &mut pool));
    assert!(!vm.try_step_typed_unary_ext(&id_b, ElementType::Pred, 0, &mut regs, &mut pool));

    for op in [
        TpuOpCode::Sine,
        TpuOpCode::Cosine,
        TpuOpCode::Asin,
        TpuOpCode::Acos,
        TpuOpCode::Atan,
        TpuOpCode::Erf,
    ] {
        let b = make_bundle(op, &[0], 5);
        assert!(vm.try_step_typed_unary_ext(&b, ElementType::F32, 0, &mut regs, &mut pool));
    }
    assert!(!vm.try_step_typed_unary_ext(
        &make_bundle(TpuOpCode::Sine, &[4], 5),
        ElementType::F32,
        4,
        &mut regs,
        &mut pool
    ));

    for op in [TpuOpCode::Erf, TpuOpCode::Sinh] {
        let b = make_bundle(op, &[1], 5);
        assert!(vm.try_step_typed_unary_ext(&b, ElementType::F64, 1, &mut regs, &mut pool));
    }
    assert!(!vm.try_step_typed_unary_ext(
        &make_bundle(TpuOpCode::Erf, &[4], 5),
        ElementType::F64,
        4,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_unary_ext(
        &make_bundle(TpuOpCode::Sine, &[1], 5),
        ElementType::F64,
        1,
        &mut regs,
        &mut pool
    ));

    for op in [
        TpuOpCode::Not,
        TpuOpCode::NegF32,
        TpuOpCode::PopulationCount,
        TpuOpCode::CountLeadingZeros,
    ] {
        let bu = make_bundle(op, &[2], 5);
        assert!(vm.try_step_typed_unary_ext(&bu, ElementType::U32, 2, &mut regs, &mut pool));
        let bs = make_bundle(op, &[3], 5);
        assert!(vm.try_step_typed_unary_ext(&bs, ElementType::S32, 3, &mut regs, &mut pool));
    }
    assert!(vm.try_step_typed_unary_ext(
        &make_bundle(TpuOpCode::Abs, &[3], 5),
        ElementType::S32,
        3,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_unary_ext(
        &make_bundle(TpuOpCode::Not, &[4], 5),
        ElementType::U32,
        4,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_unary_ext(
        &make_bundle(TpuOpCode::Not, &[4], 5),
        ElementType::S32,
        4,
        &mut regs,
        &mut pool
    ));

    for op in [
        TpuOpCode::NegF32,
        TpuOpCode::Abs,
        TpuOpCode::Floor,
        TpuOpCode::Ceil,
        TpuOpCode::Sqrt,
        TpuOpCode::Rsqrt,
        TpuOpCode::ExpF32,
        TpuOpCode::Expm1,
        TpuOpCode::Log,
        TpuOpCode::Log1p,
        TpuOpCode::TanhF32,
        TpuOpCode::Logistic,
    ] {
        let b = make_bundle(op, &[0], 5);
        assert!(vm.try_step_typed_bundle(&b, ElementType::F32, &mut regs, &mut pool));
    }
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::ExpF32, &[4], 5),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::ExpF32, &[99], 5),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::Cholesky, &[0], 5),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut mis_un = make_bundle(TpuOpCode::ExpF32, &[0], 5);
    mis_un.attrs.input_shapes = vec![make_shape(ElementType::F64, &[2])];
    mis_un.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
    assert!(!vm.try_step_typed_bundle(&mis_un, ElementType::F32, &mut regs, &mut pool));
}

/// Exercises `F32` and `U32` comparisons, arithmetic, bitwise, shift overflow, and splat broadcasting.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_binary_cmp_f32_and_u32_ops() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::F32(vec![1.0, 4.0]),
        TypedRegisterSlot::F32(vec![2.0]),
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
        TypedRegisterSlot::U32(vec![10, 40]),
        TypedRegisterSlot::U32(vec![0, 35]),
        TypedRegisterSlot::U32(vec![3]),
        TypedRegisterSlot::U32(vec![1, 2, 3]),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::default(),
    ];

    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::CompareEq, &[0, 1], 8),
        ElementType::F32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[3, 5], 8),
        ElementType::U32,
        ElementType::F32,
        &mut regs,
        &mut pool
    ));

    for (op, dir) in [
        (TpuOpCode::CompareEq, "NE"),
        (TpuOpCode::CompareEq, "LE"),
        (TpuOpCode::CompareEq, "GE"),
        (TpuOpCode::CompareEq, "EQ"),
        (TpuOpCode::CompareLt, "LT"),
        (TpuOpCode::CompareGt, "GT"),
    ] {
        let mut bf = make_bundle(op, &[0, 1], 8);
        bf.attrs.comparison_direction = String::from(dir);
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &bf,
            ElementType::F32,
            ElementType::Pred,
            &mut regs,
            &mut pool
        ));
        let mut bu = make_bundle(op, &[3, 5], 8);
        bu.attrs.comparison_direction = String::from(dir);
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &bu,
            ElementType::U32,
            ElementType::Pred,
            &mut regs,
            &mut pool
        ));
    }
    assert!(vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::CompareEq, &[1, 0], 8),
        ElementType::F32,
        ElementType::Pred,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::CompareEq, &[0, 2], 8),
        ElementType::F32,
        ElementType::Pred,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::CompareEq, &[7, 0], 8),
        ElementType::F32,
        ElementType::Pred,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::CompareEq, &[0, 7], 8),
        ElementType::F32,
        ElementType::Pred,
        &mut regs,
        &mut pool
    ));

    for op in [
        TpuOpCode::AddF32,
        TpuOpCode::AddS32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::DivF32,
        TpuOpCode::Rem,
        TpuOpCode::MaxF32,
        TpuOpCode::MinF32,
        TpuOpCode::And,
        TpuOpCode::Or,
        TpuOpCode::XorBytes,
        TpuOpCode::ShiftLeft,
        TpuOpCode::ShiftRightLogical,
        TpuOpCode::ShiftRightArithmetic,
    ] {
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(op, &[3, 4], 8),
            ElementType::U32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(op, &[3, 5], 8),
            ElementType::U32,
            ElementType::U32,
            &mut regs,
            &mut pool
        ));
    }
    assert!(vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[5, 3], 8),
        ElementType::U32,
        ElementType::U32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[3, 6], 8),
        ElementType::U32,
        ElementType::U32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[7, 3], 8),
        ElementType::U32,
        ElementType::U32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[3, 7], 8),
        ElementType::U32,
        ElementType::U32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::Atan2, &[3, 4], 8),
        ElementType::U32,
        ElementType::U32,
        &mut regs,
        &mut pool
    ));
}

/// Exercises `S32` comparisons, arithmetic, div/rem-by-zero, XLA shift semantics, and splat broadcasting.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_binary_s32_ops_shifts_and_splats() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut regs = vec![
        TypedRegisterSlot::I32(vec![-16, 16, -8, 8]),
        TypedRegisterSlot::I32(vec![0, 2, 35, -1]),
        TypedRegisterSlot::I32(vec![35]),
        TypedRegisterSlot::I32(vec![1, 2, 3]),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::default(),
    ];

    for (op, dir) in [
        (TpuOpCode::CompareEq, "NE"),
        (TpuOpCode::CompareEq, "LE"),
        (TpuOpCode::CompareEq, "GE"),
        (TpuOpCode::CompareEq, "EQ"),
        (TpuOpCode::CompareLt, "LT"),
        (TpuOpCode::CompareGt, "GT"),
    ] {
        let mut bs = make_bundle(op, &[0, 1], 5);
        bs.attrs.comparison_direction = String::from(dir);
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &bs,
            ElementType::S32,
            ElementType::Pred,
            &mut regs,
            &mut pool
        ));
    }

    for op in [
        TpuOpCode::AddF32,
        TpuOpCode::AddS32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::DivF32,
        TpuOpCode::Rem,
        TpuOpCode::MaxF32,
        TpuOpCode::MinF32,
        TpuOpCode::And,
        TpuOpCode::Or,
        TpuOpCode::XorBytes,
        TpuOpCode::ShiftLeft,
        TpuOpCode::ShiftRightLogical,
        TpuOpCode::ShiftRightArithmetic,
    ] {
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(op, &[0, 1], 5),
            ElementType::S32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
        assert!(vm.try_step_typed_binary_int_or_cmp(
            &make_bundle(op, &[0, 2], 5),
            ElementType::S32,
            ElementType::S32,
            &mut regs,
            &mut pool
        ));
    }
    assert!(vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::ShiftRightArithmetic, &[2, 0], 5),
        ElementType::S32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[0, 3], 5),
        ElementType::S32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[4, 0], 5),
        ElementType::S32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[0, 4], 5),
        ElementType::S32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::Atan2, &[0, 1], 5),
        ElementType::S32,
        ElementType::S32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_binary_int_or_cmp(
        &make_bundle(TpuOpCode::AddF32, &[0, 1], 5),
        ElementType::F64,
        ElementType::F64,
        &mut regs,
        &mut pool
    ));
}
