//! Unit tests for `fold_narrow_precision_casts_into_dot_general` (`Convert(FP8/F32/BF16) -> DotGeneral`).

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::types::{DotOperandCastFoldKind, PrecisionMode};

/// Verifies folding of `F8E4M3Fn -> Bf16/F32`, `F8E5M2 -> Bf16/F32`, `Bf16 -> F32`, and
/// `F32 -> Bf16` master-weight single-consumer `Convert` producers into `DotGeneralF32`.
#[test]
fn test_fold_narrow_precision_and_master_weight_casts_into_dot_general() {
    let f8e4 = mk_shape(ElementType::F8E4M3Fn, &[4, 8]);
    let f8e5 = mk_shape(ElementType::F8E5M2, &[8, 4]);
    let bf_4x8 = mk_shape(ElementType::Bf16, &[4, 8]);
    let bf_8x4 = mk_shape(ElementType::Bf16, &[8, 4]);
    let bf_4x4 = mk_shape(ElementType::Bf16, &[4, 4]);
    let f32_4x8 = mk_shape(ElementType::F32, &[4, 8]);
    let f32_8x4 = mk_shape(ElementType::F32, &[8, 4]);
    let f32_4x4 = mk_shape(ElementType::F32, &[4, 4]);

    // 1. Empty / single-bundle fast return.
    let mut single = vec![mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![0, 1],
        2,
        vec![f32_4x8.clone(), f32_8x4.clone()],
        Some(f32_4x4.clone()),
    )];
    assert_eq!(
        fold_narrow_precision_casts_into_dot_general(&mut single, &[2]),
        0
    );

    // 2. Fold `F8E4M3Fn -> F32` (LHS) + `F8E5M2 -> Bf16` (RHS) into `DotGeneralF32`.
    let mut fp8_pair = vec![
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            10,
            vec![f8e4.clone()],
            Some(f32_4x8.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![1],
            11,
            vec![f8e5.clone()],
            Some(bf_8x4.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![10, 11],
            12,
            vec![f32_4x8.clone(), bf_8x4.clone()],
            Some(f32_4x4.clone()),
        ),
    ];
    assert_eq!(
        fold_narrow_precision_casts_into_dot_general(&mut fp8_pair, &[12]),
        2
    );
    assert_eq!(fp8_pair.len(), 1);
    assert_eq!(
        fp8_pair
            .first()
            .map(|b| (b.attrs.lhs_cast_fold, b.attrs.rhs_cast_fold)),
        Some((
            DotOperandCastFoldKind::Fp8E4m3ToBf16Pair,
            DotOperandCastFoldKind::Fp8E5m2ToBf16Pair,
        ))
    );
    assert_eq!(
        fp8_pair.first().map(|b| b.operand_slots.as_slice()),
        Some([0_usize, 1_usize].as_slice())
    );

    // 3. Fold Keras 3 `Convert(F32 -> Bf16)` master weight (RHS) and `Convert(Bf16 -> F32)` (LHS).
    let mut keras_amp = vec![
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            20,
            vec![bf_4x8],
            Some(f32_4x8.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![1],
            21,
            vec![f32_8x4.clone()],
            Some(bf_8x4.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![20, 21],
            22,
            vec![f32_4x8, bf_8x4],
            Some(bf_4x4),
        ),
    ];
    assert_eq!(
        fold_narrow_precision_casts_into_dot_general(&mut keras_amp, &[22]),
        2
    );
    assert_eq!(keras_amp.len(), 1);
    assert_eq!(
        keras_amp
            .first()
            .map(|b| (b.attrs.lhs_cast_fold, b.attrs.rhs_cast_fold)),
        Some((
            DotOperandCastFoldKind::Bf16ToF32Accum,
            DotOperandCastFoldKind::F32MasterWeightToBf16Pair,
        ))
    );
    let _ = (f8e4, f8e5, f32_8x4, f32_4x4);
}

/// Verifies hazard rejections: multi-consumer `Convert`, live-out `Convert`, unsupported dtypes,
/// `ExactF64` precision mode, and already-folded operand attributes.
#[test]
fn test_fold_narrow_precision_casts_hazard_and_precision_guards() {
    let f32_2x2 = mk_shape(ElementType::F32, &[2, 2]);
    let bf_2x2 = mk_shape(ElementType::Bf16, &[2, 2]);
    let s32_2x2 = mk_shape(ElementType::S32, &[2, 2]);
    let f64_2x2 = mk_shape(ElementType::F64, &[2, 2]);

    // Unsupported integer->float Convert returns 0 without folding.
    let mut unsupported = vec![
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            10,
            vec![s32_2x2],
            Some(f32_2x2.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![10, 1],
            11,
            vec![f32_2x2.clone(), f32_2x2.clone()],
            Some(f32_2x2.clone()),
        ),
    ];
    assert_eq!(
        fold_narrow_precision_casts_into_dot_general(&mut unsupported, &[11]),
        0
    );

    // Live-out Convert (`10` in `output_slots`) and multi-consumer Convert (`20` read twice) are preserved.
    let mut multi_or_live = vec![
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            10,
            vec![f32_2x2.clone()],
            Some(bf_2x2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![1],
            20,
            vec![f32_2x2.clone()],
            Some(bf_2x2.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![10, 20],
            21,
            vec![bf_2x2.clone(), bf_2x2.clone()],
            Some(bf_2x2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Identity,
            vec![20],
            22,
            vec![bf_2x2.clone()],
            Some(bf_2x2.clone()),
        ),
    ];
    assert_eq!(
        fold_narrow_precision_casts_into_dot_general(&mut multi_or_live, &[10, 21, 22]),
        0
    );

    // `ExactF64` precision mode or `F64` output shape or pre-folded attributes are skipped cleanly.
    let mut exact_dot = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![30, 31],
        32,
        vec![bf_2x2.clone(), bf_2x2.clone()],
        Some(f32_2x2.clone()),
    );
    exact_dot.attrs.precision_mode = PrecisionMode::ExactF64;
    let mut f64_out_dot = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![33, 1],
        34,
        vec![bf_2x2.clone(), bf_2x2.clone()],
        Some(f64_2x2),
    );
    f64_out_dot.attrs.lhs_cast_fold = DotOperandCastFoldKind::F32MasterWeightToBf16Pair;
    let mut guarded = vec![
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            30,
            vec![f32_2x2.clone()],
            Some(bf_2x2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![1],
            31,
            vec![f32_2x2.clone()],
            Some(bf_2x2.clone()),
        ),
        exact_dot,
        mk_bundle(TpuOpCode::Convert, vec![2], 33, vec![f32_2x2], Some(bf_2x2)),
        f64_out_dot,
    ];
    assert_eq!(
        fold_narrow_precision_casts_into_dot_general(&mut guarded, &[32, 34]),
        0
    );

    // Exhaustive guard coverage for `Convert` arity, live-out-only `Convert`, missing shape,
    // mismatched `in_sh.dims != out_sh.dims`, `dot_fp8_quantize`, `ironwood_mx_dot`,
    // `dual_gemm_backward`, short-arity `DotGeneralF32`, and pre-folded `lhs_cast_fold`/`rhs_cast_fold`.
    let f32_4 = mk_shape(ElementType::F32, &[4]);
    let bf_2x2_b = mk_shape(ElementType::Bf16, &[2, 2]);
    let f32_2x2_b = mk_shape(ElementType::F32, &[2, 2]);
    let mut fp8_q_dot = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![40, 41],
        50,
        vec![bf_2x2_b.clone(), bf_2x2_b.clone()],
        Some(f32_2x2_b.clone()),
    );
    fp8_q_dot.attrs.dot_fp8_quantize = opcode::DotFp8QuantizeOperands::RhsOnly;

    let mut mx_dot = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![40, 41],
        51,
        vec![bf_2x2_b.clone(), bf_2x2_b.clone()],
        Some(f32_2x2_b.clone()),
    );
    mx_dot.attrs.ironwood_mx_dot = Some(opcode::IronwoodMxBlockScaledDotAttrs {
        lhs_payload_dtype: ElementType::F8E4M3Fn,
        rhs_payload_dtype: ElementType::F8E4M3Fn,
        block_size: crate::types::MxScalingBlockSize::Block32OcpMxV1,
        rows_m: 2,
        inner_k: 32,
        cols_n: 2,
    });

    let mut dual_dot = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![40, 41],
        52,
        vec![bf_2x2_b.clone(), bf_2x2_b.clone()],
        Some(f32_2x2_b.clone()),
    );
    dual_dot.attrs.dual_gemm_backward = Some(opcode::DualGemmBackwardAttrs {
        kind: crate::types::DualGemmBackwardKind::InputAndWeightGradSharedDy,
        dw_output_slot: 53,
        async_dw_all_reduce_overlap: false,
    });

    let short_dot = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![40],
        54,
        vec![bf_2x2_b.clone()],
        Some(f32_2x2_b.clone()),
    );

    let mut prefolded_dot = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![40, 41],
        55,
        vec![bf_2x2_b.clone(), bf_2x2_b.clone()],
        Some(f32_2x2_b.clone()),
    );
    prefolded_dot.attrs.lhs_cast_fold = DotOperandCastFoldKind::Fp8E4m3ToBf16Pair;
    prefolded_dot.attrs.rhs_cast_fold = DotOperandCastFoldKind::Fp8E4m3ToBf16Pair;

    let mut extra_guards = vec![
        // 0-operand Convert (`b.operand_slots.len() == 1` false)
        mk_bundle(
            TpuOpCode::Convert,
            vec![],
            35,
            vec![],
            Some(bf_2x2_b.clone()),
        ),
        // Live-out-only Convert (`use_counts == 1` AND `!output_slots.contains` false)
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            36,
            vec![f32_2x2_b.clone()],
            Some(bf_2x2_b.clone()),
        ),
        // Missing output_shape (`zip` None)
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            37,
            vec![f32_2x2_b.clone()],
            None,
        ),
        // Mismatched dims (`in_sh.dims == out_sh.dims` false)
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            38,
            vec![f32_4],
            Some(bf_2x2_b.clone()),
        ),
        // Valid single-consumer Converts feeding `prefolded_dot` (and `37`/`38` consumed by `Identity`)
        mk_bundle(
            TpuOpCode::Identity,
            vec![37],
            39,
            vec![bf_2x2_b.clone()],
            Some(bf_2x2_b.clone()),
        ),
        mk_bundle(
            TpuOpCode::Identity,
            vec![38],
            42,
            vec![bf_2x2_b.clone()],
            Some(bf_2x2_b.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            40,
            vec![f32_2x2_b.clone()],
            Some(bf_2x2_b.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![1],
            41,
            vec![f32_2x2_b],
            Some(bf_2x2_b.clone()),
        ),
        prefolded_dot,
        fp8_q_dot,
        mx_dot,
        dual_dot,
        short_dot,
    ];
    // Give slot 43 as a single-consumer Convert so `cast_defs` is non-empty!
    extra_guards.insert(
        0,
        mk_bundle(
            TpuOpCode::Convert,
            vec![2],
            43,
            vec![mk_shape(ElementType::F32, &[2, 2])],
            Some(bf_2x2_b.clone()),
        ),
    );
    extra_guards.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![43],
        56,
        vec![bf_2x2_b.clone()],
        Some(bf_2x2_b),
    ));
    assert_eq!(
        fold_narrow_precision_casts_into_dot_general(
            &mut extra_guards,
            &[36, 39, 42, 50, 51, 52, 54, 55, 56],
        ),
        0
    );
}
