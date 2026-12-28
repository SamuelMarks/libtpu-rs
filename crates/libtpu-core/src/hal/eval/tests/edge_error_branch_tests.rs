//! Phase 5 binary-tree `AllReduce`, transcendental ULP `proptest`, VPU EUP, and `Ironwood` `MX` tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Computes IEEE-754 `f32` ULP distance between `actual` and `expected`.
///
/// # Arguments
///
/// * `actual` - Observed `f32` output.
/// * `expected` - Oracle `f32` reference.
fn ulp_distance_f32(actual: f32, expected: f32) -> u32 {
    if actual.is_nan() && expected.is_nan() {
        return 0;
    }
    if actual.to_bits() == expected.to_bits() || (actual == 0.0 && expected == 0.0) {
        return 0;
    }
    if !actual.is_finite() || !expected.is_finite() {
        return u32::MAX;
    }
    let to_ordered = |bits: u32| -> i64 {
        if (bits & 0x8000_0000) != 0 {
            -i64::from(bits & 0x7FFF_FFFF)
        } else {
            i64::from(bits)
        }
    };
    u32::try_from((to_ordered(actual.to_bits()) - to_ordered(expected.to_bits())).unsigned_abs())
        .unwrap_or(u32::MAX)
}

/// Verifies pairwise binary-tree `AllReduce(Sum)` (`((s0 + s1) + (s2 + s3))`), Cody-Waite `Pow`, Taylor/Padé `Expm1` and `Log1p`, unclamped IEEE-754 `Log`, `Atanh`,
///
/// and max-shifted `LogSumExp` edge cases across subnormal, near-zero, large-exponent, `NaN`, and `±Inf` domains.
#[test]
#[allow(clippy::float_cmp, clippy::cast_possible_truncation)]
#[allow(clippy::too_many_lines)]
fn test_phase5_binary_tree_allreduce_and_ieee_transcendental_edge_cases() {
    // 1. Binary-tree AllReduce(Sum) preserves cancellation (`((1e8 + -1e8) + (1 + 1)) == 2.0`,
    // whereas left-fold `(((1e8 + 1) + -1e8) + 1)` would round `1e8 + 1` to `1e8` -> `1.0`? Wait:
    // `[1e8, 1.0, 1.0, -1e8]` vs `[1e8, -1e8, 1.0, 1.0]`:
    // For `[1e8, -1e8, 1.0, 1.0]` left-fold gives 2.0, while for `[1.0, 1.0, 1e8, -1e8]` left-fold
    // `(((1 + 1) + 1e8) + -1e8) == 0.0` vs pairwise `((1 + 1) + (1e8 + -1e8)) == 2.0`!).
    let s0 = 1.0_f32.to_le_bytes();
    let s1 = 1.0_f32.to_le_bytes();
    let s2 = 1.0e8_f32.to_le_bytes();
    let s3 = (-1.0e8_f32).to_le_bytes();
    let views: [&[u8]; 4] = [&s0, &s1, &s2, &s3];
    assert_eq!(
        SpmdCollectiveRendezvousEngine::reduce_sum_binary_tree_f32(&views, &[], 1, false),
        vec![0.0_f32]
    );
    assert_eq!(
        SpmdCollectiveRendezvousEngine::reduce_sum_binary_tree_f32(&views, &[0], 1, false),
        vec![1.0_f32]
    );
    let attrs = InstructionAttrs {
        reduce_op_kind: CollectiveReductionOp::Sum,
        ..InstructionAttrs::default()
    };
    let outs = SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
        TpuOpCode::AllReduceSumF32,
        ElementType::F32,
        &views,
        &attrs,
    );
    let reduced_val = outs
        .first()
        .and_then(|b| b.get(..4))
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map(f32::from_le_bytes);
    assert_eq!(reduced_val, Some(2.0_f32));

    let bf0 = half::bf16::from_f32(0.5).to_le_bytes();
    let bf1 = half::bf16::from_f32(1.5).to_le_bytes();
    let bf2 = half::bf16::from_f32(2.0).to_le_bytes();
    let bf3 = half::bf16::from_f32(4.0).to_le_bytes();
    let bf_outs = SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
        TpuOpCode::AllReduceSumF32,
        ElementType::Bf16,
        &[&bf0, &bf1, &bf2, &bf3],
        &attrs,
    );
    let bf_val = bf_outs
        .first()
        .and_then(|b| b.get(..2))
        .and_then(|s| <[u8; 2]>::try_from(s).ok())
        .map(|a| half::bf16::from_le_bytes(a).to_f32());
    assert_eq!(bf_val, Some(8.0_f32));

    // 2. Cody-Waite Pow special cases + subnormals + overflow/underflow
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(f32::NAN, 0.0), 1.0);
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(1.0, f32::NAN), 1.0);
    assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(f32::NAN, 2.0).is_nan());
    assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(2.0, f32::NAN).is_nan());
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(7.25, 1.0), 7.25);
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(9.0, 2.0), 81.0);
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(4.0, -1.0), 0.25);
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(0.0, 0.5), 0.0);
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(9.0, 0.5), 3.0);
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(-2.0, 3.0), -8.0);
    assert_eq!(
        SimulatedTpuHal::eval_cody_waite_pow_f32(1.0e20, 10.0),
        f32::INFINITY
    );
    assert_eq!(SimulatedTpuHal::eval_cody_waite_pow_f32(1.0e-20, 10.0), 0.0);
    let subnorm = f32::from_bits(0x0000_0100);
    let sub_pow = SimulatedTpuHal::eval_cody_waite_pow_f32(subnorm, 0.75);
    let sub_ref = (f64::from(subnorm).powf(0.75)) as f32;
    assert!(ulp_distance_f32(sub_pow, sub_ref) <= 1);
    let hi_mant_pow = SimulatedTpuHal::eval_cody_waite_pow_f32(1.75, 3.25);
    let hi_mant_ref = (1.75_f64.powf(3.25)) as f32;
    assert!(ulp_distance_f32(hi_mant_pow, hi_mant_ref) <= 1);

    // 3. Expm1, Log1p, Log, Atanh, LogSumExp boundary domains
    assert!(SimulatedTpuHal::eval_expm1_taylor_pade_f32(f32::NAN).is_nan());
    assert_eq!(
        SimulatedTpuHal::eval_expm1_taylor_pade_f32(-0.0_f32).to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        SimulatedTpuHal::eval_expm1_taylor_pade_f32(100.0),
        f32::INFINITY
    );
    assert_eq!(SimulatedTpuHal::eval_expm1_taylor_pade_f32(-25.0), -1.0);
    assert!(SimulatedTpuHal::eval_expm1_taylor_pade_f64(f64::NAN).is_nan());

    assert!(SimulatedTpuHal::eval_log1p_taylor_pade_f32(f32::NAN).is_nan());
    assert_eq!(
        SimulatedTpuHal::eval_log1p_taylor_pade_f32(-0.0_f32).to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        SimulatedTpuHal::eval_log1p_taylor_pade_f32(-1.0),
        f32::NEG_INFINITY
    );
    assert!(SimulatedTpuHal::eval_log1p_taylor_pade_f32(-1.5).is_nan());
    assert_eq!(
        SimulatedTpuHal::eval_log1p_taylor_pade_f32(f32::INFINITY),
        f32::INFINITY
    );
    assert!(SimulatedTpuHal::eval_log1p_taylor_pade_f64(f64::NAN).is_nan());
    assert_eq!(SimulatedTpuHal::eval_log1p_taylor_pade_f64(0.0), 0.0);

    assert!(SimulatedTpuHal::eval_log_ieee_f32(f32::NAN).is_nan());
    assert!(SimulatedTpuHal::eval_log_ieee_f32(-0.5).is_nan());
    assert_eq!(SimulatedTpuHal::eval_log_ieee_f32(0.0), f32::NEG_INFINITY);
    assert_eq!(
        SimulatedTpuHal::eval_log_ieee_f32(f32::INFINITY),
        f32::INFINITY
    );
    assert!(
        ulp_distance_f32(
            SimulatedTpuHal::eval_log_ieee_f32(subnorm),
            (f64::from(subnorm).ln()) as f32
        ) <= 1
    );
    assert!(SimulatedTpuHal::eval_log_ieee_f64(-1.0).is_nan());
    assert_eq!(SimulatedTpuHal::eval_log_ieee_f64(0.0), f64::NEG_INFINITY);
    assert_eq!(
        SimulatedTpuHal::eval_log_ieee_f64(f64::INFINITY),
        f64::INFINITY
    );

    assert!(
        ulp_distance_f32(
            SimulatedTpuHal::eval_atanh_f64(1.0e-5) as f32,
            (1.0e-5_f64.atanh()) as f32
        ) <= 1
    );

    assert_eq!(
        SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[]),
        f32::NEG_INFINITY
    );
    assert!(SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[1.0, f32::NAN, 2.0]).is_nan());
    assert_eq!(
        SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[f32::NEG_INFINITY, f32::NEG_INFINITY]),
        f32::NEG_INFINITY
    );
    assert_eq!(
        SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[1.0, f32::INFINITY]),
        f32::INFINITY
    );
    let lse = SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[1.0, 2.0, 3.0]);
    let lse_ref = (3.0_f64 + ((-2.0_f64).exp() + (-1.0_f64).exp()).ln_1p()) as f32;
    assert!(ulp_distance_f32(lse, lse_ref) <= 1);
    assert!(SimulatedTpuHal::eval_log_ieee_f64(f64::NAN).is_nan());
    assert!(SimulatedTpuHal::eval_log_ieee_f64(-1.0).is_nan());
    assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(-4.0, 0.5).is_nan());
    assert_eq!(
        SimulatedTpuHal::eval_cody_waite_pow_f32(f32::INFINITY, 3.0),
        f32::INFINITY
    );
    assert_eq!(
        SimulatedTpuHal::eval_cody_waite_pow_f32(2.0, f32::INFINITY),
        f32::INFINITY
    );
    let f64_pow = SimulatedTpuHal::eval_binary_op(
        TpuOpCode::Pow,
        ElementType::F64,
        &3.0_f64.to_le_bytes(),
        &2.0_f64.to_le_bytes(),
    );
    assert_eq!(f64_pow, 9.0_f64.to_le_bytes().to_vec());
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(96))]

    /// Verifies `<= 1–2 ULP` single-precision accuracy of Cody-Waite `Pow`, Taylor/Padé `Expm1` and `Log1p`, unclamped `Log`, `Asinh`, and `Atanh` across subnormal, near-zero,
    ///
    /// and large-exponent `f32` bit patterns.
    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn proptest_phase5_transcendental_ulp_accuracy(
        raw_x in any_finite_f32_bits(),
        raw_y in -16.0_f32..16.0_f32,
    ) {
        let x = f32::from_bits(raw_x);
        let expm1_actual = SimulatedTpuHal::eval_expm1_taylor_pade_f32(x);
        let expm1_expected = (f64::from(x).exp_m1()) as f32;
        if expm1_expected.is_finite() {
            proptest::prop_assert!(ulp_distance_f32(expm1_actual, expm1_expected) <= 2);
        }

        if x > -1.0_f32 {
            let log1p_actual = SimulatedTpuHal::eval_log1p_taylor_pade_f32(x);
            let log1p_expected = (f64::from(x).ln_1p()) as f32;
            if log1p_expected.is_finite() {
                proptest::prop_assert!(ulp_distance_f32(log1p_actual, log1p_expected) <= 2);
            }
        }

        let ax = x.abs();
        if ax > 0.0_f32 {
            let log_actual = SimulatedTpuHal::eval_log_ieee_f32(ax);
            let log_expected = (f64::from(ax).ln()) as f32;
            proptest::prop_assert!(ulp_distance_f32(log_actual, log_expected) <= 1);

            let pow_actual = SimulatedTpuHal::eval_cody_waite_pow_f32(ax, raw_y);
            let pow_expected = (f64::from(ax).powf(f64::from(raw_y))) as f32;
            if pow_expected.is_finite() && pow_expected >= f32::MIN_POSITIVE {
                proptest::prop_assert!(ulp_distance_f32(pow_actual, pow_expected) <= 2);
            }
        }

        #[allow(clippy::cast_possible_truncation)]
        let asinh_actual = SimulatedTpuHal::eval_asinh_f64(f64::from(x)) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let asinh_expected = f64::from(x).asinh() as f32;
        if asinh_expected.is_finite() {
            proptest::prop_assert!(ulp_distance_f32(asinh_actual, asinh_expected) <= 2);
        }
    }
}

/// Strategy generating finite `f32` bit patterns spanning subnormals, near-zero, and large exponents.
fn any_finite_f32_bits() -> impl proptest::strategy::Strategy<Value = u32> {
    proptest::strategy::Strategy::prop_map(0_u32..0x7F80_0000_u32, |mag| {
        if (mag & 1) == 0 {
            mag
        } else {
            mag | 0x8000_0000
        }
    })
}

/// Exercises hardware `VpuTranscendentalProfile` delegations across `expm1`, `log1p`, `log`, `pow`, `logsumexp`, and `eval_unary_op`,
///
/// plus duplicate/oversized/non-`F32` probed `SparseCore` embedding updates.
#[test]
#[allow(clippy::too_many_lines)]
fn test_eval_vpu_eup_profile_and_probed_sparsecore_non_f32_fallback() {
    use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;
    use crate::hal::vpu_eup_rom::{ScopedVpuTranscendentalProfile, VpuTranscendentalProfile};

    {
        let _guard =
            ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V5pHardwareEup);
        assert!(SimulatedTpuHal::eval_expm1_taylor_pade_f32(0.5_f32).is_finite());
        assert!(SimulatedTpuHal::eval_log1p_taylor_pade_f32(0.5_f32).is_finite());
        assert!(SimulatedTpuHal::eval_log_ieee_f32(2.0_f32).is_finite());
        assert!(
            (SimulatedTpuHal::eval_cody_waite_pow_f32(2.0_f32, 3.0_f32) - 8.0_f32).abs() < 1.0e-2
        );
        assert!(
            (SimulatedTpuHal::eval_cody_waite_pow_f32(-2.0_f32, 3.0_f32) + 8.0_f32).abs() < 1.0e-2
        );
        assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(f32::INFINITY, 3.0_f32).is_infinite());
        assert!(SimulatedTpuHal::eval_cody_waite_pow_f32(2.0_f32, f32::INFINITY).is_infinite());
        assert!(SimulatedTpuHal::eval_max_shifted_logsumexp_f32(&[1.0_f32, 2.0_f32]).is_finite());
        assert_eq!(
            SimulatedTpuHal::eval_unary_op(
                TpuOpCode::ExpF32,
                ElementType::F32,
                &1.0_f32.to_le_bytes(),
            )
            .len(),
            4
        );
    }

    let base_attr = SparseCoreEmbeddingUpdateAttr {
        table_rows: 4,
        feature_width: 2,
        scatter_overwrite: false,
        has_probe_gather: true,
        probe_col_start: 0,
        probe_col_limit: 2,
        probe_col_stride: 1,
    };
    let tbl_f32 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let upd_f32 = ElementType::F32.pack_from_f64_slice(&[0.5, 0.5]);
    let one_id = 0_i32.to_le_bytes();

    // Duplicate `probe_ids` (`[0, 0]`) in `F32 && len <= 32` fast path
    let dup_probes: Vec<u8> = [0_i32, 0_i32]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    assert_eq!(
        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
            &base_attr,
            ElementType::F32,
            ElementType::S32,
            ElementType::S32,
            &[&tbl_f32, &one_id, &upd_f32, &dup_probes],
            CollectiveReductionOp::Sum,
        )
        .map_or(0, |v| v.len()),
        16
    );

    // `ElementType::F32` with `probe_ids.len() == 33` (`> 32` -> `6256:45(F)`)
    let probes_33: Vec<u8> = (0..33_i32)
        .map(|i| i % 4)
        .flat_map(i32::to_le_bytes)
        .collect();
    assert_eq!(
        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
            &base_attr,
            ElementType::F32,
            ElementType::S32,
            ElementType::S32,
            &[&tbl_f32, &one_id, &upd_f32, &probes_33],
            CollectiveReductionOp::Sum,
        )
        .map_or(0, |v| v.len()),
        33 * 2 * 4
    );

    // Non-`F32` (`ElementType::F64` -> `6256:12(F)`) with short `table_bytes` & `step_bytes`,
    // duplicate `probe_ids` (`[0, 0, 2]`), probed & non-probed `ids` (`[0, 1, 2]`),
    // `scatter_overwrite = true`, and all 4 `CollectiveReductionOp` combiner variants.
    let tbl_1row_f64 = ElementType::F64.pack_from_f64_slice(&[10.0, 20.0]);
    let step_1row_f64 = ElementType::F64.pack_from_f64_slice(&[3.0, 4.0]);
    let ids_3: Vec<u8> = [0_i32, 1_i32, 2_i32]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let probes_3: Vec<u8> = [0_i32, 0_i32, 2_i32]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();

    let overwrite_attr = SparseCoreEmbeddingUpdateAttr {
        scatter_overwrite: true,
        ..base_attr
    };
    assert_eq!(
        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
            &overwrite_attr,
            ElementType::F64,
            ElementType::S32,
            ElementType::S32,
            &[&tbl_1row_f64, &ids_3, &step_1row_f64, &probes_3],
            CollectiveReductionOp::Sum,
        )
        .map_or(0, |v| v.len()),
        3 * 2 * 8
    );
    for op in [
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Sum,
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                &base_attr,
                ElementType::F64,
                ElementType::S32,
                ElementType::S32,
                &[&tbl_1row_f64, &ids_3, &step_1row_f64, &probes_3],
                op,
            )
            .map_or(0, |v| v.len()),
            3 * 2 * 8
        );
    }

    // Phase 5 §8.1: Verify `reduce_sum_intra_replica_vpu_tree_f32` across empty, bf16 subnormal, and 4-shard f32 trees
    assert!(
        SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
            &[],
            &[],
            2,
            false,
            crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
        )
        .iter()
        .all(|&v| v == 0.0_f32)
    );
    let sub_bf16 = half::bf16::from_bits(0x0001).to_le_bytes();
    let norm_bf16 = half::bf16::from_f32(0.5).to_le_bytes();
    let mut s_bf16 = Vec::from(sub_bf16);
    s_bf16.extend_from_slice(&norm_bf16);
    let bf16_refs: [&[u8]; 4] = [&s_bf16, &s_bf16, &s_bf16, &s_bf16];
    let red_ftz = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
        &bf16_refs,
        &[0, 1, 2, 3],
        2,
        true,
        crate::types::VpuDenormalFlushMode::FlushSignPreservingZero,
    );
    assert_eq!(red_ftz.first().copied(), Some(0.0_f32));
    assert_eq!(red_ftz.get(1).copied(), Some(2.0_f32));
}

/// Exercises `DotGeneralF32` `dual_gemm_backward` guard fallbacks when `input_shapes` has
/// fewer than 2 tensors, non-2D ranks, or truncated operand buffers returning `Err`.
#[test]
fn test_eval_dual_gemm_backward_shape_and_error_fallbacks() {
    use crate::compiler::TpuInstructionBundle;
    use crate::compiler::opcode::DualGemmBackwardAttrs;
    use crate::types::DualGemmBackwardKind;

    let mk_sh = |dims: &[i64]| Shape {
        element_type: ElementType::F32,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
    };
    let dual_attr = Some(DualGemmBackwardAttrs {
        kind: DualGemmBackwardKind::InputAndWeightGradSharedDy,
        dw_output_slot: 4,
        async_dw_all_reduce_overlap: false,
    });
    let sh_1d = mk_sh(&[4]);
    let sh_2d = mk_sh(&[2, 2]);
    let sh_3d = mk_sh(&[1, 2, 2]);
    let out_sh = mk_sh(&[2, 2]);
    let full_buf = vec![0_u8; 16];
    let empty_buf: [u8; 0] = [];

    for (shapes, ops) in [
        (
            vec![sh_2d.clone()],
            [full_buf.as_slice(), full_buf.as_slice()],
        ),
        (
            vec![sh_1d, sh_2d.clone()],
            [full_buf.as_slice(), full_buf.as_slice()],
        ),
        (
            vec![sh_2d.clone(), sh_3d],
            [full_buf.as_slice(), full_buf.as_slice()],
        ),
        (
            vec![sh_2d.clone(), sh_2d],
            [empty_buf.as_slice(), empty_buf.as_slice()],
        ),
    ] {
        let bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: shapes,
                output_shape: Some(out_sh.clone()),
                dual_gemm_backward: dual_attr,
                ..InstructionAttrs::default()
            },
        };
        let out = SimulatedTpuHal::eval_bundle_with_attrs(&bundle, ElementType::F32, &ops);
        assert_eq!(out.len(), 16);
    }
}

/// Covers `reduce_sum_intra_replica_vpu_tree_f32` single-replica `BF16`, `>= 262_144` parallel 2-way and 4-way shards, 3-replica general binary-tree recursion,
///
/// and sub-byte `S4` `execute_rendezvous_slices` `AllGather`, `CollectivePermute`, and `AllToAll` paths.
#[test]
fn test_spmd_vpu_tree_parallel_recursive_and_sub_byte_collective_branches() {
    use crate::types::VpuDenormalFlushMode;

    let bf16_one = half::bf16::from_f32(1.5_f32).to_le_bytes();
    let single_bf16 = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
        &[bf16_one.as_slice()],
        &[0],
        1,
        true,
        VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
    );
    assert_eq!(
        single_bf16.first().copied().map(f32::to_bits),
        Some(1.5_f32.to_bits())
    );

    let par_elems = 262_144_usize;
    let par_bf16 = vec![0_u8; par_elems * 2];
    let par_2way = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
        &[par_bf16.as_slice(), par_bf16.as_slice()],
        &[0, 1],
        par_elems,
        true,
        VpuDenormalFlushMode::PreserveIeeeSubnormals,
    );
    assert_eq!(par_2way.len(), par_elems);

    let par_4way = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
        &[
            par_bf16.as_slice(),
            par_bf16.as_slice(),
            par_bf16.as_slice(),
            par_bf16.as_slice(),
        ],
        &[0, 1, 2, 3],
        par_elems,
        true,
        VpuDenormalFlushMode::PreserveIeeeSubnormals,
    );
    assert_eq!(par_4way.len(), par_elems);

    let f32_two = 2.0_f32.to_le_bytes();
    let tree_3way = SpmdCollectiveRendezvousEngine::reduce_sum_intra_replica_vpu_tree_f32(
        &[f32_two.as_slice(), f32_two.as_slice(), f32_two.as_slice()],
        &[0, 1, 2],
        1,
        false,
        VpuDenormalFlushMode::PreserveIeeeSubnormals,
    );
    assert_eq!(
        tree_3way.first().copied().map(f32::to_bits),
        Some(6.0_f32.to_bits())
    );

    let s4_sh = Shape {
        element_type: ElementType::S4,
        dims: vec![2],
        dynamic_dims: vec![false],
        layout: MemoryLayout::default_tpu_tiled(1),
    };
    let s4_attrs = InstructionAttrs {
        input_shapes: vec![s4_sh],
        ..InstructionAttrs::default()
    };
    let s4_shards: [&[u8]; 2] = [&[0x21_u8], &[0x43_u8]];
    for op in [
        TpuOpCode::CollectivePermute,
        TpuOpCode::AllGather,
        TpuOpCode::AllToAll,
    ] {
        let res = SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
            op,
            ElementType::S4,
            &s4_shards,
            &s4_attrs,
        );
        assert_eq!(res.len(), 2);
    }
}

/// Covers N-D byte-odometer `Transpose`, invalid-permutation fallback closures, sub-byte/zero-byte, short/empty buffer, identity 2D,
///
/// and mixed-dtype integer/float `Transpose` paths.
#[test]
fn test_eval_transpose_nd_odometer_and_fallback_branches() {
    use crate::compiler::TpuInstructionBundle;

    let mk_sh = |et: ElementType, dims: &[i64]| Shape {
        element_type: et,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
    };
    let mk_tr = |in_sh: Shape, perm: Vec<usize>| TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Transpose,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![in_sh],
            permutation: perm,
            ..InstructionAttrs::default()
        },
    };

    let b16 = [0_u8; 16];
    let b32 = [0_u8; 32];
    for (in_et, dims, perm, out_et, payload, expected_len) in [
        (
            ElementType::F32,
            [2_i64, 2].as_slice(),
            vec![1, 0],
            ElementType::S32,
            b16.as_slice(),
            16_usize,
        ),
        (
            ElementType::S32,
            [2, 2].as_slice(),
            vec![1, 0],
            ElementType::F32,
            b16.as_slice(),
            16,
        ),
        (
            ElementType::F32,
            [2, 1, 2].as_slice(),
            vec![2, 0, 1],
            ElementType::F32,
            b16.as_slice(),
            16,
        ),
        (
            ElementType::F32,
            [2, 2, 2].as_slice(),
            vec![0, 0, 0],
            ElementType::F32,
            b32.as_slice(),
            32,
        ),
        (
            ElementType::F32,
            [2, 2].as_slice(),
            vec![0, 1],
            ElementType::F32,
            b16.as_slice(),
            16,
        ),
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &mk_tr(mk_sh(in_et, dims), perm),
                out_et,
                &[payload],
            )
            .len(),
            expected_len
        );
    }
    for (et, perm, payload) in [
        (ElementType::F32, vec![1, 0], [0_u8; 4].as_slice()),
        (ElementType::F32, vec![1, 0], [].as_slice()),
        (ElementType::S4, vec![0, 1], [0x12_u8, 0x34_u8].as_slice()),
        (ElementType::Token, vec![1, 0], [].as_slice()),
    ] {
        let _ = SimulatedTpuHal::eval_bundle_with_attrs(
            &mk_tr(mk_sh(et, &[2, 2]), perm),
            et,
            &[payload],
        );
    }
}

/// Covers `Ironwood` `MX` `DotGeneralF32` missing-operand, `rhs_n_major` scale layout, and
/// block-scale validation fallback branches.
#[test]
fn test_eval_ironwood_mx_dot_operand_and_layout_branches() {
    use crate::compiler::TpuInstructionBundle;
    use crate::compiler::opcode::IronwoodMxBlockScaledDotAttrs;
    use crate::types::MxScalingBlockSize;

    let mk_sh = |et: ElementType, dims: &[i64]| Shape {
        element_type: et,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
    };
    let mx_base = |cols_n: usize, r_sc_dims: &[i64]| TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![
                mk_sh(ElementType::F4E2M1Fn, &[1, 32]),
                mk_sh(ElementType::F8E8M0Fnu, &[1, 1]),
                mk_sh(
                    ElementType::F4E2M1Fn,
                    &[32, i64::try_from(cols_n).unwrap_or(1)],
                ),
                mk_sh(ElementType::F8E8M0Fnu, r_sc_dims),
            ],
            ironwood_mx_dot: Some(IronwoodMxBlockScaledDotAttrs {
                lhs_payload_dtype: ElementType::F4E2M1Fn,
                rhs_payload_dtype: ElementType::F4E2M1Fn,
                block_size: MxScalingBlockSize::Block32OcpMxV1,
                rows_m: 1,
                inner_k: 32,
                cols_n,
            }),
            ..InstructionAttrs::default()
        },
    };
    let b16 = [0_u8; 16];
    let b32 = [0_u8; 32];
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mx_base(2, &[2, 1]),
        ElementType::F32,
        &[&b16, &[127_u8]],
    );
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &mx_base(2, &[2, 1]),
            ElementType::F32,
            &[&b16, &[127_u8], &b32, &[127_u8; 2]],
        )
        .len(),
        8
    );
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &mx_base(1, &[1, 1]),
        ElementType::F32,
        &[&[], &[127_u8], &b16, &[127_u8]],
    );
    let _v4_guard =
        ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V4V5eHardwareEup);
    let v4_erfinv = SimulatedTpuHal::eval_erf_inv_f32(-0.820_535_6_f32);
    assert!(
        v4_erfinv
            .mul_add(std::f32::consts::SQRT_2, 1.342_425_7_f32)
            .abs()
            < 1.0e-6_f32
    );
}

/// Covers broadcast `Clamp`, `Ieee754Full` multi-strip `F32` unary kernels (`>= 64` B),
/// `eval_dot_general` shape-mismatch fallbacks, and `< 262_144` parallel `S32` binary shards.
#[test]
fn test_eval_ieee754_unary_strip_broadcast_clamp_and_dot_fallbacks() -> LibTpuResult<()> {
    let clamp_t: Vec<u8> = [-2.0_f32, 0.25_f32, 1.5_f32, 3.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let clamped = SimulatedTpuHal::eval_select_or_clamp(
        TpuOpCode::Clamp,
        ElementType::F32,
        &[&0.0_f32.to_le_bytes(), &clamp_t, &1.0_f32.to_le_bytes()],
    );
    assert_eq!(clamped.len(), 16);
    let cond_f32_pair: Vec<u8> = [0.0_f32, 1.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let selected_non_pred = SimulatedTpuHal::eval_select_or_clamp(
        TpuOpCode::Select,
        ElementType::F32,
        &[&cond_f32_pair, &clamp_t, &clamp_t],
    );
    assert_eq!(selected_non_pred.len(), 16);

    {
        let _ieee = ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::Ieee754Full);
        let mut strip_vals = Vec::with_capacity(300);
        strip_vals.push(f32::NAN);
        strip_vals.push(-2.5_f32);
        strip_vals.push(0.0_f32);
        strip_vals.push(2.5_f32);
        for idx in 4..300_u16 {
            strip_vals.push(f32::from(idx).mul_add(0.01_f32, -1.5_f32));
        }
        let strip_bytes: Vec<u8> = strip_vals.into_iter().flat_map(f32::to_le_bytes).collect();
        for op in [
            TpuOpCode::NegF32,
            TpuOpCode::Abs,
            TpuOpCode::ExpF32,
            TpuOpCode::Expm1,
            TpuOpCode::Log,
            TpuOpCode::Log1p,
            TpuOpCode::Sqrt,
            TpuOpCode::Rsqrt,
            TpuOpCode::TanhF32,
            TpuOpCode::Logistic,
            TpuOpCode::Sine,
            TpuOpCode::Cosine,
            TpuOpCode::Floor,
            TpuOpCode::Ceil,
            TpuOpCode::RoundNearestEven,
            TpuOpCode::RoundNearestAfz,
            TpuOpCode::Sign,
        ] {
            let res = SimulatedTpuHal::eval_unary_op(op, ElementType::F32, &strip_bytes);
            assert_eq!(res.len(), strip_bytes.len());
        }
    }

    let sh_2x3 = Shape::new(ElementType::F32, vec![2, 3], None, None)?;
    let sh_4x5 = Shape::new(ElementType::F32, vec![4, 5], None, None)?;
    let sh_3x5 = Shape::new(ElementType::F32, vec![3, 5], None, None)?;
    let sh_bad = Shape::new(ElementType::F32, vec![9, 9], None, None)?;
    let sh_scalar = Shape::new(ElementType::F32, Vec::new(), None, None)?;
    let v_lhs = [1.0_f64; 6];
    let v_rhs_bad = [1.0_f64; 20];
    let v_rhs_ok = [1.0_f64; 15];

    // Outer product rejected (`dot_rhs_contracting_dims` non-empty) + `lhs_k != rhs_k` fallback (`None` & `Some`).
    let mismatch_none = InstructionAttrs {
        input_shapes: vec![sh_2x3.clone(), sh_4x5.clone()],
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_dot_general(ElementType::F32, &v_lhs, &v_rhs_bad, &mismatch_none)
            .len(),
        0
    );
    let mismatch_some = InstructionAttrs {
        input_shapes: vec![sh_2x3.clone(), sh_4x5],
        output_shape: Some(sh_bad.clone()),
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_dot_general(ElementType::F32, &v_lhs, &v_rhs_bad, &mismatch_some)
            .len(),
        81 * 4
    );
    // `lhs_k == rhs_k` with mismatched `output_shape` (`out_matches == false`) and empty `dims` (`out_matches == true`).
    let out_mismatch = InstructionAttrs {
        input_shapes: vec![sh_2x3.clone(), sh_3x5.clone()],
        output_shape: Some(sh_bad),
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_dot_general(ElementType::F32, &v_lhs, &v_rhs_ok, &out_mismatch).len(),
        81 * 4
    );
    let out_empty_dims = InstructionAttrs {
        input_shapes: vec![sh_2x3, sh_3x5],
        output_shape: Some(sh_scalar),
        dot_rhs_contracting_dims: vec![0],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_dot_general(ElementType::F32, &v_lhs, &v_rhs_ok, &out_empty_dims)
            .len(),
        10 * 4
    );

    // `< 262_144`-element `S32` binary shard path (`n = 32`).
    let s32_buf = vec![1_u8; 32 * 4];
    let s32_out = SimulatedTpuHal::try_eval_large_parallel_binary_op_with_isa(
        TpuOpCode::AddS32,
        ElementType::S32,
        &s32_buf,
        &s32_buf,
        SimdIsaLevel::ScalarPortable,
    );
    assert_eq!(s32_out.as_ref().map(Vec::len), Some(32 * 4));
    Ok(())
}
