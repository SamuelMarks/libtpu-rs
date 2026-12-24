//! Unit tests for VPU EUP ROM transcendental silicon fidelity and Pallas subnormal characterization.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_vpu_transcendental_profile_selection_and_scope_guard() {
    assert_eq!(
        VpuTranscendentalProfile::from_raw(0),
        VpuTranscendentalProfile::Ieee754Full
    );
    assert_eq!(
        VpuTranscendentalProfile::from_raw(1),
        VpuTranscendentalProfile::V4V5eHardwareEup
    );
    assert_eq!(
        VpuTranscendentalProfile::from_raw(2),
        VpuTranscendentalProfile::V5pHardwareEup
    );
    assert_eq!(
        VpuTranscendentalProfile::from_raw(3),
        VpuTranscendentalProfile::V6eHardwareEup
    );
    assert_eq!(
        VpuTranscendentalProfile::from_raw(99),
        VpuTranscendentalProfile::Ieee754Full
    );

    for tpu_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        assert_eq!(
            VpuTranscendentalProfile::for_physical_generation(tpu_gen, false),
            VpuTranscendentalProfile::Ieee754Full
        );
    }
    assert_eq!(
        VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V4, true),
        VpuTranscendentalProfile::V4V5eHardwareEup
    );
    assert_eq!(
        VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V4Lite, true),
        VpuTranscendentalProfile::V4V5eHardwareEup
    );
    assert_eq!(
        VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V5e, true),
        VpuTranscendentalProfile::V4V5eHardwareEup
    );
    assert_eq!(
        VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V5p, true),
        VpuTranscendentalProfile::V5pHardwareEup
    );
    assert_eq!(
        VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V6e, true),
        VpuTranscendentalProfile::V6eHardwareEup
    );
    assert_eq!(
        VpuTranscendentalProfile::for_physical_generation(TpuGeneration::V7x, true),
        VpuTranscendentalProfile::Ieee754Full
    );

    assert_eq!(
        active_vpu_transcendental_profile(),
        VpuTranscendentalProfile::Ieee754Full
    );
    {
        let _noop = ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::Ieee754Full);
        assert_eq!(
            active_vpu_transcendental_profile(),
            VpuTranscendentalProfile::Ieee754Full
        );
        let _g1 = ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V4V5eHardwareEup);
        assert_eq!(
            active_vpu_transcendental_profile(),
            VpuTranscendentalProfile::V4V5eHardwareEup
        );
        let _same =
            ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V4V5eHardwareEup);
        let _g2 = ScopedVpuTranscendentalProfile::enter(VpuTranscendentalProfile::V5pHardwareEup);
        assert_eq!(
            active_vpu_transcendental_profile(),
            VpuTranscendentalProfile::V5pHardwareEup
        );
    }
    assert_eq!(
        active_vpu_transcendental_profile(),
        VpuTranscendentalProfile::Ieee754Full
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_vpu_eup_rom_transcendental_silicon_fidelity_and_edge_cases() {
    // Verify silicon parity on #3 (9.0^2.0 + 4.5), #8, #14, #57, #80 across V4/V5e and V5p
    let prof_lite = VpuTranscendentalProfile::V4V5eHardwareEup;
    let prof_viper = VpuTranscendentalProfile::V5pHardwareEup;
    let ieee = VpuTranscendentalProfile::Ieee754Full;

    let p3_lite = 4.5_f32 + eval_positive_pow_with_profile_f32(prof_lite, 9.0, 2.0);
    assert!((p3_lite - 85.499_77_f32).abs() < 1.5e-5);
    let p3_viper = 4.5_f32 + eval_positive_pow_with_profile_f32(prof_viper, 9.0, 2.0);
    assert!((p3_viper - 85.499_94_f32).abs() < 1.5e-5);
    let p3_ieee = 4.5_f32 + eval_positive_pow_with_profile_f32(ieee, 9.0, 2.0);
    assert!((p3_ieee - 85.5_f32).abs() < 1.0e-5);

    let w8_v5e = eval_exp_with_profile_f32(prof_lite, 0.5)
        + eval_expm1_with_profile_f32(prof_lite, 0.5)
        + eval_log_with_profile_f32(prof_lite, 0.5)
        + eval_log1p_with_profile_f32(prof_lite, 0.5);
    assert!((w8_v5e - 2.009_821_4_f32).abs() < 1.0e-5);

    let w14_v5e = eval_asinh_with_profile_f32(prof_lite, -0.2)
        + eval_acosh_with_profile_f32(prof_lite, 1.5)
        + eval_atanh_with_profile_f32(prof_lite, -0.2);
    assert!((w14_v5e - 0.560_892_46_f32).abs() < 1.5e-5);

    let t57 = eval_tanh_with_profile_f32(prof_lite, 1.8 * 1.8);
    let g57 = 2.0_f32 * 1.8_f32 * t57.mul_add(-t57, 1.0_f32);
    assert!((g57 - 0.022_122_672_f32).abs() < 1.5e-5);

    for prof in [ieee, prof_lite, prof_viper] {
        assert!(eval_exp2_with_profile_f32(prof, f32::NAN).is_nan());
        assert_eq!(eval_exp2_with_profile_f32(prof, 130.0), f32::INFINITY);
        assert!(eval_exp2_with_profile_f32(prof, -130.0) >= 0.0);
        assert_eq!(eval_exp2_with_profile_f32(prof, 0.0), 1.0);
        assert_eq!(eval_exp2_with_profile_f32(prof, 8.0), 256.0);
        assert!((eval_exp2_with_profile_f32(prof, 0.5) - std::f32::consts::SQRT_2).abs() < 2.0e-5);
        assert!(eval_exp_with_profile_f32(prof, 0.25) > 1.2);

        assert!(eval_expm1_with_profile_f32(prof, f32::NAN).is_nan());
        assert_eq!(
            eval_expm1_with_profile_f32(prof, -0.0_f32).to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(eval_expm1_with_profile_f32(prof, 100.0), f32::INFINITY);
        assert_eq!(eval_expm1_with_profile_f32(prof, -25.0), -1.0);
        assert!((eval_expm1_with_profile_f32(prof, 1.0e-4) - 1.0e-4).abs() < 1.0e-7);

        assert!(eval_log2_with_profile_f32(prof, f32::NAN).is_nan());
        assert!(eval_log2_with_profile_f32(prof, -1.0).is_nan());
        assert_eq!(eval_log2_with_profile_f32(prof, 0.0), f32::NEG_INFINITY);
        assert_eq!(
            eval_log2_with_profile_f32(prof, f32::INFINITY),
            f32::INFINITY
        );
        assert_eq!(eval_log2_with_profile_f32(prof, 0.5), -1.0);
        assert_eq!(eval_log2_with_profile_f32(prof, 8.0), 3.0);
        assert!((eval_log2_with_profile_f32(prof, 1.5) - 1.5_f32.log2()).abs() < 1.0e-4);
        assert_eq!(eval_log2_with_profile_f32(prof, f32::from_bits(1)), -149.0);
        assert!(eval_log2_with_profile_f32(prof, 1.0e-40) < -126.0);

        assert!(eval_log_with_profile_f32(prof, f32::NAN).is_nan());
        assert!(eval_log_with_profile_f32(prof, -1.0).is_nan());
        assert_eq!(eval_log_with_profile_f32(prof, 0.0), f32::NEG_INFINITY);
        assert_eq!(
            eval_log_with_profile_f32(prof, f32::INFINITY),
            f32::INFINITY
        );
        assert!((eval_log_with_profile_f32(prof, 2.5) - 2.5_f32.ln()).abs() < 2.0e-4);

        assert!(eval_log1p_with_profile_f32(prof, f32::NAN).is_nan());
        assert_eq!(eval_log1p_with_profile_f32(prof, 0.0), 0.0);
        assert!(eval_log1p_with_profile_f32(prof, -1.5).is_nan());
        assert_eq!(eval_log1p_with_profile_f32(prof, -1.0), f32::NEG_INFINITY);
        assert_eq!(
            eval_log1p_with_profile_f32(prof, f32::INFINITY),
            f32::INFINITY
        );
        assert!((eval_log1p_with_profile_f32(prof, 1.0e-4) - 1.0e-4).abs() < 1.0e-7);

        assert!(eval_tanh_with_profile_f32(prof, f32::NAN).is_nan());
        assert_eq!(eval_tanh_with_profile_f32(prof, 0.0), 0.0);
        assert_eq!(eval_tanh_with_profile_f32(prof, 10.0), 1.0);
        assert_eq!(eval_tanh_with_profile_f32(prof, -10.0), -1.0);
        assert!((eval_logistic_with_profile_f32(prof, 0.0) - 0.5).abs() < 1.0e-4);

        assert!(eval_asinh_with_profile_f32(prof, f32::NAN).is_nan());
        assert_eq!(
            eval_asinh_with_profile_f32(prof, f32::INFINITY),
            f32::INFINITY
        );
        assert_eq!(eval_asinh_with_profile_f32(prof, 0.0), 0.0);
        assert!(eval_asinh_with_profile_f32(prof, 2.0e8) > 18.0);

        assert!(eval_acosh_with_profile_f32(prof, f32::NAN).is_nan());
        assert!(eval_acosh_with_profile_f32(prof, 0.5).is_nan());
        assert_eq!(eval_acosh_with_profile_f32(prof, 1.0), 0.0);
        assert_eq!(
            eval_acosh_with_profile_f32(prof, f32::INFINITY),
            f32::INFINITY
        );
        assert!(eval_acosh_with_profile_f32(prof, 2.0e8) > 18.0);

        assert!(eval_atanh_with_profile_f32(prof, f32::NAN).is_nan());
        assert_eq!(eval_atanh_with_profile_f32(prof, 0.0), 0.0);
        assert!(eval_atanh_with_profile_f32(prof, 1.5).is_nan());
        assert_eq!(eval_atanh_with_profile_f32(prof, 1.0), f32::INFINITY);
        assert_eq!(eval_atanh_with_profile_f32(prof, -1.0), f32::NEG_INFINITY);
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::suboptimal_flops)]
fn test_phase5_pallas_vpu_subnormals_all_8_generations_and_v5p_5e6_parity() -> LibTpuResult<()> {
    // 1. Verify v5p-8 #3 (<= 2.0e-06), #8 (<= 5.0e-06), and #67 (<= 5.0e-06) targets!
    let viper = VpuTranscendentalProfile::V5pHardwareEup;
    let v5p_w3_og = [5.414_215_f32, 10.666_667_f32, 85.499_94_f32, 66.0_f32];
    for ((a, b), &og) in [(2.0_f32, 0.5_f32), (4.0, 1.5), (9.0, 2.0), (16.0, 0.25)]
        .into_iter()
        .zip(v5p_w3_og.iter())
    {
        let got = (a / b) + eval_positive_pow_with_profile_f32(viper, a, b);
        assert!(
            (got - og).abs() <= 2.0e-6_f32,
            "v5p #3 ({a},{b}) got={got} og={og}"
        );
    }

    let v5p_w8_og = [
        -0.996_932_3_f32,
        2.009_759_7_f32,
        6.611_011_f32,
        25.534_014_f32,
    ];
    for (&x, &og) in [0.1_f32, 0.5, 1.2, 2.5].iter().zip(v5p_w8_og.iter()) {
        let got = ((eval_exp_with_profile_f32(viper, x) + eval_expm1_with_profile_f32(viper, x))
            + eval_log_with_profile_f32(viper, x))
            + eval_log1p_with_profile_f32(viper, x);
        assert!(
            (got - og).abs() <= 5.0e-6_f32,
            "v5p #8 x={x} got={got} og={og}"
        );
    }

    let v5p_w67_og = [
        1.355_379_7_f32,
        1.615_086_1_f32,
        1.879_682_1_f32,
        2.142_251_f32,
    ];
    let mut grad_cols = [0.0_f32; 4];
    for row in 0..16_u16 {
        let mut z = 0.0_f32;
        let mut x_bf16_row = [0.0_f32; 4];
        for (col, slot) in x_bf16_row.iter_mut().enumerate() {
            let raw = f32::from(row * 4 + u16::try_from(col).unwrap_or(0)) * 0.1_f32;
            let xb = half::bf16::from_f32(raw).to_f32();
            *slot = xb;
            z += xb * 0.25_f32;
        }
        let tz = eval_tanh_with_profile_f32(viper, z);
        let dy_bf16 = half::bf16::from_f32(1.0_f32 - tz * tz).to_f32();
        for (g_slot, &xb) in grad_cols.iter_mut().zip(x_bf16_row.iter()) {
            *g_slot += xb * dy_bf16;
        }
    }
    for (&got, &og) in grad_cols.iter().zip(v5p_w67_og.iter()) {
        assert!((got - og).abs() <= 5.0e-6_f32, "v5p #67 got={got} og={og}");
    }

    // 2. Characterize Pallas VPU subnormals across all 8 generations (V2..=V7x) + ScopedVpuDenormalFlushMode!
    assert_eq!(
        active_vpu_denormal_flush_mode(),
        VpuDenormalFlushMode::PreserveIeeeSubnormals
    );
    {
        let _noop = ScopedVpuDenormalFlushMode::enter(VpuDenormalFlushMode::PreserveIeeeSubnormals);
        let _g1 = ScopedVpuDenormalFlushMode::enter(VpuDenormalFlushMode::FlushSignPreservingZero);
        assert_eq!(
            active_vpu_denormal_flush_mode(),
            VpuDenormalFlushMode::FlushSignPreservingZero
        );
        let _g2 = ScopedVpuDenormalFlushMode::enter(
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
        );
        assert_eq!(
            active_vpu_denormal_flush_mode(),
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero
        );
    }
    assert_eq!(
        active_vpu_denormal_flush_mode(),
        VpuDenormalFlushMode::PreserveIeeeSubnormals
    );

    let neg_sub_bf16 = half::bf16::from_bits(0x8001);
    assert_eq!(
        flush_vpu_subnormal_bf16(VpuDenormalFlushMode::PreserveIeeeSubnormals, neg_sub_bf16)
            .to_bits(),
        0x8001
    );
    assert_eq!(
        flush_vpu_subnormal_bf16(VpuDenormalFlushMode::FlushSignPreservingZero, neg_sub_bf16)
            .to_bits(),
        0x8000
    );
    assert_eq!(
        flush_vpu_subnormal_bf16(
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
            neg_sub_bf16
        )
        .to_bits(),
        0x0000
    );
    assert_eq!(
        flush_vpu_subnormal_bf16(
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
            half::bf16::from_bits(0x8000)
        )
        .to_bits(),
        0x0000
    );
    assert_eq!(
        flush_vpu_subnormal_bf16(
            VpuDenormalFlushMode::FlushSignPreservingZero,
            half::bf16::from_f32(1.5)
        ),
        half::bf16::from_f32(1.5)
    );

    assert!(
        eval_pallas_vpu_mul_f32(VpuDenormalFlushMode::PreserveIeeeSubnormals, f32::NAN, 1.0)
            .is_nan()
    );
    assert!(
        eval_pallas_vpu_div_f32(VpuDenormalFlushMode::PreserveIeeeSubnormals, f32::NAN, 1.0)
            .is_nan()
    );
    assert!(
        eval_pallas_vpu_rsqrt_f32(VpuDenormalFlushMode::PreserveIeeeSubnormals, f32::NAN).is_nan()
    );
    assert!(eval_pallas_vpu_rsqrt_f32(VpuDenormalFlushMode::PreserveIeeeSubnormals, -1.0).is_nan());
    assert_eq!(
        eval_pallas_vpu_rsqrt_f32(VpuDenormalFlushMode::FlushSignPreservingZero, -0.0_f32),
        f32::NEG_INFINITY
    );
    assert_eq!(
        eval_pallas_vpu_rsqrt_f32(
            VpuDenormalFlushMode::FlushInputsAndOutputsToPositiveZero,
            -0.0_f32
        ),
        f32::INFINITY
    );
    assert_eq!(ulp_distance_f32(f32::NAN, f32::NAN), 0);
    assert_eq!(ulp_distance_f32(f32::NAN, 1.0), u32::MAX);
    assert_eq!(ulp_distance_f32(1.0, f32::NAN), u32::MAX);
    assert_eq!(ulp_distance_f32(0.0, -0.0), 1);
    assert!(ulp_distance_f32(-1.0, 1.0) > 1);

    for tpu_gen in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let rep =
            characterize_pallas_vpu_subnormals_for_generation(tpu_gen, UlpErrorBound(1), None)?;
        assert_eq!(rep.generation, tpu_gen);
        assert!(rep.samples_tested >= 46);
        assert!(rep.max_observed_ulp.as_u32() <= 1);
    }

    // Verify oracle drift triggers `LibTpuError::VpuSubnormalCharacterizationError` across all 5 ops!
    for drifting_op in [
        "pallas.vpu.mul",
        "pallas.vpu.div",
        "pallas.vpu.rcp",
        "pallas.vpu.rsqrt",
        "pallas.vpu.exp2",
    ] {
        let bad_oracle = |op: &'static str, _x: f32| -> f32 {
            if op == drifting_op {
                42.0_f32
            } else {
                f32::NAN
            }
        };
        let passthrough_or_drift = |op: &'static str, x: f32| -> f32 {
            if op == drifting_op {
                return bad_oracle(op, x);
            }
            let m = VpuDenormalFlushMode::FlushSignPreservingZero;
            match op {
                "pallas.vpu.mul" => eval_pallas_vpu_mul_f32(m, x, 0.5),
                "pallas.vpu.div" => eval_pallas_vpu_div_f32(m, x, 2.0),
                "pallas.vpu.rcp" => eval_pallas_vpu_rcp_f32(m, x),
                "pallas.vpu.rsqrt" => eval_pallas_vpu_rsqrt_f32(m, x),
                _ => eval_pallas_vpu_exp2_f32(TpuGeneration::V5p, x),
            }
        };
        let err_res = characterize_pallas_vpu_subnormals_for_generation(
            TpuGeneration::V5p,
            UlpErrorBound(1),
            Some(&passthrough_or_drift),
        );
        assert!(matches!(
            err_res,
            Err(LibTpuError::VpuSubnormalCharacterizationError(_))
        ));
    }

    // 3. Phase 5 §8.2: Verify `V4_HARDWARE_EUP` / `V5E_HARDWARE_EUP` (`v4-8` & `v5litepod-4`)
    // silicon oracle parity `<= 5.0e-06` across `#3` (`elem_sub_div_power`), `#8`
    // (`exp_expm1_log_log1p`), `#9` (`sin_cos_tanh_atan2`), and `#57` (`autodiff_grad_grad_and_vmap_grad`)!
    let v4_eup = VpuTranscendentalProfile::V4_HARDWARE_EUP;
    assert_eq!(v4_eup, VpuTranscendentalProfile::V5E_HARDWARE_EUP);
    let v4_w3_og = [5.414_211_3_f32, 10.666_667_f32, 85.499_77_f32, 66.0_f32];
    for ((a, b), &og) in [(2.0_f32, 0.5_f32), (4.0, 1.5), (9.0, 2.0), (16.0, 0.25)]
        .into_iter()
        .zip(v4_w3_og.iter())
    {
        let got = (a / b) + eval_positive_pow_with_profile_f32(v4_eup, a, b);
        assert!(
            (got - og).abs() <= 5.0e-6_f32,
            "v4/v5e #3 ({a},{b}) got={got} og={og}"
        );
    }
    let v4_w8_og = [
        -0.996_960_04_f32,
        2.009_821_4_f32,
        6.611_028_f32,
        25.534_046_f32,
    ];
    for (&x, &og) in [0.1_f32, 0.5, 1.2, 2.5].iter().zip(v4_w8_og.iter()) {
        let got = ((eval_exp_with_profile_f32(v4_eup, x) + eval_expm1_with_profile_f32(v4_eup, x))
            + eval_log_with_profile_f32(v4_eup, x))
            + eval_log1p_with_profile_f32(v4_eup, x);
        assert!(
            (got - og).abs() <= 5.0e-6_f32,
            "v4/v5e #8 x={x} got={got} og={og}"
        );
    }
    // `#57` d/dz tanh(z^2) across all 4 silicon test points [0.2, 0.7, 1.1, 1.8] (`<= 1.0e-6`)
    let v4_w57_og = [
        0.399_360_66_f32,
        1.111_151_5_f32,
        0.659_893_63_f32,
        0.022_122_672_f32,
    ];
    for (&z, &og) in [0.2_f32, 0.7, 1.1, 1.8].iter().zip(v4_w57_og.iter()) {
        let th_z2 = eval_tanh_with_profile_f32(v4_eup, z * z);
        let grad_tanh = (2.0_f32 * z) * (1.0_f32 - th_z2 * th_z2);
        assert!(
            (grad_tanh - og).abs() <= 1.0e-6_f32,
            "v4/v5e #57 z={z} grad_tanh={grad_tanh} og={og}"
        );
    }
    let ulp1 = UlpErrorBound(1);
    for k in -32_i32..=32_i32 {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let (x, y, at_ref, hy_exact, th_ref) = {
            let xv = (k as f32) * 0.0625_f32;
            let yv = 1.0_f32 - 0.5_f32 * xv;
            (
                xv,
                yv,
                f64::from(yv).atan2(f64::from(xv)) as f32,
                f64::from(xv).hypot(f64::from(yv)) as f32,
                f64::from(xv).tanh() as f32,
            )
        };
        let at_got = eval_atan2_with_profile_f32(v4_eup, y, x);
        assert!(ulp_distance_f32(at_got, at_ref) <= ulp1.as_u32());
        let hy_got = eval_hypot_with_profile_f32(v4_eup, x, y);
        assert!(ulp_distance_f32(hy_got, hy_exact) <= ulp1.as_u32());
        let th_v4 = eval_tanh_with_profile_f32(v4_eup, x);
        let tanh_lite = eval_tanh_with_profile_f32(VpuTranscendentalProfile::V5E_HARDWARE_EUP, x);
        let tanh_viper = eval_tanh_with_profile_f32(viper, x);
        assert_eq!(ulp_distance_f32(th_v4, tanh_lite), 0);
        assert!((tanh_viper - th_ref).abs() <= 5.0e-6_f32);
        assert!((th_v4 - th_ref).abs() <= 5.0e-5_f32);
        let si_v4 = eval_silu_with_profile_f32(v4_eup, x);
        let si_v5p = eval_silu_with_profile_f32(viper, x);
        let si_ref = eval_silu_with_profile_f32(VpuTranscendentalProfile::Ieee754Full, x);
        assert!((si_v5p - si_ref).abs() <= 5.0e-6_f32);
        assert!((si_v4 - si_ref).abs() <= 1.5e-5_f32);
        let ge_v4 = eval_gelu_with_profile_f32(v4_eup, x);
        let ge_v5p = eval_gelu_with_profile_f32(viper, x);
        let ge_ref = eval_gelu_with_profile_f32(VpuTranscendentalProfile::Ieee754Full, x);
        assert!((ge_v5p - ge_ref).abs() <= 5.0e-6_f32);
        assert!((ge_v4 - ge_ref).abs() <= 4.5e-5_f32);
    }

    // 4. Phase 5 §8.2: Sub-`1.0e-06` (`0-1 ULP`) verification across `v4`/`v5e`, `v5p`, and `v6e`!
    let v6e_eup = VpuTranscendentalProfile::V6E_HARDWARE_EUP;
    for (&x, &og) in [0.1_f32, 0.5, 1.2, 2.5].iter().zip(v4_w8_og.iter()) {
        let got = ((eval_exp_with_profile_f32(v4_eup, x) + eval_expm1_with_profile_f32(v4_eup, x))
            + eval_log_with_profile_f32(v4_eup, x))
            + eval_log1p_with_profile_f32(v4_eup, x);
        assert!(
            (got - og).abs() <= 1.0e-6_f32,
            "v4/v5e sub-1e-6 #8 x={x} got={got} og={og}"
        );
    }
    for (&x, &og) in [0.1_f32, 0.5, 1.2, 2.5].iter().zip(v5p_w8_og.iter()) {
        let got = ((eval_exp_with_profile_f32(viper, x) + eval_expm1_with_profile_f32(viper, x))
            + eval_log_with_profile_f32(viper, x))
            + eval_log1p_with_profile_f32(viper, x);
        assert!(
            (got - og).abs() <= 1.0e-6_f32,
            "v5p sub-1e-6 #8 x={x} got={got} og={og}"
        );
    }
    // `v6e` `#8` (`x = 2.5` -> `0x41cc45b7`, `<= 1.0e-6`) & `#67` (`tanh` saturation `<= 1.0e-6`)
    let trillium_exp_log_golden = [
        f32::from_bits(0xbf7f_3703),
        f32::from_bits(0x4000_9fea),
        f32::from_bits(0x40d3_8d6b),
        f32::from_bits(0x41cc_45b7),
    ];
    for (&x, &og) in [0.1_f32, 0.5, 1.2, 2.5]
        .iter()
        .zip(trillium_exp_log_golden.iter())
    {
        let got = ((eval_exp_with_profile_f32(v6e_eup, x)
            + eval_expm1_with_profile_f32(v6e_eup, x))
            + eval_log_with_profile_f32(v6e_eup, x))
            + eval_log1p_with_profile_f32(v6e_eup, x);
        assert!(
            (got - og).abs() <= 1.0e-6_f32,
            "v6e sub-1e-6 #8 x={x} got={got} og={og}"
        );
    }
    assert_eq!(eval_tanh_with_profile_f32(v6e_eup, 8.0), 1.0);
    assert_eq!(eval_tanh_with_profile_f32(v6e_eup, -8.0), -1.0);
    assert!(eval_tanh_with_profile_f32(v6e_eup, 6.0) > 0.999_9_f32);
    assert!((eval_logistic_with_profile_f32(v6e_eup, 0.0) - 0.5_f32).abs() <= 1.0e-6_f32);

    // `eval_sqrt_with_profile_f32` & `eval_hypot_with_profile_f32` all edge branches + `#77` sub-1e-6
    for prof in [
        VpuTranscendentalProfile::Ieee754Full,
        v4_eup,
        viper,
        v6e_eup,
    ] {
        assert!(eval_sqrt_with_profile_f32(prof, f32::NAN).is_nan());
        assert!(eval_sqrt_with_profile_f32(prof, -1.0).is_nan());
        assert_eq!(eval_sqrt_with_profile_f32(prof, 0.0), 0.0);
        assert_eq!(
            eval_sqrt_with_profile_f32(prof, f32::INFINITY),
            f32::INFINITY
        );
        assert_eq!(eval_sqrt_with_profile_f32(prof, 4.0), 2.0);
        assert!((eval_sqrt_with_profile_f32(prof, 2.5) - 2.5_f32.sqrt()).abs() <= 1.0e-6_f32);
        assert!(eval_sqrt_with_profile_f32(prof, f32::from_bits(1)) > 0.0);

        assert_eq!(
            eval_hypot_with_profile_f32(prof, f32::INFINITY, 1.0),
            f32::INFINITY
        );
        assert_eq!(
            eval_hypot_with_profile_f32(prof, 1.0, f32::NEG_INFINITY),
            f32::INFINITY
        );
        assert!(eval_hypot_with_profile_f32(prof, f32::NAN, 1.0).is_nan());
        assert!(eval_hypot_with_profile_f32(prof, 1.0, f32::NAN).is_nan());
        assert_eq!(eval_hypot_with_profile_f32(prof, 0.0, 0.0), 0.0);
        assert_eq!(eval_hypot_with_profile_f32(prof, 3.0, 4.0), 5.0);
    }
    let r_3_15 = 3.0_f32 / 15.0_f32;
    let z_3_15 = 1.0_f32 + r_3_15 * r_3_15;
    let r_8_15 = 8.0_f32 / 15.0_f32;
    let z_8_15 = 1.0_f32 + r_8_15 * r_8_15;
    assert!(
        (15.0_f32 * eval_sqrt_with_profile_f32(v4_eup, z_3_15) - f32::from_bits(0x4174_c0c2)).abs()
            <= 1.0e-6_f32
    );
    assert!(
        (15.0_f32 * eval_sqrt_with_profile_f32(v6e_eup, z_3_15) - f32::from_bits(0x4174_c0c2))
            .abs()
            <= 1.0e-6_f32
    );
    assert!(
        (15.0_f32 * eval_sqrt_with_profile_f32(viper, z_8_15) - f32::from_bits(0x4188_0001)).abs()
            <= 1.0e-6_f32
    );
    assert_eq!(
        eval_sqrt_with_profile_f32(v4_eup, 234.0_f32).to_bits(),
        0x4174_c0c2
    );
    assert_eq!(
        eval_sqrt_with_profile_f32(v6e_eup, 250.0_f32).to_bits(),
        0x417c_fb73
    );
    assert_eq!(
        eval_sqrt_with_profile_f32(viper, 234.0_f32).to_bits(),
        0x4174_c0c0
    );
    assert_eq!(
        eval_sqrt_with_profile_f32(viper, 289.0_f32).to_bits(),
        0x4188_0001
    );
    assert_eq!(
        (-1.341_635_5_f32 + eval_sqrt_with_profile_f32(v4_eup, 174.0_f32)).to_bits(),
        0x413d_969b
    );
    assert_eq!(
        (-1.341_635_5_f32 + eval_sqrt_with_profile_f32(viper, 174.0_f32)).to_bits(),
        0x413d_969d
    );
    assert_eq!(
        (-1.341_635_5_f32 + eval_sqrt_with_profile_f32(v6e_eup, 174.0_f32)).to_bits(),
        0x413d_969d
    );
    Ok(())
}
