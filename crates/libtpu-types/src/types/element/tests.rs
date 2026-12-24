//! Unit tests for `ElementType` scalar codecs, sub-byte bit-packing, and `Ironwood` MX block scaling.

#[allow(clippy::wildcard_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_element_type_codecs() {
    for raw in 0..=28 {
        let et = ElementType::from_raw(raw);
        assert!(et.is_ok());
        if let Ok(t) = et {
            assert_eq!(t.as_raw(), raw);
            let _ = t.bit_size();
            let _ = t.byte_size();
            assert_ne!(t.to_string(), "");
            assert_ne!(format!("{t:?}"), "");
        }
    }
    assert!(ElementType::from_raw(99).is_err());
    assert_eq!(ElementType::try_from(11_i32).ok(), Some(ElementType::F32));
    assert_eq!(i32::from(ElementType::Bf16), 13);

    assert_eq!(ElementType::f16_bits_to_f32(0), 0.0);
    assert!(ElementType::f16_bits_to_f32(0x7c00).is_infinite());
    assert_eq!(ElementType::f32_to_f16_bits(0.0), 0);
    assert_eq!(ElementType::f32_to_f16_bits(100_000.0), 0x7c00);
    let f16_one = ElementType::f32_to_f16_bits(1.5);
    assert!((ElementType::f16_bits_to_f32(f16_one) - 1.5).abs() < 1e-3);
    let bf16_two = ElementType::f32_to_bf16_bits(2.5);
    assert!((ElementType::bf16_bits_to_f32(bf16_two) - 2.5).abs() < 1e-2);
    let f8e4m3_val = ElementType::f32_to_f8e4m3_bits(1.5);
    assert!((ElementType::f8e4m3_bits_to_f32(f8e4m3_val) - 1.5).abs() < 1e-1);
    let f8e5m2_val = ElementType::f32_to_f8e5m2_bits(2.0);
    assert!((ElementType::f8e5m2_bits_to_f32(f8e5m2_val) - 2.0).abs() < 1e-1);

    let c_vals = [
        num_complex::Complex64::new(1.5, -2.5),
        num_complex::Complex64::new(3.25, 4.75),
    ];
    let c_packed = ElementType::pack_complex64_slice(&c_vals);
    let c_unpacked = ElementType::unpack_to_complex64_vec(&c_packed);
    assert_eq!(c_unpacked, c_vals);

    for et in [
        ElementType::Pred,
        ElementType::S8,
        ElementType::U8,
        ElementType::S16,
        ElementType::U16,
        ElementType::F16,
        ElementType::Bf16,
        ElementType::S32,
        ElementType::U32,
        ElementType::F32,
        ElementType::C64,
        ElementType::S64,
        ElementType::U64,
        ElementType::F64,
        ElementType::C128,
        ElementType::F8E4M3Fn,
        ElementType::F8E4M3B11Fnuz,
        ElementType::F8E4M3Fnuz,
        ElementType::F8E5M2,
        ElementType::F8E5M2Fnuz,
        ElementType::S4,
        ElementType::U4,
        ElementType::S2,
        ElementType::U2,
        ElementType::F4E2M1Fn,
    ] {
        let packed = et.pack_from_f64_slice(&[0.0, 2.0, 3.0, 4.0]);
        let unpacked = et.unpack_to_f64_vec(&packed);
        assert_eq!(unpacked.len(), 4);
        assert_eq!(unpacked.first().copied(), Some(0.0));
        if matches!(
            et,
            ElementType::S8
                | ElementType::U8
                | ElementType::S16
                | ElementType::U16
                | ElementType::S32
                | ElementType::U32
                | ElementType::S64
                | ElementType::U64
                | ElementType::F16
                | ElementType::Bf16
                | ElementType::F32
                | ElementType::F64
                | ElementType::C64
                | ElementType::C128
                | ElementType::S4
                | ElementType::U4
        ) {
            assert_eq!(unpacked, vec![0.0, 2.0, 3.0, 4.0]);
        }
    }

    for signed_et in [
        ElementType::S4,
        ElementType::S8,
        ElementType::S16,
        ElementType::S32,
        ElementType::S64,
        ElementType::F16,
        ElementType::Bf16,
        ElementType::F32,
        ElementType::F64,
    ] {
        let neg_packed = signed_et.pack_from_f64_slice(&[-2.0, -1.0, 0.0, 1.0]);
        let neg_unpacked = signed_et.unpack_to_f64_vec(&neg_packed);
        assert_eq!(neg_unpacked, vec![-2.0, -1.0, 0.0, 1.0]);
    }

    let f16_nan = F16Scalar::from_f32(f32::NAN);
    assert!(ElementType::f16_bits_to_f32(f16_nan.to_bits()).is_nan());
    let bf16_inf = Bf16Scalar::from_f32(f32::INFINITY);
    assert!(ElementType::bf16_bits_to_f32(bf16_inf.to_bits()).is_infinite());

    assert!(ElementType::S64.is_integer());
    assert!(!ElementType::S64.is_unsigned_integer());
    assert!(ElementType::U64.is_integer());
    assert!(ElementType::U64.is_unsigned_integer());
    assert!(!ElementType::F32.is_integer());
    assert!(!ElementType::F32.is_unsigned_integer());

    // Verify exact 64-bit integer round-trip above 2^53 where f64 loses precision
    let large_s64 = [
        0x7FFF_FFFF_FFFF_FFFE_i64,
        0x7FFF_FFFF_FFFF_FFFF_i64,
        -0x7FFF_FFFF_FFFF_FFFD_i64,
        0x0020_0000_0000_0001_i64,
    ];
    let packed_s64 = ElementType::S64.pack_from_i64_slice(&large_s64);
    assert_eq!(ElementType::S64.unpack_to_i64_vec(&packed_s64), large_s64);

    let unsigned_samples = [0x7FFF_FFFF_FFFF_FFFF_i64, -1_i64];
    let unsigned_bytes = ElementType::U64.pack_from_i64_slice(&unsigned_samples);
    assert_eq!(
        ElementType::U64.unpack_to_i64_vec(&unsigned_bytes),
        unsigned_samples
    );

    for int_et in [
        ElementType::Pred,
        ElementType::U2,
        ElementType::S2,
        ElementType::U4,
        ElementType::S4,
        ElementType::U8,
        ElementType::S8,
        ElementType::U16,
        ElementType::S16,
        ElementType::U32,
        ElementType::S32,
        ElementType::F32,
    ] {
        let b = int_et.pack_from_i64_slice(&[0, 1, 2, 1]);
        let u = int_et.unpack_to_i64_vec(&b);
        assert_eq!(u.len(), 4);
        assert_eq!(u.first().copied(), Some(0));
        assert_eq!(u.get(1).copied(), Some(1));
    }

    let unsigned_vals = [
        i128::from(u64::MAX),
        i128::from(u64::MAX - 1),
        0x0020_0000_0000_0003_i128,
    ];
    let unsigned_packed = ElementType::U64.pack_from_i128_slice(&unsigned_vals);
    assert_eq!(
        ElementType::U64.unpack_to_i128_vec(&unsigned_packed),
        unsigned_vals
    );

    let signed_vals = [
        i128::from(i64::MIN + 1),
        i128::from(i64::MAX),
        -0x0020_0000_0000_0005_i128,
    ];
    let signed_packed = ElementType::S64.pack_from_i128_slice(&signed_vals);
    assert_eq!(
        ElementType::S64.unpack_to_i128_vec(&signed_packed),
        signed_vals
    );

    let complex_pairs = [(1.25, -2.5), (3.5, 4.0)];
    for cet in [ElementType::C64, ElementType::C128] {
        let cb = cet.pack_from_complex_slice(&complex_pairs);
        assert_eq!(cet.unpack_to_complex_vec(&cb), complex_pairs);
    }
    let real_b = ElementType::F64.pack_from_complex_slice(&complex_pairs);
    assert_eq!(
        ElementType::F64.unpack_to_complex_vec(&real_b),
        vec![(1.25, 0.0), (3.5, 0.0)]
    );

    // FP4 E2M1FN exact table & rounding thresholds + NaN/negative
    assert_eq!(ElementType::f32_to_f4e2m1fn_bits(f32::NAN), 0x07);
    for (sample, expected_val) in [
        (0.0_f32, 0.0_f32),
        (0.5, 0.5),
        (1.0, 1.0),
        (1.5, 1.5),
        (2.0, 2.0),
        (3.0, 3.0),
        (4.0, 4.0),
        (6.0, 6.0),
        (99.0, 6.0),
        (-1.5, -1.5),
    ] {
        let b = ElementType::f32_to_f4e2m1fn_bits(sample);
        assert_eq!(ElementType::f4e2m1fn_bits_to_f32(b), expected_val);
    }

    // FP8 E8M0FNU exact powers of two & NaN/Inf/zero
    assert!(ElementType::f8e8m0fnu_bits_to_f32(0xFF).is_nan());
    assert_eq!(ElementType::f32_to_f8e8m0fnu_bits(f32::NAN), 0xFF);
    assert_eq!(ElementType::f32_to_f8e8m0fnu_bits(-1.0), 0xFF);
    assert_eq!(ElementType::f32_to_f8e8m0fnu_bits(0.0), 0);
    assert_eq!(ElementType::f32_to_f8e8m0fnu_bits(f32::INFINITY), 254);
    let e8m0_four = ElementType::f32_to_f8e8m0fnu_bits(4.0);
    assert_eq!(ElementType::f8e8m0fnu_bits_to_f32(e8m0_four), 4.0);
    let e8m0_vec = ElementType::F8E8M0Fnu.pack_from_f64_slice(&[1.0, 2.0, 4.0, 8.0]);
    assert_eq!(
        ElementType::F8E8M0Fnu.unpack_to_f64_vec(&e8m0_vec),
        vec![1.0, 2.0, 4.0, 8.0]
    );

    // FP8 *FNUZ (NaN = 0x80, zero = 0x00, subnormal, normal, overflow, Inf)
    for (enc_fn, dec_fn) in [
        (
            ElementType::f32_to_f8e4m3fnuz_bits as fn(f32) -> u8,
            ElementType::f8e4m3fnuz_bits_to_f32 as fn(u8) -> f32,
        ),
        (
            ElementType::f32_to_f8e4m3b11fnuz_bits,
            ElementType::f8e4m3b11fnuz_bits_to_f32,
        ),
        (
            ElementType::f32_to_f8e5m2fnuz_bits,
            ElementType::f8e5m2fnuz_bits_to_f32,
        ),
    ] {
        assert_eq!(enc_fn(f32::NAN), 0x80);
        assert!(dec_fn(0x80).is_nan());
        assert_eq!(enc_fn(0.0), 0x00);
        assert_eq!(dec_fn(0x00), 0.0);
        assert_eq!(enc_fn(1e-30), 0x00);
        let inf_code = enc_fn(f32::INFINITY);
        assert!(dec_fn(inf_code) > 0.0);
        let neg_inf_code = enc_fn(f32::NEG_INFINITY);
        assert!(dec_fn(neg_inf_code) < 0.0);
        let huge_code = enc_fn(1e20);
        assert_eq!(huge_code, inf_code);
        let one_code = enc_fn(1.5);
        assert!((dec_fn(one_code) - 1.5).abs() < 0.25);
    }
    // Subnormal FNUZ branch (both sub == 0 and sub > 0)
    let sub_b = ElementType::f32_to_f8e4m3fnuz_bits(0.002);
    assert!(ElementType::f8e4m3fnuz_bits_to_f32(sub_b) > 0.0);
    // Tiny subnormal rounding down to 0 inside `min_subnormal * 0.5 <= a < min_normal` if sub==0, or direct decode
    assert!(ElementType::f8e4m3fnuz_bits_to_f32(0x01) > 0.0);

    // Stochastic rounding (NaN/Inf preservation + finite dithering across all types)
    assert!(
        ElementType::bf16_bits_to_f32(ElementType::f32_to_bf16_stochastic(f32::NAN, 0xFFFF))
            .is_nan()
    );
    assert!(
        ElementType::f16_bits_to_f32(ElementType::f32_to_f16_stochastic(f32::NAN, 0xFFFF)).is_nan()
    );
    assert_eq!(ElementType::f32_to_f16_stochastic(0.0, 0x1234), 0);
    for st_et in [
        ElementType::Bf16,
        ElementType::F16,
        ElementType::F8E4M3Fn,
        ElementType::F8E4M3Fnuz,
        ElementType::F8E5M2,
        ElementType::F4E2M1Fn,
        ElementType::F32,
        ElementType::Invalid,
    ] {
        let sp = st_et.pack_from_f64_slice_stochastic(&[1.125, -2.25, 0.0], 42);
        let su = st_et.unpack_to_f64_vec(&sp);
        assert_eq!(su.len(), 3);
    }

    // Sub-byte dense packing & unpacking (2-bit 4/byte, 4-bit 2/byte, and byte-aligned fallback)
    let s2_vals = [-2.0, -1.0, 0.0, 1.0, -1.0];
    let s2_dense = ElementType::S2.pack_subbyte_dense(&s2_vals);
    assert_eq!(s2_dense.len(), 2);
    assert_eq!(ElementType::S2.unpack_subbyte_dense(&s2_dense, 5), s2_vals);

    let u2_vals = [0.0, 1.0, 2.0, 3.0];
    let u2_dense = ElementType::U2.pack_subbyte_dense(&u2_vals);
    assert_eq!(u2_dense.len(), 1);
    assert_eq!(ElementType::U2.unpack_subbyte_dense(&u2_dense, 4), u2_vals);

    let s4_vals = [-8.0, -1.0, 0.0, 7.0, 3.0];
    let s4_dense = ElementType::S4.pack_subbyte_dense(&s4_vals);
    assert_eq!(s4_dense.len(), 3);
    assert_eq!(ElementType::S4.unpack_subbyte_dense(&s4_dense, 5), s4_vals);

    let fp4_vals = [0.0, 0.5, -1.5, 6.0];
    let fp4_dense = ElementType::F4E2M1Fn.pack_subbyte_dense(&fp4_vals);
    assert_eq!(fp4_dense.len(), 2);
    assert_eq!(
        ElementType::F4E2M1Fn.unpack_subbyte_dense(&fp4_dense, 4),
        fp4_vals
    );

    let float32_packed = ElementType::F32.pack_subbyte_dense(&[1.0, 2.0]);
    assert_eq!(
        ElementType::F32.unpack_subbyte_dense(&float32_packed, 2),
        vec![1.0, 2.0]
    );

    assert_eq!(ElementType::Bf16.to_xla_primitive_type(), 16);
    assert_eq!(ElementType::Tuple.to_xla_primitive_type(), 13);
    assert_eq!(ElementType::Token.to_xla_primitive_type(), 17);
    for raw_code in 0..=28 {
        if let Ok(et) = ElementType::from_raw(raw_code) {
            let xla_pt = et.to_xla_primitive_type();
            assert_eq!(xla_pt == 0, et == ElementType::Invalid);
        }
    }

    assert_eq!(E8m0BlockExponent::ONE.to_f32_scale(), 1.0_f32);
    assert!(E8m0BlockExponent::NAN.to_f32_scale().is_nan());
    assert_eq!(E8m0BlockExponent::from_block_max_abs(0.0, 6.0).as_u8(), 0);
    assert_eq!(
        E8m0BlockExponent::from_block_max_abs(f32::NAN, 6.0),
        E8m0BlockExponent::NAN
    );
    assert_eq!(
        E8m0BlockExponent::from_block_max_abs(6.0, 0.0),
        E8m0BlockExponent::NAN
    );
    assert_eq!(
        E8m0BlockExponent::from_block_max_abs(6.0, 6.0),
        E8m0BlockExponent::ONE
    );
    let up_exp = E8m0BlockExponent::from_block_max_abs(9.0, 6.0);
    assert_eq!(up_exp.to_f32_scale(), 2.0_f32);
    let tiny_exp = E8m0BlockExponent::from_block_max_abs(1.0e-40_f32, 6.0);
    assert_eq!(tiny_exp.as_u8(), 0);
    assert_eq!(u8::from(E8m0BlockExponent::from(127_u8)), 127);
    assert_ne!(up_exp.to_string(), "");

    let fp4_pair = Fp4E2m1PairByte::from_f32_pair(1.5_f32, -3.0_f32);
    assert_eq!(fp4_pair.to_f32_pair(), (1.5_f32, -3.0_f32));
    assert_eq!(
        u8::from(Fp4E2m1PairByte::from(fp4_pair.as_u8())),
        fp4_pair.as_u8()
    );
    assert_ne!(fp4_pair.to_string(), "");

    assert_eq!(MxScalingBlockSize::default().as_usize(), 32);
    assert_eq!(
        MxScalingBlockSize::from_block_len(32),
        Ok(MxScalingBlockSize::Block32OcpMxV1)
    );
    assert_eq!(
        MxScalingBlockSize::from_block_len(64),
        Ok(MxScalingBlockSize::Block64IronwoodWide)
    );
    assert!(MxScalingBlockSize::from_block_len(16).is_err());
    assert_ne!(MxScalingBlockSize::Block64IronwoodWide.to_string(), "");

    // Phase 5 §8.1: `IronwoodMxBlockScalePort` (`Block32OcpMxV1` & `Block64IronwoodWide` across
    // `F4E2M1Fn`, `F8E4M3Fn`, `F8E5M2`, non-finite NaN scale, and validation error branches)
    let scaler = DefaultIronwoodMxBlockScaler;
    for bsz in [
        MxScalingBlockSize::Block32OcpMxV1,
        MxScalingBlockSize::Block64IronwoodWide,
    ] {
        let n = bsz.as_usize();
        let mut sample = Vec::with_capacity(n);
        for i in 0..n {
            sample.push(if (i & 1) == 0 { 1.5_f32 } else { -3.0_f32 });
        }
        for dt in [
            ElementType::F4E2M1Fn,
            ElementType::F8E4M3Fn,
            ElementType::F8E5M2,
        ] {
            let q = scaler
                .quantize_f32_to_mx_blocks(&sample, dt, bsz)
                .ok()
                .unwrap_or_else(|| QuantizedMxTensorSlab {
                    element_type: dt,
                    block_size: bsz,
                    element_count: 0,
                    packed_elements: Vec::new(),
                    block_exponents: Vec::new(),
                });
            assert_eq!(q.block_exponents.len(), 1);
            let dq = scaler
                .dequantize_mx_blocks_to_f32(&q.packed_elements, &q.block_exponents, dt, bsz)
                .unwrap_or_default();
            assert_eq!(dq, sample);
        }
    }
    let mut nan_blk = vec![1.0_f32; 32];
    if let Some(first_slot) = nan_blk.first_mut() {
        *first_slot = f32::NAN;
    }
    let nan_q = scaler.quantize_f32_to_mx_blocks(
        &nan_blk,
        ElementType::F4E2M1Fn,
        MxScalingBlockSize::Block32OcpMxV1,
    );
    assert!(nan_q.is_ok_and(|q| q.block_exponents == vec![E8m0BlockExponent::NAN]));
    assert!(
        scaler
            .quantize_f32_to_mx_blocks(
                &[1.0_f32; 32],
                ElementType::F32,
                MxScalingBlockSize::Block32OcpMxV1,
            )
            .is_err()
    );
    assert!(
        scaler
            .quantize_f32_to_mx_blocks(
                &[],
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
            )
            .is_err()
    );
    assert!(
        scaler
            .quantize_f32_to_mx_blocks(
                &[1.0_f32; 17],
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
            )
            .is_err()
    );
    assert!(
        scaler
            .dequantize_mx_blocks_to_f32(
                &[],
                &[],
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
            )
            .is_err()
    );
    assert!(
        scaler
            .dequantize_mx_blocks_to_f32(
                &[0_u8; 7],
                &[E8m0BlockExponent::ONE],
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
            )
            .is_err()
    );
    assert!(
        scaler
            .dequantize_mx_blocks_to_f32(
                &[0_u8; 32],
                &[E8m0BlockExponent::ONE],
                ElementType::F32,
                MxScalingBlockSize::Block32OcpMxV1,
            )
            .is_err()
    );
    assert_eq!(
        E8m0BlockExponent::from_block_max_abs(f32::INFINITY, 6.0),
        E8m0BlockExponent::NAN
    );
    assert!(
        scaler
            .verify_ironwood_silicon_parity(
                "ironwood_fp4_dot",
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
                &[1.0_f32, 2.0],
                &[1.0_f32, 2.0],
                1.0e-6,
            )
            .is_ok_and(|d| d == 0.0)
    );
    assert!(matches!(
        scaler.verify_ironwood_silicon_parity(
            "ironwood_fp4_dot",
            ElementType::F32,
            MxScalingBlockSize::Block32OcpMxV1,
            &[1.0_f32],
            &[1.0_f32],
            1.0e-6,
        ),
        Err(LibTpuError::IronwoodMxBlockScaleError(_))
    ));
    assert!(matches!(
        scaler.verify_ironwood_silicon_parity(
            "ironwood_fp4_dot",
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            &[1.0_f32],
            &[1.0_f32, 2.0],
            1.0e-6,
        ),
        Err(LibTpuError::IronwoodHardwareSiliconParityError(_))
    ));
    assert!(
        scaler
            .verify_ironwood_silicon_parity(
                "ironwood_fp4_dot",
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
                &[1.0_f32, 2.0],
                &[1.25_f32, 2.0],
                0.5,
            )
            .is_ok_and(|d| (d - 0.25).abs() < 1.0e-6)
    );
    assert!(matches!(
        scaler.verify_ironwood_silicon_parity(
            "ironwood_mxfp8_dot",
            ElementType::F8E4M3Fn,
            MxScalingBlockSize::Block64IronwoodWide,
            &[1.0_f32, f32::NAN],
            &[1.0_f32, 2.0],
            1.0e-6,
        ),
        Err(LibTpuError::IronwoodHardwareSiliconParityError(_))
    ));

    // Phase 5 §8.1: Stochastic Rounding (`SR`), `SparseCore V3` sort/dedup descriptor, and `0x0076` CSR trap validation
    let sr_mode = IronwoodStochasticRoundingMode::StochasticThreeFry32 { seed: 0x1234_5678 };
    assert_eq!(
        IronwoodStochasticRoundingMode::RoundNearestEven.apply_scaled_dither(1.25, 0, 0.25),
        1.25
    );
    assert_eq!(sr_mode.apply_scaled_dither(0.0, 0, 0.25), 0.0);
    assert!(sr_mode.apply_scaled_dither(f32::NAN, 1, 0.25).is_nan());
    assert!(
        (sr_mode.apply_scaled_dither(1.25, 2, 0.25) - 1.25).abs() <= 0.125,
        "SR dither must stay bounded within half quantum"
    );
    let rne_q = scaler
        .quantize_f32_to_mx_blocks_with_rounding(
            &[0.5_f32; 32],
            ElementType::F4E2M1Fn,
            MxScalingBlockSize::Block32OcpMxV1,
            IronwoodStochasticRoundingMode::RoundNearestEven,
        )
        .map(|q| q.element_count);
    assert_eq!(rne_q.ok(), Some(32));
    for dt in [
        ElementType::F4E2M1Fn,
        ElementType::F8E4M3Fn,
        ElementType::F8E5M2,
    ] {
        let sr_q = scaler.quantize_f32_to_mx_blocks_with_rounding(
            &[1.125_f32; 32],
            dt,
            MxScalingBlockSize::Block32OcpMxV1,
            sr_mode,
        );
        assert!(sr_q.is_ok());
    }
    let mut nonfinite_blk = [1.0_f32; 32];
    if let Some(first) = nonfinite_blk.first_mut() {
        *first = f32::INFINITY;
    }
    assert!(
        scaler
            .quantize_f32_to_mx_blocks_with_rounding(
                &nonfinite_blk,
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
                sr_mode,
            )
            .is_ok()
    );
    assert!(
        scaler
            .quantize_f32_to_mx_blocks_with_rounding(
                &[],
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
                sr_mode,
            )
            .is_err()
    );
    assert!(
        scaler
            .quantize_f32_to_mx_blocks_with_rounding(
                &[1.0_f32; 15],
                ElementType::F4E2M1Fn,
                MxScalingBlockSize::Block32OcpMxV1,
                sr_mode,
            )
            .is_err()
    );
    assert!(
        scaler
            .quantize_f32_to_mx_blocks_with_rounding(
                &[1.0_f32; 32],
                ElementType::F32,
                MxScalingBlockSize::Block32OcpMxV1,
                sr_mode,
            )
            .is_err()
    );

    assert!(validate_ironwood_silicon_csr_status(0, 0x0076, "f4e2m1fn", 32, 0x0001).is_ok());
    assert!(matches!(
        validate_ironwood_silicon_csr_status(0, 0x006F, "f4e2m1fn", 32, 0x0001),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_silicon_csr_status(0, 0x0076, "f4e2m1fn", 32, 0x0000),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));
    assert!(matches!(
        validate_ironwood_silicon_csr_status(0, 0x0076, "f4e2m1fn", 32, 0xDEAD_0001),
        Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
    ));

    let valid_sc_v3 = IronwoodSparseCoreV3SortDedupDescriptor {
        device_id: 0,
        pcie_device_id: 0x0076,
        active_subcores: 4,
        v3_bundle_bytes: 24,
        vocabulary_rows: 16_777_216,
        coo_input_ids: 4_096,
        gfc_iwc_status_csr: 0x0001,
    };
    assert!(valid_sc_v3.validate_for_ironwood_silicon().is_ok());
    for bad_desc in [
        IronwoodSparseCoreV3SortDedupDescriptor {
            pcie_device_id: 0x005E,
            ..valid_sc_v3
        },
        IronwoodSparseCoreV3SortDedupDescriptor {
            v3_bundle_bytes: 16,
            ..valid_sc_v3
        },
        IronwoodSparseCoreV3SortDedupDescriptor {
            active_subcores: 0,
            ..valid_sc_v3
        },
        IronwoodSparseCoreV3SortDedupDescriptor {
            active_subcores: 5,
            ..valid_sc_v3
        },
        IronwoodSparseCoreV3SortDedupDescriptor {
            vocabulary_rows: 0,
            ..valid_sc_v3
        },
        IronwoodSparseCoreV3SortDedupDescriptor {
            coo_input_ids: 0,
            ..valid_sc_v3
        },
        IronwoodSparseCoreV3SortDedupDescriptor {
            coo_input_ids: 100_000,
            ..valid_sc_v3
        },
    ] {
        assert!(matches!(
            bad_desc.validate_for_ironwood_silicon(),
            Err(LibTpuError::IronwoodPhysicalSiliconBringUpError(_))
        ));
    }
}
