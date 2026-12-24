//! `FP8`/`BF16` LUT codecs, `AMX`, `BFMMLA`, `AVX-512`, and `ScalarPortable` GEMM parity tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_fp8_and_bf16_lookup_tables_exact_parity_all_codes() {
    for code in 0_u8..=255 {
        let lut_e4m3 = decode_f8e4m3fn_lut(code);
        let ref_e4m3 = ElementType::f8e4m3_bits_to_f32(code);
        if ref_e4m3.is_nan() {
            assert!(lut_e4m3.is_nan());
        } else {
            assert_eq!(lut_e4m3.to_bits(), ref_e4m3.to_bits());
        }

        let lut_e5m2 = decode_f8e5m2_lut(code);
        let ref_e5m2 = ElementType::f8e5m2_bits_to_f32(code);
        if ref_e5m2.is_nan() {
            assert!(lut_e5m2.is_nan());
        } else {
            assert_eq!(lut_e5m2.to_bits(), ref_e5m2.to_bits());
        }
    }

    let all_259: Vec<u8> = (0_usize..259)
        .map(|i| u8::try_from(i & 0xFF).unwrap_or(0))
        .collect();
    let mut dst_e4m3 = [0.0_f32; 259];
    assert!(unpack_f8e4m3fn_slice_to_f32(&all_259, &mut dst_e4m3).is_ok());
    for (&b, &v) in all_259.iter().zip(dst_e4m3.iter()) {
        let ref_v = ElementType::f8e4m3_bits_to_f32(b);
        if ref_v.is_nan() {
            assert!(v.is_nan());
        } else {
            assert_eq!(
                v.to_bits(),
                ref_v.to_bits(),
                "F8E4M3FN mismatch at code {b:#04x}"
            );
        }
    }
    let mut short_dst = [0.0_f32; 5];
    assert!(unpack_f8e4m3fn_slice_to_f32(&[0x38_u8; 5], &mut short_dst).is_ok());
    assert!(unpack_f8e5m2_slice_to_f32(&[0x3C_u8; 5], &mut short_dst).is_ok());
    assert!(unpack_f8e4m3fn_slice_to_f32(&all_259, &mut short_dst).is_err());

    let mut dst_e5m2 = [0.0_f32; 259];
    assert!(unpack_f8e5m2_slice_to_f32(&all_259, &mut dst_e5m2).is_ok());
    for (&b, &v) in all_259.iter().zip(dst_e5m2.iter()) {
        let ref_v = ElementType::f8e5m2_bits_to_f32(b);
        if ref_v.is_nan() {
            assert!(v.is_nan());
        } else {
            assert_eq!(
                v.to_bits(),
                ref_v.to_bits(),
                "F8E5M2 mismatch at code {b:#04x}"
            );
        }
    }
    assert!(unpack_f8e5m2_slice_to_f32(&all_259, &mut short_dst).is_err());

    // BF16 <-> F32 & BF16 -> F8E4M3FN fast LUT and F32 -> F8E4M3FN fast converter
    let mut bf16_raw = Vec::new();
    let mut f32_raw = Vec::new();
    for val in [-3.5_f32, -0.125, 0.0, 0.75, 2.25, 16.0, f32::NAN] {
        let bf_bits = ElementType::f32_to_bf16_bits(val);
        bf16_raw.extend_from_slice(&bf_bits.to_le_bytes());
        f32_raw.extend_from_slice(&val.to_le_bytes());
    }
    let bf16_fast = convert_f32_bytes_to_bf16_fast(&f32_raw);
    assert_eq!(bf16_fast.len(), bf16_raw.len());
    let mut unpacked_bf16 = [0.0_f32; 7];
    assert!(unpack_bf16_bytes_to_f32(&bf16_fast, &mut unpacked_bf16).is_ok());
    assert!(
        unpacked_bf16
            .first()
            .is_some_and(|&v| (v - (-3.5)).abs() < 1e-5)
    );
    assert!(unpacked_bf16.last().is_some_and(|v| v.is_nan()));
    assert!(unpack_bf16_bytes_to_f32(&[0_u8; 3], &mut unpacked_bf16).is_err());
    let mut tiny_bf16 = [0.0_f32; 2];
    assert!(unpack_bf16_bytes_to_f32(&bf16_fast, &mut tiny_bf16).is_err());

    let fp8_from_bf16 = convert_bf16_bytes_to_f8e4m3fn_fast(bf16_raw.get(..12).unwrap_or(&[]));
    let fp8_from_f32 = convert_f32_bytes_to_f8e4m3fn_fast(f32_raw.get(..24).unwrap_or(&[]));
    assert_eq!(fp8_from_bf16, fp8_from_f32);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_microkernel_bounds_validation_and_cross_isa_parity() {
    let mut c_buf = [0.0_f32; 384];
    assert!(
        validate_microkernel_panel_bounds(
            SimdIsaLevel::ScalarPortable,
            &[0.0_f32; 3],
            &[0.0_f32; 8],
            1,
            &c_buf,
        )
        .is_err()
    );
    assert!(
        validate_microkernel_panel_bounds(
            SimdIsaLevel::ScalarPortable,
            &[0.0_f32; 4],
            &[0.0_f32; 7],
            1,
            &c_buf,
        )
        .is_err()
    );
    assert!(
        validate_microkernel_panel_bounds(
            SimdIsaLevel::ScalarPortable,
            &[0.0_f32; 4],
            &[0.0_f32; 8],
            1,
            &[0.0_f32; 16],
        )
        .is_err()
    );
    assert!(
        dispatch_packed_microkernel_checked(
            SimdIsaLevel::ScalarPortable,
            &[0.0_f32; 2],
            &[0.0_f32; 8],
            1,
            &mut c_buf,
        )
        .is_err()
    );

    let kc = 5_usize;
    for isa in [
        SimdIsaLevel::ScalarPortable,
        SimdIsaLevel::Aarch64Neon,
        SimdIsaLevel::Aarch64NeonBf16,
        SimdIsaLevel::X86Avx2Fma,
        SimdIsaLevel::X86Avx512Fma,
        SimdIsaLevel::X86Avx512Bf16,
        SimdIsaLevel::X86Avx512Fp16Fp8,
        SimdIsaLevel::X86AmxBf16,
    ] {
        let (mr, nr) = isa.microkernel_tile_mr_nr();
        let pa: Vec<f32> = (0..(kc * mr))
            .map(|i| {
                let v = u16::try_from(i % 17).unwrap_or(0);
                f32::from(v).mul_add(0.125, -1.0)
            })
            .collect();
        let pb: Vec<f32> = (0..(kc * nr))
            .map(|i| {
                let v = u16::try_from(i % 19).unwrap_or(0);
                f32::from(v).mul_add(0.25, -1.5)
            })
            .collect();
        c_buf.fill(0.25_f32);
        assert!(dispatch_packed_microkernel_checked(isa, &pa, &pb, kc, &mut c_buf).is_ok());

        let mut ref_buf = vec![0.25_f32; mr * nr];
        microkernel_generic_portable(&pa, &pb, kc, mr, nr, &mut ref_buf);
        for (&got, &exp) in c_buf.iter().zip(ref_buf.iter()) {
            assert!((got - exp).abs() <= 1e-5);
        }
    }

    // Cover `convert_f32_bytes_to_bf16_fast` small + parallel (`>= 262_144` elements), aligned + unaligned, NaN + finite
    let mut small_f32 = Vec::with_capacity(13);
    small_f32.push(0xFF_u8);
    small_f32.extend_from_slice(&f32::NAN.to_le_bytes());
    small_f32.extend_from_slice(&1.5_f32.to_le_bytes());
    small_f32.extend_from_slice(&(-2.25_f32).to_le_bytes());
    let small_unaligned_bf16 = convert_f32_bytes_to_bf16_fast(small_f32.get(1..).unwrap_or(&[]));
    assert_eq!(small_unaligned_bf16.len(), 6);
    let small_aligned_bf16 = convert_f32_bytes_to_bf16_fast(small_f32.get(4..12).unwrap_or(&[]));
    assert_eq!(small_aligned_bf16.len(), 4);

    let mut large_f32 = vec![0_u8; 262_144 * 4 + 1];
    if let Some(s0) = large_f32.get_mut(0..4) {
        s0.copy_from_slice(&f32::NAN.to_le_bytes());
    }
    if let Some(s1) = large_f32.get_mut(4..8) {
        s1.copy_from_slice(&1.75_f32.to_le_bytes());
    }
    let large_bf16 = convert_f32_bytes_to_bf16_fast(large_f32.get(..262_144 * 4).unwrap_or(&[]));
    assert_eq!(large_bf16.len(), 262_144 * 2);
    if let Some(u0) = large_f32.get_mut(1..5) {
        u0.copy_from_slice(&f32::NAN.to_le_bytes());
    }
    if let Some(u1) = large_f32.get_mut(5..9) {
        u1.copy_from_slice(&1.75_f32.to_le_bytes());
    }
    let large_unaligned_bf16 = convert_f32_bytes_to_bf16_fast(large_f32.get(1..).unwrap_or(&[]));
    assert_eq!(large_unaligned_bf16.len(), 262_144 * 2);
    let fp8_bulk = convert_bf16_bytes_to_f8e4m3fn_fast(&large_bf16);
    assert_eq!(fp8_bulk.len(), 262_144);

    let mut dst_stream = vec![0_u8; 262_176];
    let src_stream = large_bf16.get(..262_176).unwrap_or(&[]);
    stream_copy_bytes_chunk_with_isa(src_stream, &mut dst_stream, SimdIsaLevel::ScalarPortable);
    assert_eq!(dst_stream.get(..16), large_bf16.get(..16));
    dst_stream.fill(0);
    stream_copy_bytes_chunk(src_stream, &mut dst_stream);
    assert_eq!(dst_stream.get(..16), large_bf16.get(..16));
    stream_copy_bytes_chunk(&[], &mut []);

    {
        let t0 = build_shared_fp8_bf16_byte_tbl64(false, 0, false);
        let t1 = build_shared_fp8_bf16_byte_tbl64(true, 64, true);
        assert_eq!(t0.len(), 64);
        assert_eq!(t1.len(), 64);
    }

    // Verify bit-exact parity of multi-versioned SIMD Threefry `2x32` against `SimdIsaLevel::ScalarPortable`
    // across empty, odd-tail, boundary-truncated, and parallel (`>= 16_384`) streams!
    let mut empty_tf = [0_u32; 0];
    threefry2x32_planar_u32_with_isa([0, 42], 0, 0, &mut empty_tf, None);
    let mut non_empty_tf = [0_u32; 8];
    threefry2x32_planar_u32_with_isa([0, 42], 0, 4, &mut non_empty_tf, None);
    threefry2x32_planar_u32_with_isa([0, 42], 4, 8, &mut non_empty_tf, None);
    threefry2x32_planar_u32_with_isa(
        [0, 42],
        4,
        8,
        &mut non_empty_tf,
        Some(SimdIsaLevel::X86Avx2Fma),
    );
    for &(half, elems) in &[(19_usize, 37_usize), (64, 128), (10_000, 19_999)] {
        let mut simd_out = vec![0_u32; elems];
        let mut scalar_out = vec![0_u32; elems];
        threefry2x32_planar_u32_with_isa(
            [0x1234_5678, 0x9ABC_DEF0],
            half,
            elems,
            &mut simd_out,
            None,
        );
        threefry2x32_planar_u32_with_isa(
            [0x1234_5678, 0x9ABC_DEF0],
            half,
            elems,
            &mut scalar_out,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(simd_out, scalar_out);
    }
    // Short output buffer clamping (`clamped_out < output_elems`)
    let mut short_tf = [0_u32; 5];
    threefry2x32_planar_u32_with_isa([1, 2], 8, 16, &mut short_tf, None);
    let mut short_tf_ref = [0_u32; 5];
    threefry2x32_planar_u32_with_isa(
        [1, 2],
        8,
        16,
        &mut short_tf_ref,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(short_tf, short_tf_ref);

    // Exercise `bf16x2` (`12x32`) dot-product micro-kernel, `quantize_f32_slice_to_bf16_bytes_with_isa`,
    // `unpack_bf16_bytes_to_f32_with_isa`, and `unpack_fp8_to_bf16_u16_with_isa` across all ISA selectors!
    assert!(validate_bf16_pair_microkernel_bounds(&[0_u32; 4], &[0_u32; 32], 1, &c_buf).is_err());
    assert!(validate_bf16_pair_microkernel_bounds(&[0_u32; 12], &[0_u32; 16], 1, &c_buf).is_err());
    assert!(
        validate_bf16_pair_microkernel_bounds(&[0_u32; 12], &[0_u32; 32], 1, &[0.0_f32; 32])
            .is_err()
    );
    let kc_pairs = 4_u32;
    let lhs_pairs: Vec<u32> = (0..(kc_pairs * 12))
        .map(|i| {
            let lo = 0x3F80_u32 + ((i % 4) * 0x0010);
            let hi = 0x3F00_u32 + ((i % 3) * 0x0020);
            lo | (hi << 16)
        })
        .collect();
    let rhs_pairs: Vec<u32> = (0..(kc_pairs * 32))
        .map(|i| {
            let lo = 0x3F00_u32 + ((i % 5) * 0x0010);
            let hi = 0xBF00_u32 + ((i % 3) * 0x0010);
            lo | (hi << 16)
        })
        .collect();
    let kc_pairs = kc_pairs as usize;
    let mut c_bf16_scalar = [0.125_f32; 384];
    assert!(
        dispatch_packed_bf16_pair_microkernel_checked(
            SimdIsaLevel::ScalarPortable,
            &lhs_pairs,
            &rhs_pairs,
            kc_pairs,
            &mut c_bf16_scalar,
        )
        .is_ok()
    );
    for isa in [
        SimdIsaLevel::ScalarPortable,
        SimdIsaLevel::Aarch64Neon,
        SimdIsaLevel::Aarch64NeonBf16,
        SimdIsaLevel::X86Avx2Fma,
        SimdIsaLevel::X86Avx512Fma,
        SimdIsaLevel::X86Avx512Bf16,
        SimdIsaLevel::X86Avx512Fp16Fp8,
        SimdIsaLevel::X86AmxBf16,
    ] {
        let mut c_bf16_simd = [0.125_f32; 384];
        assert!(
            dispatch_packed_bf16_pair_microkernel_checked(
                isa,
                &lhs_pairs,
                &rhs_pairs,
                kc_pairs,
                &mut c_bf16_simd,
            )
            .is_ok()
        );
        for (&a, &b) in c_bf16_scalar.iter().zip(c_bf16_simd.iter()) {
            assert!((a - b).abs() <= 1e-4);
        }

        let mut acc_blk = [9.0_f32; 384];
        assert!(
            accumulate_bf16_pair_block_12x32_checked(
                isa,
                &lhs_pairs,
                &rhs_pairs,
                kc_pairs,
                true,
                &mut acc_blk,
            )
            .is_ok()
        );
        assert!(
            accumulate_bf16_pair_block_12x32_checked(
                isa,
                &lhs_pairs,
                &rhs_pairs,
                kc_pairs,
                false,
                &mut acc_blk,
            )
            .is_ok()
        );
        for (&got, &sc) in acc_blk.iter().zip(c_bf16_scalar.iter()) {
            let expected = (sc - 0.125_f32) * 2.0_f32;
            assert!((got - expected).abs() <= 2e-4);
        }

        let (mr, nr) = isa.microkernel_tile_mr_nr();
        let f32_a = vec![0.5_f32; 4 * mr];
        let f32_b = vec![0.25_f32; 4 * nr];
        let mut f32_acc = [7.0_f32; 384];
        assert!(
            accumulate_f32_block_microkernel_checked(isa, &f32_a, &f32_b, 4, true, &mut f32_acc)
                .is_ok()
        );
        assert!(
            accumulate_f32_block_microkernel_checked(isa, &f32_a, &f32_b, 4, false, &mut f32_acc,)
                .is_ok()
        );
        assert!((f32_acc.first().copied().unwrap_or(0.0) - 1.0_f32).abs() <= 1e-6);
    }

    let mut test_f32: Vec<f32> = (0_i16..67)
        .map(|i| (f32::from(i) - 33.0) * 0.1375)
        .collect();
    if let Some(nan_slot) = test_f32.get_mut(3) {
        *nan_slot = f32::NAN;
    }
    let mut q_scalar = vec![0_u8; test_f32.len() * 2];
    let mut q_simd = vec![0_u8; test_f32.len() * 2];
    quantize_f32_slice_to_bf16_bytes_with_isa(
        &test_f32,
        &mut q_scalar,
        SimdIsaLevel::ScalarPortable,
    );
    for isa in [
        SimdIsaLevel::Aarch64Neon,
        SimdIsaLevel::X86Avx2Fma,
        SimdIsaLevel::X86Avx512Fp16Fp8,
    ] {
        quantize_f32_slice_to_bf16_bytes_with_isa(&test_f32, &mut q_simd, isa);
        assert_eq!(q_simd, q_scalar);
        let mut u_scalar = vec![0.0_f32; test_f32.len()];
        let mut u_simd = vec![0.0_f32; test_f32.len()];
        assert!(
            unpack_bf16_bytes_to_f32_with_isa(
                &q_scalar,
                &mut u_scalar,
                SimdIsaLevel::ScalarPortable,
            )
            .is_ok()
        );
        assert!(unpack_bf16_bytes_to_f32_with_isa(&q_simd, &mut u_simd, isa).is_ok());
        for (&x, &y) in u_scalar.iter().zip(u_simd.iter()) {
            assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
        }
    }

    let fp8_all: Vec<u8> = (0_u8..=255_u8).collect();
    for is_e5m2 in [false, true] {
        let mut bf_scalar = vec![0_u16; 256];
        let mut bf_simd = vec![0_u16; 256];
        unpack_fp8_to_bf16_u16_with_isa(
            &fp8_all,
            is_e5m2,
            &mut bf_scalar,
            SimdIsaLevel::ScalarPortable,
        );
        unpack_fp8_to_bf16_u16_with_isa(
            &fp8_all,
            is_e5m2,
            &mut bf_simd,
            SimdIsaLevel::X86Avx512Fp16Fp8,
        );
        assert_eq!(bf_scalar, bf_simd);
    }

    // Verify `AmxTileConfigPalette1`, `ScopedAmxTileSession` RAII `tilerelease`, `32x32x32` AMX-BF16
    // portable/hardware dispatch, and `ARMv8.6-A` `BFMMLA` (`2x4x2`) portable/hardware parity
    let cfg32 = AmxTileConfigPalette1::for_32x32_bf16();
    assert_eq!(cfg32.palette_id, 1);
    assert_eq!(cfg32.rows[0], 16);
    assert_eq!(cfg32.colsb[7], 64);
    let cfg12 = AmxTileConfigPalette1::for_12x32_bf16();
    assert_eq!(cfg12.rows[0], 12);
    assert_eq!(cfg12.rows[6], 16);

    assert!(AmxTileConfigPalette1::from_tile_descriptors(AmxTilePaletteId(0), &[]).is_err());
    let t0 = AmxTileRegIndex(0);
    let r8 = AmxTileRowCount(8);
    let b_unaligned = AmxTileRowBytes(62);
    let b_aligned = AmxTileRowBytes(64);
    assert!(
            AmxTileConfigPalette1::from_tile_descriptors(
                AmxTilePaletteId(1),
                &[(t0, r8, b_unaligned)],
            )
            .is_err()
        );
    let custom_cfg =
        AmxTileConfigPalette1::from_tile_descriptors(AmxTilePaletteId(1), &[(t0, r8, b_aligned)]);
    assert!(custom_cfg.is_ok());

    let release_cnt = AtomicU64::new(0);
    let a_top = [0x3F80_3F00_u32; 256];
    let a_bot = [0x4000_3F80_u32; 256];
    let b_left = [0x3F00_3F00_u32; 256];
    let b_right = [0x3F80_3E80_u32; 256];
    let mut c32_ref = [0.25_f32; 1024];
    let mut c32_amx = [0.25_f32; 1024];
    dispatch_amx_bf16_32x32_tile_checked(
        SimdIsaLevel::ScalarPortable,
        &a_top,
        &a_bot,
        &b_left,
        &b_right,
        &mut c32_ref,
        Some(&release_cnt),
    );
    dispatch_amx_bf16_32x32_tile_checked(
        SimdIsaLevel::X86AmxBf16,
        &a_top,
        &a_bot,
        &b_left,
        &b_right,
        &mut c32_amx,
        Some(&release_cnt),
    );
    assert_eq!(release_cnt.load(Ordering::Relaxed), 2);
    assert_eq!(c32_ref, c32_amx);

    let ma = [
        0x4000_3F80_u32,
        0x4080_4040_u32,
        0x40C0_40A0_u32,
        0x4100_40E0_u32,
    ];
    let mb = [
        0x4120_3F80_u32,
        0x42C8_41A0_u32,
        0x41A0_4000_u32,
        0x4348_4220_u32,
    ];
    let mut mmla_ref = [0.5_f32; 4];
    let mut mmla_hw = [0.5_f32; 4];
    let mut mmla_no_feat = [0.5_f32; 4];
    dispatch_bfmmla_2x4x2_tile(SimdIsaLevel::ScalarPortable, &ma, &mb, &mut mmla_ref);
    dispatch_bfmmla_2x4x2_tile(SimdIsaLevel::Aarch64NeonBf16, &ma, &mb, &mut mmla_hw);
    // SAFETY: `feat_bf16_available == false` forces the safe portable fallback on all hosts.
    unsafe {
        dispatch_bfmmla_2x4x2_tile_with_feat(
            SimdIsaLevel::Aarch64NeonBf16,
            false,
            &ma,
            &mb,
            &mut mmla_no_feat,
        );
    }
    assert_eq!(mmla_ref, mmla_hw);
    assert_eq!(mmla_ref, mmla_no_feat);

    let lhs_p12 = [0x3F80_3F00_u32; 24];
    let rhs_p32 = [0x3F00_3F80_u32; 64];
    let mut c_pair_ref = [0.0_f32; 384];
    let mut c_pair_no_feat = [0.0_f32; 384];
    assert!(
        dispatch_packed_bf16_pair_microkernel_checked(
            SimdIsaLevel::ScalarPortable,
            &lhs_p12,
            &rhs_p32,
            2,
            &mut c_pair_ref,
        )
        .is_ok()
    );
    // SAFETY: `feat_bf16_available == false` dispatches baseline `NEON` (mandatory on `aarch64`) or portable twin.
    let no_feat_res = unsafe {
        dispatch_bf16_pair_microkernel_mode_with_feat(
            SimdIsaLevel::Aarch64NeonBf16,
            false,
            &lhs_p12,
            &rhs_p32,
            2,
            MicrokernelAccumMode::DirectAccum,
            &mut c_pair_no_feat,
        )
    };
    assert!(no_feat_res.is_ok());
    assert_eq!(c_pair_ref, c_pair_no_feat);

    let (prctl_rc, prctl_mask, prctl_errno) = invoke_os_amx_xtiledata_arch_prctl();
    assert!(prctl_rc <= 0 && (prctl_errno >= 0 || prctl_mask == 0));

    let _ = detect_aarch64_feat_bf16();
    let shared_copy = SHARED_FP8_BF16_BYTE_TABLES;
    assert_eq!(shared_copy, SHARED_FP8_BF16_BYTE_TABLES);
    assert_ne!(format!("{shared_copy:?}"), "");
    assert!(
        !ScopedAmxTileSession::enter(&cfg32, None).is_hardware_tile_loaded()
            || cfg!(target_arch = "x86_64")
    );

    // Phase 1 §4.2: Verify outer-session `accumulate_amx_bf16_32x32_kstream_in_session`
    let outer_session = ScopedAmxTileSession::enter(&cfg32, Some(&release_cnt));
    let mut lhs_kstream = Vec::with_capacity(1024);
    lhs_kstream.extend_from_slice(&a_top);
    lhs_kstream.extend_from_slice(&a_bot);
    lhs_kstream.extend_from_slice(&a_top);
    lhs_kstream.extend_from_slice(&a_bot);
    let mut rhs_kstream = Vec::with_capacity(1024);
    rhs_kstream.extend_from_slice(&b_left);
    rhs_kstream.extend_from_slice(&b_right);
    rhs_kstream.extend_from_slice(&b_left);
    rhs_kstream.extend_from_slice(&b_right);
    let mut c32_stream_ref = [9.0_f32; 1024];
    let mut c32_stream_hw = [9.0_f32; 1024];
    assert!(
        accumulate_amx_bf16_32x32_kstream_in_session(
            &outer_session,
            SimdIsaLevel::ScalarPortable,
            lhs_kstream.get(..100).unwrap_or(&[]),
            &rhs_kstream,
            2,
            true,
            &mut c32_stream_ref,
        )
        .is_err()
    );
    assert!(
        accumulate_amx_bf16_32x32_kstream_in_session(
            &outer_session,
            SimdIsaLevel::ScalarPortable,
            &lhs_kstream,
            rhs_kstream.get(..100).unwrap_or(&[]),
            2,
            true,
            &mut c32_stream_ref,
        )
        .is_err()
    );
    assert!(
        accumulate_amx_bf16_32x32_kstream_in_session(
            &outer_session,
            SimdIsaLevel::ScalarPortable,
            &lhs_kstream,
            &rhs_kstream,
            2,
            true,
            &mut c32_stream_ref,
        )
        .is_ok()
    );
    assert!(
        accumulate_amx_bf16_32x32_kstream_in_session(
            &outer_session,
            SimdIsaLevel::X86AmxBf16,
            &lhs_kstream,
            &rhs_kstream,
            2,
            true,
            &mut c32_stream_hw,
        )
        .is_ok()
    );
    assert_eq!(c32_stream_ref, c32_stream_hw);
    assert!(
        accumulate_amx_bf16_32x32_kstream_in_session(
            &outer_session,
            SimdIsaLevel::X86AmxBf16,
            &lhs_kstream,
            &rhs_kstream,
            1,
            false,
            &mut c32_stream_hw,
        )
        .is_ok()
    );
    drop(outer_session);
    assert_eq!(release_cnt.load(Ordering::Relaxed), 3);

    // Phase 1 §4.3: Verify zero-spill `8x16` (`Tile8x16ZeroSpill`) and `4x16` (`Tile4x16SkinnyM`) `BFMMLA`
    let lhs_q: Vec<u32> = (0..32_u32)
        .map(|i| (0x3F80_u32 + (i % 4) * 0x10) | ((0x3F00_u32 + (i % 3) * 0x20) << 16))
        .collect();
    let rhs_q: Vec<u32> = (0..64_u32)
        .map(|i| (0x3F00_u32 + (i % 5) * 0x10) | ((0xBF00_u32 + (i % 3) * 0x10) << 16))
        .collect();
    let mut c_8x16_tmp = [0.0_f32; 128];
    assert!(
        accumulate_bfmmla_block_8x16_checked(
            SimdIsaLevel::Aarch64NeonBf16,
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            lhs_q.get(..8).unwrap_or(&[]),
            &rhs_q,
            2,
            true,
            &mut c_8x16_tmp,
        )
        .is_err()
    );
    assert!(
        accumulate_bfmmla_block_8x16_checked(
            SimdIsaLevel::Aarch64NeonBf16,
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            &lhs_q,
            rhs_q.get(..16).unwrap_or(&[]),
            2,
            true,
            &mut c_8x16_tmp,
        )
        .is_err()
    );
    for shape in [
        BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
        BfmmlaRegisterQuadShape::Tile4x16SkinnyM,
    ] {
        let mut c_ref = [0.25_f32; 128];
        let mut c_hw = [0.25_f32; 128];
        let mut c_nofeat = [0.25_f32; 128];
        assert!(
            dispatch_bfmmla_8x16_tile_checked(
                SimdIsaLevel::ScalarPortable,
                shape,
                &lhs_q,
                &rhs_q,
                2,
                &mut c_ref,
            )
            .is_ok()
        );
        assert!(
            dispatch_bfmmla_8x16_tile_checked(
                SimdIsaLevel::Aarch64NeonBf16,
                shape,
                &lhs_q,
                &rhs_q,
                2,
                &mut c_hw,
            )
            .is_ok()
        );
        // SAFETY: `feat_bf16_available == false` forces portable fallback on all hosts.
        let bfmmla_fallback_status = unsafe {
            dispatch_bfmmla_8x16_mode_with_feat(
                SimdIsaLevel::Aarch64NeonBf16,
                false,
                shape,
                &lhs_q,
                &rhs_q,
                2,
                MicrokernelAccumMode::DirectAccum,
                &mut c_nofeat,
            )
        };
        assert!(bfmmla_fallback_status.is_ok());
        for (&a, &b) in c_ref.iter().zip(c_hw.iter()) {
            assert!((a - b).abs() <= 1e-4);
        }
        assert_eq!(c_ref, c_nofeat);

        let mut blk_ref = [5.0_f32; 128];
        let mut blk_hw = [5.0_f32; 128];
        assert!(
            accumulate_bfmmla_block_8x16_checked(
                SimdIsaLevel::ScalarPortable,
                shape,
                &lhs_q,
                &rhs_q,
                2,
                true,
                &mut blk_ref,
            )
            .is_ok()
        );
        assert!(
            accumulate_bfmmla_block_8x16_checked(
                SimdIsaLevel::Aarch64NeonBf16,
                shape,
                &lhs_q,
                &rhs_q,
                2,
                true,
                &mut blk_hw,
            )
            .is_ok()
        );
        assert!(
            accumulate_bfmmla_block_8x16_checked(
                SimdIsaLevel::ScalarPortable,
                shape,
                &lhs_q,
                &rhs_q,
                2,
                false,
                &mut blk_ref,
            )
            .is_ok()
        );
        assert!(
            accumulate_bfmmla_block_8x16_checked(
                SimdIsaLevel::Aarch64NeonBf16,
                shape,
                &lhs_q,
                &rhs_q,
                2,
                false,
                &mut blk_hw,
            )
            .is_ok()
        );
        for (&a, &b) in blk_ref.iter().zip(blk_hw.iter()) {
            assert!((a - b).abs() <= 2e-4);
        }
    }
}
