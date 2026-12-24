//! `Ironwood` `MXFP4`/`MXFP8` block-scaled SIMD dequantization and `ThreeFry2x32` parity tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_ironwood_mxfp4_and_mxfp8_block_scaled_simd_parity() {
    // 1. Exhaustive 16-nibble x representative E8M0 scale parity (`ScalarPortable` vs host SIMD)
    let packed16: [u8; 16] = std::array::from_fn(|i| {
        let lo = u8::try_from((i * 2) & 0x0F).unwrap_or(0);
        let hi = u8::try_from((i * 2 + 1) & 0x0F).unwrap_or(0);
        lo | (hi << 4)
    });
    for exp_raw in [0_u8, 1, 2, 120, 126, 127, 128, 134, 254, 255] {
        let mut ref_out = [0.0_f32; 32];
        let mut hw_out = [0.0_f32; 32];
        assert!(
            dequantize_mxfp4_blocks_with_isa(
                &packed16,
                &[exp_raw],
                crate::types::MxScalingBlockSize::Block32OcpMxV1,
                &mut ref_out,
                Some(SimdIsaLevel::ScalarPortable),
            )
            .is_ok()
        );
        assert!(
            dequantize_mxfp4_blocks_with_isa(
                &packed16,
                &[exp_raw],
                crate::types::MxScalingBlockSize::Block32OcpMxV1,
                &mut hw_out,
                None,
            )
            .is_ok()
        );
        for (&r, &h) in ref_out.iter().zip(hw_out.iter()) {
            if exp_raw == 255 {
                assert!(r.is_nan() && h.is_nan());
            } else {
                assert_eq!(r, h);
            }
        }
    }

    // 2. Block-scaled GEMM across `F4E2M1Fn`, `F8E4M3Fn`, `F8E5M2` and `32` / `64` block sizes
    for bsz in [
        crate::types::MxScalingBlockSize::Block32OcpMxV1,
        crate::types::MxScalingBlockSize::Block64IronwoodWide,
    ] {
        let k = 64_usize;
        let m = 2_usize;
        let n = 3_usize;
        let k_blks = k / bsz.as_usize();
        let lhs_fp4 = vec![0x32_u8; (m * k) / 2]; // (1.0, 1.5) pairs
        let rhs_fp4 = vec![0x22_u8; (k * n) / 2]; // (1.0, 1.0) pairs (`64 * 3 = 192`, non-multiple of 32!)
        let lhs_sc = vec![128_u8; m * k_blks]; // 2.0
        let rhs_sc = vec![127_u8; k_blks * n]; // 1.0
        let g_ref = eval_ironwood_mx_block_scaled_gemm_with_isa(
            ElementType::F4E2M1Fn,
            &lhs_fp4,
            &lhs_sc,
            ElementType::F4E2M1Fn,
            &rhs_fp4,
            &rhs_sc,
            false,
            bsz,
            m,
            k,
            n,
            Some(SimdIsaLevel::ScalarPortable),
        )
        .unwrap_or_default();
        let g_hw = eval_ironwood_mx_block_scaled_gemm_with_isa(
            ElementType::F4E2M1Fn,
            &lhs_fp4,
            &lhs_sc,
            ElementType::F4E2M1Fn,
            &rhs_fp4,
            &rhs_sc,
            true,
            bsz,
            m,
            k,
            n,
            None,
        )
        .unwrap_or_default();
        assert_eq!(g_ref, g_hw);
        // Each row sums 32 * (1.0 * 2.0) + 32 * (1.5 * 2.0) = 64 + 96 = 160.0!
        assert!(g_hw.iter().all(|&v| (v - 160.0_f32).abs() < 1.0e-5));
    }

    let lhs_e4 = vec![float8::F8E4M3::from_f32(1.5).to_bits(); 2 * 32];
    let rhs_e5 = vec![float8::F8E5M2::from_f32(2.0).to_bits(); 32 * 4];
    let g_fp8 = eval_ironwood_mx_block_scaled_gemm_with_isa(
        ElementType::F8E4M3Fn,
        &lhs_e4,
        &[127, 128],
        ElementType::F8E5M2,
        &rhs_e5,
        &[127; 4],
        false,
        crate::types::MxScalingBlockSize::Block32OcpMxV1,
        2,
        32,
        4,
        None,
    )
    .unwrap_or_default();
    assert_eq!(g_fp8.first().copied(), Some(96.0_f32));
    assert_eq!(g_fp8.get(4).copied(), Some(192.0_f32));

    // Error branches
    let mut bad_buf = [0.0_f32; 16];
    assert!(
        dequantize_mxfp4_blocks_with_isa(
            &[0_u8; 8],
            &[127],
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            &mut bad_buf,
            None,
        )
        .is_err()
    );
    assert!(
        eval_ironwood_mx_block_scaled_gemm_with_isa(
            ElementType::F4E2M1Fn,
            &[],
            &[],
            ElementType::F4E2M1Fn,
            &[],
            &[],
            false,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            2,
            16,
            2,
            None,
        )
        .is_err()
    );
    assert!(
        eval_ironwood_mx_block_scaled_gemm_with_isa(
            ElementType::F32,
            &[0_u8; 128],
            &[127],
            ElementType::F8E4M3Fn,
            &[0_u8; 32],
            &[127],
            false,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            1,
            32,
            1,
            None,
        )
        .is_err()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_lemire_fastmod_and_threefry_randint_exact_parity() {
    for span in [3_u32, 7, 10, 97, 100, 100_003, 0x7FFF_FFFE] {
        let recip = (u64::MAX / u64::from(span)).wrapping_add(1);
        for sample in [0_u32, 1, 2, span - 1, span, span + 1, 0x1234_5678, u32::MAX] {
            assert_eq!(lemire_fastmod_u32(sample, recip, span), sample % span);
        }
    }
    // Large `span = 100_003` (`span^2 > u32::MAX` exercises the 64-bit `sum > u32::MAX` branch!),
    // power-of-two `span = 16`, prime `span = 10`, and degenerate `maxval <= minval`!
    for (min_v, max_v, elems, hl) in [
        (5_i32, 5_i32, 19_usize, 10_usize),
        (-8, 8, 33, 17),
        (-5, 5, 65, 33),
        (0, 100_003, 129, 65),
        (-50, 50, 16_384, 8_192),
    ] {
        let mut ref_out = vec![0_i32; elems];
        let mut hw_out = vec![0_i32; elems];
        threefry2x32_randint_i32_with_isa(
            [0x11, 0x22],
            [0x33, 0x44],
            hl,
            elems,
            min_v,
            max_v,
            &mut ref_out,
            Some(SimdIsaLevel::ScalarPortable),
        );
        threefry2x32_randint_i32_with_isa(
            [0x11, 0x22],
            [0x33, 0x44],
            hl,
            elems,
            min_v,
            max_v,
            &mut hw_out,
            None,
        );
        assert_eq!(ref_out, hw_out);
    }
    let mut empty_out: [i32; 0] = [];
    threefry2x32_randint_i32_with_isa([1, 2], [3, 4], 0, 0, 0, 10, &mut empty_out, None);
    // Exercise `partitionable_xor = true` (`jax_threefry_partitionable`) across SIMD, scalar, short clamping, and parallel paths!
    let mut short_px = [0_u32; 5];
    threefry2x32_stream_u32_with_isa([1, 2], 16, 16, &mut short_px, None, true);
    // SAFETY: Verify planar range wrapper directly on a valid 8-word buffer.
    unsafe {
        let mut pr = [0_u32; 8];
        threefry2x32_planar_range_with_isa(
            [1, 2],
            0,
            4,
            4,
            8,
            8,
            pr.as_mut_ptr(),
            SimdIsaLevel::ScalarPortable,
        );
    }
    for elems in [33_usize, 16_384] {
        let mut px_hw = vec![0_u32; elems];
        let mut px_ref = vec![0_u32; elems];
        threefry2x32_stream_u32_with_isa([5, 9], elems, elems, &mut px_hw, None, true);
        threefry2x32_stream_u32_with_isa(
            [5, 9],
            elems,
            elems,
            &mut px_ref,
            Some(SimdIsaLevel::ScalarPortable),
            true,
        );
        assert_eq!(px_hw, px_ref);

        let mut ri_hw = vec![0_i32; elems];
        let mut ri_ref = vec![0_i32; elems];
        threefry2x32_randint_i32_mode_with_isa(
            [0x11, 0x22],
            [0x33, 0x44],
            elems,
            elems,
            -25,
            75,
            &mut ri_hw,
            None,
            true,
        );
        threefry2x32_randint_i32_mode_with_isa(
            [0x11, 0x22],
            [0x33, 0x44],
            elems,
            elems,
            -25,
            75,
            &mut ri_ref,
            Some(SimdIsaLevel::ScalarPortable),
            true,
        );
        assert_eq!(ri_hw, ri_ref);
    }
}

/// Covers short-panel portable `BFMMLA` guards, `bf16` pair bounds propagation, wide-span Lemire `u64` fallback,
///
/// and multi-tile clamped `randint` `len0 == 0` / `lane_total == 0` guards.
#[test]
fn test_simd_microkernel_short_panels_and_wide_clamped_randint_branches() {
    let mut c_bfmmla = [1.0_f32; 128];
    microkernel_bfmmla_8x16_portable(
        BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
        &[0_u32; 4],
        &[],
        1,
        &mut c_bfmmla,
    );
    assert_eq!(
        c_bfmmla.first().copied().unwrap_or(0.0_f32).to_bits(),
        1.0_f32.to_bits()
    );

    let mut c_pair = [0.0_f32; 384];
    assert!(
        dispatch_packed_bf16_pair_microkernel_checked(
            SimdIsaLevel::ScalarPortable,
            &[],
            &[],
            1,
            &mut c_pair,
        )
        .is_err()
    );

    let wide_span = 100_000_u32;
    let wide_recip = (u64::MAX / u64::from(wide_span)).wrapping_add(1);
    let wide_reduced =
        reduce_dual_randint_lemire_i32(99_999, 99_999, -10, wide_span, 96_729, wide_recip);
    assert!((-10..99_990).contains(&wide_reduced));

    let mut zero_lane_out = [7_i32; 4];
    threefry2x32_randint_i32_with_isa([1, 2], [3, 4], 0, 4, 0, 10, &mut zero_lane_out, None);
    assert_eq!(zero_lane_out, [7, 7, 7, 7]);

    let mut clamped_neon = [0_i32; 100];
    let mut clamped_ref = [0_i32; 100];
    threefry2x32_randint_i32_with_isa(
        [5, 6],
        [7, 8],
        400,
        100,
        -5,
        25,
        &mut clamped_neon,
        Some(SimdIsaLevel::Aarch64Neon),
    );
    threefry2x32_randint_i32_with_isa(
        [5, 6],
        [7, 8],
        400,
        100,
        -5,
        25,
        &mut clamped_ref,
        Some(SimdIsaLevel::ScalarPortable),
    );
    assert_eq!(clamped_neon, clamped_ref);
}

/// Covers all `Ironwood` `MXFP4` and `FP8` block-scale validation and payload mismatch branches.
#[test]
#[allow(clippy::too_many_lines)]
fn test_ironwood_mx_dequantize_and_block_scaled_gemm_error_branches() {
    let b32 = crate::types::MxScalingBlockSize::Block32OcpMxV1;
    assert!(dequantize_mxfp4_blocks_with_isa(&[], &[], b32, &mut [], None).is_err());
    let mut out32 = [0.0_f32; 32];
    assert!(
        dequantize_mxfp4_blocks_with_isa(&[0_u8; 8], &[127_u8; 1], b32, &mut out32, None).is_err()
    );
    assert!(
        dequantize_mxfp4_blocks_with_isa(&[0_u8; 16], &[127_u8; 2], b32, &mut out32, None).is_err()
    );

    let p16 = [0_u8; 16];
    let s1 = [127_u8; 1];
    let p4 = [0_u8; 4];
    let empty: &[u8] = &[];
    let f4 = ElementType::F4E2M1Fn;
    for (ld, lb, ls, rd, rb, rs, m, k, n) in [
        (
            f4,
            empty,
            empty,
            f4,
            p16.as_slice(),
            s1.as_slice(),
            0_usize,
            32,
            1,
        ),
        (
            f4,
            p16.as_slice(),
            s1.as_slice(),
            f4,
            empty,
            empty,
            1,
            32,
            0,
        ),
        (
            f4,
            p16.as_slice(),
            s1.as_slice(),
            f4,
            p16.as_slice(),
            s1.as_slice(),
            1,
            48,
            1,
        ),
        (
            f4,
            p16.as_slice(),
            empty,
            f4,
            p16.as_slice(),
            s1.as_slice(),
            1,
            32,
            1,
        ),
        (
            f4,
            p16.as_slice(),
            s1.as_slice(),
            f4,
            p16.as_slice(),
            empty,
            1,
            32,
            1,
        ),
        (
            f4,
            p4.as_slice(),
            s1.as_slice(),
            f4,
            p16.as_slice(),
            s1.as_slice(),
            1,
            32,
            1,
        ),
        (
            ElementType::F8E4M3Fn,
            p4.as_slice(),
            s1.as_slice(),
            f4,
            p16.as_slice(),
            s1.as_slice(),
            1,
            32,
            1,
        ),
        (
            ElementType::F8E5M2,
            p4.as_slice(),
            s1.as_slice(),
            f4,
            p16.as_slice(),
            s1.as_slice(),
            1,
            32,
            1,
        ),
        (
            f4,
            p16.as_slice(),
            s1.as_slice(),
            f4,
            p4.as_slice(),
            s1.as_slice(),
            1,
            32,
            1,
        ),
    ] {
        assert!(
            eval_ironwood_mx_block_scaled_gemm_with_isa(
                ld, lb, ls, rd, rb, rs, false, b32, m, k, n, None,
            )
            .is_err()
        );
    }
    let mut c128 = [0.0_f32; 128];
    microkernel_bfmmla_8x16_portable(
        BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
        &[0_u32; 16],
        &[0_u32; 4],
        1,
        &mut c128,
    );

    // Phase 1 & 2 new kernels: `64x32` AMX-BF16 pc_chain, `16x32` Zen 4 AVX-512_BF16 pc_chain,
    // `8x16` BFMMLA pc_chain, and `non_temporal_bar2_stream_copy` across `ScalarPortable` + detected ISA.
    let cfg32 = AmxTileConfigPalette1::for_32x32_bf16();
    let sess64 = ScopedAmxTileSession::enter(&cfg32, None);
    let one_pair = 0x3F80_3F80_u32; // `(1.0_bf16, 1.0_bf16)`
    let a0_pc = vec![one_pair; 2 * 512];
    let a1_pc = vec![0x4000_4000_u32; 2 * 512]; // `(2.0_bf16, 2.0_bf16)`
    let b_pc = vec![one_pair; 2 * 512];
    let mut c0_ref = [0.0_f32; 1024];
    let mut c1_ref = [0.0_f32; 1024];
    accumulate_amx_bf16_64x32_pc_chain_in_session(
        &sess64,
        SimdIsaLevel::ScalarPortable,
        &a0_pc,
        &a1_pc,
        &b_pc,
        512,
        512,
        0,
        2,
        64,
        32,
        &mut c0_ref,
        &mut c1_ref,
    );
    assert!(c0_ref.iter().all(|&v| (v - 64.0).abs() < 1e-4));
    assert!(c1_ref.iter().all(|&v| (v - 128.0).abs() < 1e-4));
    let mut c0_hw = [0.0_f32; 1024];
    let mut c1_hw = [0.0_f32; 1024];
    accumulate_amx_bf16_64x32_pc_chain_in_session(
        &sess64,
        SimdIsaLevel::X86AmxBf16,
        &a0_pc,
        &a1_pc,
        &b_pc,
        512,
        512,
        0,
        2,
        64,
        32,
        &mut c0_hw,
        &mut c1_hw,
    );
    assert_eq!(c0_hw, c0_ref);
    assert_eq!(c1_hw, c1_ref);
    // Short buffer fallback branch on `64x32`
    let mut c0_short = [0.0_f32; 1024];
    let mut c1_short = [0.0_f32; 1024];
    accumulate_amx_bf16_64x32_pc_chain_in_session(
        &sess64,
        SimdIsaLevel::X86AmxBf16,
        &[0_u32; 8],
        &a1_pc,
        &b_pc,
        512,
        512,
        0,
        1,
        32,
        32,
        &mut c0_short,
        &mut c1_short,
    );

    let a_zen = vec![one_pair; 2 * 4 * 16];
    let b_zen = vec![one_pair; 2 * 4 * 32];
    let mut c_zen_port = [0.0_f32; 512];
    assert!(
        accumulate_avx512_bf16_16x32_pc_chain(
            SimdIsaLevel::ScalarPortable,
            Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm,
            &a_zen,
            &b_zen,
            64,
            128,
            0,
            2,
            16,
            8,
            &mut c_zen_port,
        )
        .is_ok()
    );
    assert!(c_zen_port.iter().all(|&v| (v - 16.0).abs() < 1e-4));
    let mut c_zen_hw = [0.0_f32; 512];
    assert!(
        accumulate_avx512_bf16_16x32_pc_chain(
            SimdIsaLevel::X86Avx512Bf16,
            Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm,
            &a_zen,
            &b_zen,
            64,
            128,
            0,
            2,
            16,
            8,
            &mut c_zen_hw,
        )
        .is_ok()
    );
    assert_eq!(c_zen_hw, c_zen_port);
    let mut c_zen_skinny = [0.0_f32; 512];
    assert!(
        accumulate_avx512_bf16_16x32_pc_chain(
            SimdIsaLevel::X86Avx512Bf16,
            Avx512Bf16Zen4TileShape::Tile8x32SkinnyM,
            &a_zen,
            &b_zen,
            64,
            128,
            0,
            2,
            16,
            8,
            &mut c_zen_skinny,
        )
        .is_ok()
    );
    assert!(
        c_zen_skinny
            .iter()
            .take(256)
            .all(|&v| (v - 16.0).abs() < 1e-4)
    );
    assert!(c_zen_skinny.iter().skip(256).all(|&v| v == 0.0));
    assert!(
        accumulate_avx512_bf16_16x32_pc_chain(
            SimdIsaLevel::ScalarPortable,
            Avx512Bf16Zen4TileShape::Tile8x32SkinnyM,
            &[0_u32; 4],
            &b_zen,
            64,
            128,
            0,
            1,
            8,
            8,
            &mut c_zen_skinny,
        )
        .is_err()
    );
    assert!(
        accumulate_avx512_bf16_16x32_pc_chain(
            SimdIsaLevel::ScalarPortable,
            Avx512Bf16Zen4TileShape::Tile8x32SkinnyM,
            &a_zen,
            &[0_u32; 4],
            64,
            128,
            0,
            1,
            8,
            8,
            &mut c_zen_skinny,
        )
        .is_err()
    );

    // `accumulate_bfmmla_8x16_pc_chain`: `kc_quads = 3` (`k = 24, kc_step = 12, num_pc = 2`) exercises both
    // the `while kq + 1 < kc_quads` double-buffered pair AND the `kq < kc_quads` odd tail!
    let a_bfm = vec![one_pair; 2 * 3 * 16];
    let b_bfm = vec![one_pair; 2 * 3 * 32];
    let mut c_bfm_port = [0.0_f32; 128];
    accumulate_bfmmla_8x16_pc_chain(
        SimdIsaLevel::ScalarPortable,
        BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
        &a_bfm,
        &b_bfm,
        48,
        96,
        0,
        2,
        24,
        12,
        &mut c_bfm_port,
    );
    assert!(c_bfm_port.iter().all(|&v| (v - 24.0).abs() < 1e-4));
    let mut c_bfm_hw = [0.0_f32; 128];
    accumulate_bfmmla_8x16_pc_chain(
        SimdIsaLevel::detect_host(),
        BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
        &a_bfm,
        &b_bfm,
        48,
        96,
        0,
        2,
        24,
        12,
        &mut c_bfm_hw,
    );
    assert_eq!(c_bfm_hw, c_bfm_port);
    // Short buffer fallback + skinny `Tile4x16SkinnyM` branch
    let mut c_bfm_skinny = [0.0_f32; 128];
    accumulate_bfmmla_8x16_pc_chain(
        SimdIsaLevel::detect_host(),
        BfmmlaRegisterQuadShape::Tile4x16SkinnyM,
        &a_bfm,
        &b_bfm,
        48,
        96,
        0,
        2,
        24,
        12,
        &mut c_bfm_skinny,
    );
    assert!(
        c_bfm_skinny
            .iter()
            .take(64)
            .all(|&v| (v - 24.0).abs() < 1e-4)
    );
    let mut c_bfm_short = [0.0_f32; 128];
    accumulate_bfmmla_8x16_pc_chain(
        SimdIsaLevel::detect_host(),
        BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
        &[0_u32; 4],
        &b_bfm,
        48,
        96,
        0,
        1,
        12,
        12,
        &mut c_bfm_short,
    );

    // `non_temporal_bar2_stream_copy` aligned (140 B = 2x64 + 12 tail), unaligned, temporal, portable, and error
    {
        /// 64-byte-aligned 256-byte test buffer for BAR2 non-temporal streaming store tests.
        #[repr(align(64))]
        struct Aligned256([u8; 256]);

        let src_nt: Vec<u8> = (0_u8..140).collect();
        let mut dst_nt = Aligned256([0_u8; 256]);
        assert!(
            non_temporal_bar2_stream_copy(
                &src_nt,
                &mut dst_nt.0[..16],
                Bar2WriteCombineMode::NonTemporalSimdStream64B,
                SimdIsaLevel::detect_host(),
            )
            .is_err()
        );
        assert_eq!(
            non_temporal_bar2_stream_copy(
                &src_nt,
                &mut dst_nt.0,
                Bar2WriteCombineMode::NonTemporalSimdStream64B,
                SimdIsaLevel::detect_host(),
            ),
            Ok(140)
        );
        assert_eq!(&dst_nt.0[..140], src_nt.as_slice());
        // Unaligned destination (`+1`) fallback branch
        let mut dst_unaligned = Aligned256([0_u8; 256]);
        assert_eq!(
            non_temporal_bar2_stream_copy(
                &src_nt,
                &mut dst_unaligned.0[1..],
                Bar2WriteCombineMode::NonTemporalSimdStream64B,
                SimdIsaLevel::detect_host(),
            ),
            Ok(140)
        );
        assert_eq!(&dst_unaligned.0[1..141], src_nt.as_slice());
        // Exact multiple of 64 (128 B, `rem_off == len` branch) + TemporalCached + ScalarPortable
        let mut dst_128 = Aligned256([0_u8; 256]);
        let src_128 = src_nt.get(..128).unwrap_or(&[]);
        assert_eq!(
            non_temporal_bar2_stream_copy(
                src_128,
                &mut dst_128.0,
                Bar2WriteCombineMode::NonTemporalSimdStream64B,
                SimdIsaLevel::detect_host(),
            ),
            Ok(128)
        );
        assert_eq!(&dst_128.0[..128], src_128);
        assert_eq!(
            non_temporal_bar2_stream_copy(
                &src_nt,
                &mut dst_128.0,
                Bar2WriteCombineMode::TemporalCached,
                SimdIsaLevel::ScalarPortable,
            ),
            Ok(140)
        );
        assert_eq!(
            non_temporal_bar2_stream_copy(
                &src_nt,
                &mut dst_128.0,
                Bar2WriteCombineMode::NonTemporalSimdStream64B,
                SimdIsaLevel::ScalarPortable,
            ),
            Ok(140)
        );
        let mut short_tile = [0.0_f32; 128];
        accumulate_bfmmla_8x16_pc_chain(
            SimdIsaLevel::detect_host(),
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            &[0_u32; 32],
            &[],
            16,
            32,
            0,
            1,
            4,
            4,
            &mut short_tile,
        );
    }
}
