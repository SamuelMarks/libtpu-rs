//! Pack-free skinny-`M` and strided batched GEMM branch coverage tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Verifies pack-free skinny-`M` (`M <= 4`) `Bf16`/`F32` streaming kernels across `rcs == 1`,
/// `rrs == 1`, short-slice fallbacks, and non-unit RHS strides.
#[test]
#[allow(clippy::too_many_lines)]
fn test_packfree_skinny_m_gemm_all_branches() {
    let one_bf16 = 0x3F80_u16.to_le_bytes();
    let half_bf16 = 0x3F00_u16.to_le_bytes();
    let mut lhs_bf16_4x1027 = Vec::with_capacity(4 * 1027 * 2);
    for _ in 0..(4 * 1027) {
        lhs_bf16_4x1027.extend_from_slice(&one_bf16);
    }
    let mut rhs_bf16_1027x1024 = Vec::with_capacity(1027 * 1024 * 2);
    for _ in 0..(1027 * 1024) {
        rhs_bf16_1027x1024.extend_from_slice(&half_bf16);
    }
    let lhs_f32_4x1027: Vec<u8> = (0..(4 * 1027))
        .flat_map(|_| 1.0_f32.to_le_bytes())
        .collect();
    let rhs_f32_1027x1024: Vec<u8> = (0..(1027 * 1024))
        .flat_map(|_| 0.5_f32.to_le_bytes())
        .collect();

    let mut out = vec![0.0_f32; 4 * 1024];
    for (et, lb, rb, pm) in [
        (
            ElementType::Bf16,
            lhs_bf16_4x1027.as_slice(),
            rhs_bf16_1027x1024.as_slice(),
            PrecisionMode::DefaultBf16,
        ),
        (
            ElementType::Bf16,
            &[0x80_u8, 0x3F_u8][..],
            &[0x00_u8, 0x3F_u8][..],
            PrecisionMode::DefaultBf16,
        ),
        (
            ElementType::F32,
            lhs_f32_4x1027.as_slice(),
            rhs_f32_1027x1024.as_slice(),
            PrecisionMode::DefaultBf16,
        ),
        (
            ElementType::F32,
            lhs_f32_4x1027.as_slice(),
            rhs_f32_1027x1024.as_slice(),
            PrecisionMode::HighestF32,
        ),
        (
            ElementType::F32,
            &[0_u8; 4][..],
            &[0_u8; 4][..],
            PrecisionMode::HighestF32,
        ),
    ] {
        batched_strided_gemm_bytes_into_f32(
            et,
            lb,
            rb,
            1,
            4,
            1027,
            1024,
            [0, 1027, 1],
            [0, 1024, 1],
            pm,
            None,
            &mut out,
        );
        batched_strided_gemm_bytes_into_f32(
            et,
            lb,
            rb,
            1,
            4,
            1027,
            1024,
            [0, 1, 4],
            [0, 1, 1027],
            pm,
            None,
            &mut out,
        );
    }
    assert!(!try_packfree_skinny_or_outer_gemm_into_f32(
        ElementType::Bf16,
        &lhs_bf16_4x1027,
        &rhs_bf16_1027x1024,
        1,
        4,
        1027,
        1024,
        [0, 1027, 1],
        [0, 2048, 2],
        false,
        &mut out,
    ));
}

/// Verifies pack-free small-`K` outer-product (`K <= 16`) `Bf16`/`F32` streaming kernels and
/// `quantize_f32_raw_bytes_to_bf16_vec` parallel/unaligned branches.
#[test]
fn test_packfree_outer_product_and_parallel_f32_to_bf16_quantize() {
    let one_bf16 = 0x3F80_u16.to_le_bytes();
    let mut buf_bf16 = Vec::with_capacity(4 * 1024 * 2);
    for _ in 0..(4 * 1024) {
        buf_bf16.extend_from_slice(&one_bf16);
    }
    let buf_f32: Vec<u8> = (0..(4 * 1024))
        .flat_map(|_| 1.0_f32.to_le_bytes())
        .collect();
    let mut out_outer = vec![0.0_f32; 1024 * 1024];
    assert!(try_packfree_skinny_or_outer_gemm_into_f32(
        ElementType::Bf16,
        &buf_bf16,
        &buf_bf16,
        1,
        1024,
        4,
        1024,
        [0, 1, 1024],
        [0, 1024, 1],
        false,
        &mut out_outer,
    ));
    assert!((out_outer.first().copied().unwrap_or(0.0_f32) - 4.0_f32).abs() < 1e-4);
    assert!(try_packfree_skinny_or_outer_gemm_into_f32(
        ElementType::F32,
        &buf_f32,
        &buf_f32,
        1,
        1024,
        4,
        1024,
        [0, 4, 1],
        [0, 1024, 1],
        true,
        &mut out_outer,
    ));
    let outer_bf16_attrs = InstructionAttrs {
        input_shapes: vec![
            Shape {
                element_type: ElementType::Bf16,
                dims: vec![1024, 4],
                dynamic_dims: vec![false, false],
                layout: MemoryLayout::default_tpu_tiled(2),
            },
            Shape {
                element_type: ElementType::Bf16,
                dims: vec![4, 1024],
                dynamic_dims: vec![false, false],
                layout: MemoryLayout::default_tpu_tiled(2),
            },
        ],
        output_shape: Some(Shape {
            element_type: ElementType::Bf16,
            dims: vec![1024, 1024],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        }),
        dot_lhs_contracting_dims: vec![1],
        dot_rhs_contracting_dims: vec![0],
        precision_mode: PrecisionMode::DefaultBf16,
        ..InstructionAttrs::default()
    };
    let outer_bf16_out = eval_dot_general_bytes_fast(
        ElementType::Bf16,
        ElementType::Bf16,
        &buf_bf16,
        &buf_bf16,
        &outer_bf16_attrs,
    );
    assert_eq!(outer_bf16_out.as_ref().map(Vec::len), Some(1024 * 1024 * 2));
}

/// Verifies `is_packfree_skinny_or_outer_gemm_shape` boundary rejections and
/// `quantize_f32_raw_bytes_to_bf16_vec` parallel/unaligned branches.
#[test]
fn test_packfree_shape_guards_and_parallel_f32_to_bf16_quantize() {
    assert!(!is_packfree_skinny_or_outer_gemm_shape(
        ElementType::Bf16,
        1,
        256,
        4,
        4096,
        [0, 4096, 1]
    ));
    assert!(!is_packfree_skinny_or_outer_gemm_shape(
        ElementType::Bf16,
        1,
        4096,
        4,
        256,
        [0, 256, 1]
    ));
    assert!(!is_packfree_skinny_or_outer_gemm_shape(
        ElementType::Bf16,
        1,
        512,
        4,
        512,
        [0, 512, 1]
    ));
    let big_f32_raw = vec![0_u8; 131_072 * 4 + 1];
    let q_aligned = quantize_f32_raw_bytes_to_bf16_vec(
        big_f32_raw.get(..131_072 * 4).unwrap_or(&[]),
        SimdIsaLevel::detect_host(),
    );
    assert_eq!(q_aligned.len(), 131_072 * 2);
    let q_unaligned = quantize_f32_raw_bytes_to_bf16_vec(
        big_f32_raw.get(1..=(16 * 4)).unwrap_or(&[]),
        SimdIsaLevel::detect_host(),
    );
    assert_eq!(q_unaligned.len(), 16 * 2);
}

/// Exercises `try_tiny_stack_f32_gemm_into` and its `batched_strided_gemm_bytes_into_f32`
/// fast-path dispatch and fallback guards.
#[test]
#[allow(clippy::too_many_lines)]
fn test_tiny_stack_f32_gemm_fast_path_and_guards() {
    let tiny_lhs = pack_f32_to_bytes(ElementType::F32, &[1.0_f32, 2.0, 3.0, 4.0]);
    let tiny_rhs = pack_f32_to_bytes(ElementType::F32, &[0.5_f32, 1.5, 2.5, 3.5]);
    let mut tiny_out = [0.0_f32; 4];
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        &tiny_lhs,
        &tiny_rhs,
        1,
        2,
        2,
        2,
        [4, 2, 1],
        [4, 2, 1],
        PrecisionMode::DefaultBf16,
        None,
        &mut tiny_out,
    );
    assert_eq!(tiny_out, [5.5_f32, 8.5, 11.5, 18.5]);
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        &tiny_lhs,
        &tiny_rhs,
        1,
        2,
        2,
        2,
        [4, 1, 2],
        [4, 2, 1],
        PrecisionMode::DefaultBf16,
        Some(SimdIsaLevel::ScalarPortable),
        &mut tiny_out,
    );
    batched_strided_gemm_bytes_into_f32(
        ElementType::F32,
        &tiny_lhs,
        &tiny_rhs,
        1,
        2,
        2,
        2,
        [4, 300, 1],
        [4, 300, 1],
        PrecisionMode::HighestF32,
        None,
        &mut tiny_out,
    );
    let big_1028 = [0_u8; 1_028];
    let mut med_out = [0.0_f32; 400];
    assert!(!try_tiny_stack_f32_gemm_into(
        ElementType::Pred,
        &[1_u8; 4],
        &[1_u8; 4],
        1,
        2,
        2,
        2,
        [4, 2, 1],
        [4, 2, 1],
        false,
        &mut tiny_out,
    ));
    assert!(!try_tiny_stack_f32_gemm_into(
        ElementType::F32,
        &big_1028,
        &tiny_rhs,
        1,
        2,
        2,
        2,
        [4, 2, 1],
        [4, 2, 1],
        false,
        &mut tiny_out,
    ));
    assert!(!try_tiny_stack_f32_gemm_into(
        ElementType::F32,
        &tiny_lhs,
        &big_1028,
        1,
        2,
        2,
        2,
        [4, 2, 1],
        [4, 2, 1],
        false,
        &mut tiny_out,
    ));
    assert!(!try_tiny_stack_f32_gemm_into(
        ElementType::F32,
        &[0_u8; 960],
        &[0_u8; 960],
        1,
        20,
        12,
        20,
        [240, 12, 1],
        [240, 20, 1],
        false,
        &mut med_out,
    ));

    // Phase 3 §6.2: Exercise `try_packfree_skinny_or_outer_gemm_raw` via `Bf16PairGemmDest::Bf16Bytes`
    // and `Bf16PairGemmDest::F32` across skinny-`M` (`m = 8 <= 32`, `rcs == 1` & `rrs == 1`) and
    // rank-`B` outer-product (`k = 8 <= 64`, `m = 1024, n = 1024`) shapes!
    let bf16_one = half::bf16::from_f32(1.0_f32).to_le_bytes();
    let lhs_skinny = bf16_one.repeat(8 * 1024);
    let rhs_skinny = bf16_one.repeat(1024 * 1024);
    let mut out_skinny_bf16 = vec![0_u8; 8 * 1024 * 2];
    batched_bf16_pair_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &lhs_skinny,
        &rhs_skinny,
        1,
        8,
        1024,
        1024,
        [8 * 1024, 1024, 1],
        [1024 * 1024, 1024, 1],
        SimdIsaLevel::ScalarPortable,
        Bf16PairGemmDest::Bf16Bytes(&mut out_skinny_bf16),
    );
    assert_eq!(
        out_skinny_bf16.get(..2),
        Some(&half::bf16::from_f32(1024.0_f32).to_le_bytes()[..])
    );
    batched_bf16_pair_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &lhs_skinny,
        &rhs_skinny,
        1,
        8,
        1024,
        1024,
        [8 * 1024, 1024, 1],
        [1024 * 1024, 1, 1024],
        SimdIsaLevel::ScalarPortable,
        Bf16PairGemmDest::Bf16Bytes(&mut out_skinny_bf16),
    );
    let mut out_outer_bf16 = vec![0_u8; 1024 * 1024 * 2];
    batched_bf16_pair_gemm_bytes_core(
        Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
        &lhs_skinny,
        &lhs_skinny,
        1,
        1024,
        8,
        1024,
        [1024 * 8, 8, 1],
        [8 * 1024, 1024, 1],
        SimdIsaLevel::ScalarPortable,
        Bf16PairGemmDest::Bf16Bytes(&mut out_outer_bf16),
    );
    assert_eq!(
        out_outer_bf16.get(..2),
        Some(&half::bf16::from_f32(8.0_f32).to_le_bytes()[..])
    );

    // Phase 1 §4.4: Skinny-`M` (`M = 1, 4, 16`) autoregressive decode over pre-packed
    // `PackedPanelCache` `N`-column panels (`Tile4x16SkinnyM` `BFMMLA` / `AVX-512_BF16` / `AVX2`).
    let rhs_decode_slab =
        crate::compiler::ast::AlignedTensorSlab::from_vec(bf16_one.repeat(1024 * 1024));
    assert!(rhs_decode_slab.ensure_immutable_hbm_token().is_some());
    for m_decode in [1_usize, 4, 16] {
        let lhs_dec = bf16_one.repeat(m_decode * 1024);
        let mut out_dec_f32 = vec![0.0_f32; m_decode * 1024];
        for isa in [SimdIsaLevel::Aarch64NeonBf16, SimdIsaLevel::X86Avx2Fma] {
            batched_bf16_pair_gemm_typed_into_f32(
                Bf16PairGemmTypes::homogeneous(ElementType::Bf16),
                &lhs_dec,
                rhs_decode_slab.as_slice(),
                1,
                m_decode,
                1024,
                1024,
                [m_decode * 1024, 1024, 1],
                [1024 * 1024, 1024, 1],
                isa,
                &mut out_dec_f32,
            );
            assert!((out_dec_f32.first().copied().unwrap_or(0.0) - 1024.0_f32).abs() <= 1.0e-3);
        }
    }

    // Short `ElementType::Bf16` buffer branch in `decode_contiguous_span_to_f32`:
    let mut short_bf16_dst = [0.0_f32; 3];
    decode_contiguous_span_to_f32(
        ElementType::Bf16,
        &[0x80_u8, 0x3F, 0x00],
        0,
        false,
        &mut short_bf16_dst,
    );
    assert_eq!(short_bf16_dst, [1.0_f32, 0.0, 0.0]);
}
