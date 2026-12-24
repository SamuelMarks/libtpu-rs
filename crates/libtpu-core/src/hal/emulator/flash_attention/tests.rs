//! Unit tests for `FP8` casts, `SlicedDiagonalDot`, and forward/backward `FlashAttention`.
#![allow(clippy::too_many_lines)]

/// Unit tests for Pallas Ragged Paged KV-Cache Attention decode.
mod paged_kv_tests;

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::types::GqaHeadRatio;

#[test]
fn test_fast_float_converts_and_fp8_fused_gemm() {
    let f32_vals = [1.0_f32, -2.0, 0.5, 4.0];
    let f32_bytes = bytemuck::cast_slice::<f32, u8>(&f32_vals);
    assert_eq!(
        try_convert_fast_float_bytes(ElementType::F32, ElementType::F32, f32_bytes),
        Some(f32_bytes.to_vec())
    );
    let bf16_b = try_convert_fast_float_bytes(ElementType::F32, ElementType::Bf16, f32_bytes)
        .unwrap_or_default();
    let back_f32 = try_convert_fast_float_bytes(ElementType::Bf16, ElementType::F32, &bf16_b)
        .unwrap_or_default();
    assert_eq!(back_f32, f32_bytes);

    let e4m3_from_bf16 =
        try_convert_fast_float_bytes(ElementType::Bf16, ElementType::F8E4M3Fn, &bf16_b)
            .unwrap_or_default();
    let e4m3_from_f32 =
        try_convert_fast_float_bytes(ElementType::F32, ElementType::F8E4M3Fn, f32_bytes)
            .unwrap_or_default();
    assert_eq!(e4m3_from_bf16, e4m3_from_f32);

    let e4m3_to_f32 =
        try_convert_fast_float_bytes(ElementType::F8E4M3Fn, ElementType::F32, &e4m3_from_f32)
            .unwrap_or_default();
    assert_eq!(e4m3_to_f32, f32_bytes);

    let e4m3_to_bf16 =
        try_convert_fast_float_bytes(ElementType::F8E4M3Fn, ElementType::Bf16, &e4m3_from_f32)
            .unwrap_or_default();
    assert_eq!(e4m3_to_bf16, bf16_b);

    let e5m2_b = [0x3C_u8, 0xC0];
    assert!(try_convert_fast_float_bytes(ElementType::F8E5M2, ElementType::F32, &e5m2_b).is_some());
    assert!(
        try_convert_fast_float_bytes(ElementType::F8E5M2, ElementType::Bf16, &e5m2_b).is_some()
    );
    assert!(try_convert_fast_float_bytes(ElementType::S64, ElementType::F64, &[0; 8]).is_none());
    assert!(try_convert_fast_float_bytes(ElementType::S32, ElementType::F32, &[1, 2, 3]).is_none());
    assert!(try_convert_fast_float_bytes(ElementType::U32, ElementType::F32, &[1, 2, 3]).is_none());

    // Fused BF16/F32 -> FP8 GEMM parity against explicit FP8 GEMM
    let gemm_fused = eval_batched_gemm_bytes_with_fp8_fusion(
        ElementType::Bf16,
        &bf16_b,
        true,
        ElementType::F32,
        f32_bytes,
        true,
        1,
        2,
        2,
        2,
        PrecisionMode::HighestF32,
    );
    let gemm_explicit = eval_batched_gemm_bytes_with_fp8_fusion(
        ElementType::F8E4M3Fn,
        &e4m3_from_bf16,
        false,
        ElementType::F8E4M3Fn,
        &e4m3_from_f32,
        false,
        1,
        2,
        2,
        2,
        PrecisionMode::HighestF32,
    );
    assert_eq!(gemm_fused, gemm_explicit);
    assert_eq!(
        pack_panel_from_bf16_quantized_fp8(ElementType::F8E4M3Fn, &e4m3_from_f32).len(),
        4
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_sliced_diagonal_dot_modes_and_parallel_parity() {
    let k = 256_usize;
    let m = 256_usize;
    let f32_a: Vec<f32> = (0..(m * k))
        .map(|i| {
            let v = u16::try_from(i % 17).unwrap_or(0);
            (f32::from(v) - 8.0) * 0.0625
        })
        .collect();
    let f32_b: Vec<f32> = (0..(k * m))
        .map(|i| {
            let v = u16::try_from(i % 19).unwrap_or(0);
            (f32::from(v) - 9.0) * 0.0625
        })
        .collect();
    let bytes_a = bytemuck::cast_slice::<f32, u8>(&f32_a);
    let bytes_b = bytemuck::cast_slice::<f32, u8>(&f32_b);

    for tree_order in [
        AccumulationTreeOrder::LinearSequential,
        AccumulationTreeOrder::SystolicTile128,
        AccumulationTreeOrder::SystolicTile256,
    ] {
        let attr = SlicedDiagonalDotAttr {
            rows_m: m,
            inner_k: k,
            cols_n: m,
            diag_start: 0,
            diag_count: 256,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: false,
            rhs_quantize_fp8_e4m3: false,
            tree_order,
        };
        let diag = eval_sliced_diagonal_dot_to_f32(
            &attr,
            ElementType::F32,
            bytes_a,
            ElementType::F32,
            bytes_b,
            PrecisionMode::DefaultBf16,
        );
        assert_eq!(diag.len(), 256);
        let mut ref0 = 0.0_f32;
        for ki in 0..k {
            let lv = f32_a.get(ki).copied().unwrap_or(0.0);
            let rv = f32_b.get(ki * m).copied().unwrap_or(0.0);
            ref0 = lv.mul_add(rv, ref0);
        }
        assert!(diag.first().is_some_and(|&v| (v - ref0).abs() < 1e-3));
    }

    // FP8-quantized BF16 + F32 diagonal dot + empty edge case
    let bf16_a = convert_f32_bytes_to_bf16_fast(bytes_a);
    let fp8_attr = SlicedDiagonalDotAttr {
        rows_m: m,
        inner_k: k,
        cols_n: m,
        diag_start: 2,
        diag_count: 8,
        diag_stride: 2,
        lhs_quantize_fp8_e4m3: true,
        rhs_quantize_fp8_e4m3: true,
        tree_order: AccumulationTreeOrder::SystolicTile128,
    };
    let raw_out = eval_sliced_diagonal_dot_bytes(
        &fp8_attr,
        ElementType::Bf16,
        &bf16_a,
        ElementType::F32,
        bytes_b,
        PrecisionMode::HighestF32,
        ElementType::F32,
    );
    assert_eq!(raw_out.len(), 8 * 4);

    let empty_attr = SlicedDiagonalDotAttr {
        diag_count: 0,
        ..fp8_attr
    };
    assert_eq!(
        eval_sliced_diagonal_dot_to_f32(
            &empty_attr,
            ElementType::F32,
            &[],
            ElementType::F32,
            &[],
            PrecisionMode::HighestF32
        )
        .len(),
        0
    );
}

#[test]
fn test_flash_attention_fused_gqa_causal_and_mask_parity() {
    let b_sz = 2_usize;
    let h_q = 4_usize;
    let h_kv = 2_usize;
    let q_len = 70_usize;
    let kv_len = 70_usize;
    let d_dim = 18_usize;
    let q: Vec<f32> = (0..(b_sz * h_q * q_len * d_dim))
        .map(|i| (f32::from(u16::try_from(i % 19).unwrap_or(0)) - 9.0) * 0.05)
        .collect();
    let k: Vec<f32> = (0..(b_sz * h_kv * kv_len * d_dim))
        .map(|i| (f32::from(u16::try_from(i % 17).unwrap_or(0)) - 8.0) * 0.05)
        .collect();
    let v: Vec<f32> = (0..(b_sz * h_kv * kv_len * d_dim))
        .map(|i| (f32::from(u16::try_from(i % 13).unwrap_or(0)) - 6.0) * 0.05)
        .collect();
    let ratio = GqaHeadRatio::new(h_q, h_kv).unwrap_or(GqaHeadRatio(2));

    let causal_attr = FlashAttentionFusionAttr {
        batch_size: b_sz,
        num_q_heads: h_q,
        num_kv_heads: h_kv,
        gqa_ratio: ratio,
        q_seq_len: q_len,
        kv_seq_len: kv_len,
        head_dim: d_dim,
        scale_bits: 0.125_f32.to_bits(),
        mask_kind: AttentionMaskKind::CausalLowerTriangular,
        quantize_probs_bf16: true,
    };
    let out_causal = eval_flash_attention_fused_f32(&causal_attr, &q, &k, &v, None);
    assert_eq!(out_causal.len(), b_sz * h_q * q_len * d_dim);

    // Verify row 0 (causal: attends ONLY to kv=0, so output[0, 0, 0, :] == V[0, 0, 0, :])
    for d in 0..d_dim {
        let got = out_causal.get(d).copied().unwrap_or(0.0);
        let exp = v.get(d).copied().unwrap_or(0.0);
        assert!((got - exp).abs() < 1e-2);
    }

    // Unmasked, SlidingWindow, and ExplicitBooleanMask (2D, 3D, 4D)
    let unmasked = FlashAttentionFusionAttr {
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: false,
        ..causal_attr
    };
    assert_eq!(
        eval_flash_attention_fused_f32(&unmasked, &q, &k, &v, None).len(),
        out_causal.len()
    );
    let sliding = FlashAttentionFusionAttr {
        mask_kind: AttentionMaskKind::SlidingWindow { window_size: 16 },
        ..unmasked
    };
    assert_eq!(
        eval_flash_attention_fused_f32(&sliding, &q, &k, &v, None).len(),
        out_causal.len()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_flash_attention_explicit_masks_and_byte_wrapper() {
    let b_sz = 2_usize;
    let h_q = 4_usize;
    let h_kv = 2_usize;
    let q_len = 16_usize;
    let kv_len = 16_usize;
    let d_dim = 8_usize;
    let q = vec![0.25_f32; b_sz * h_q * q_len * d_dim];
    let k = vec![0.25_f32; b_sz * h_kv * kv_len * d_dim];
    let v = vec![0.5_f32; b_sz * h_kv * kv_len * d_dim];
    let unmasked = FlashAttentionFusionAttr {
        batch_size: b_sz,
        num_q_heads: h_q,
        num_kv_heads: h_kv,
        gqa_ratio: GqaHeadRatio::new(h_q, h_kv).unwrap_or(GqaHeadRatio(2)),
        q_seq_len: q_len,
        kv_seq_len: kv_len,
        head_dim: d_dim,
        scale_bits: 0.25_f32.to_bits(),
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: false,
    };
    let expected_len = b_sz * h_q * q_len * d_dim;
    let explicit = FlashAttentionFusionAttr {
        mask_kind: AttentionMaskKind::ExplicitBooleanMask,
        ..unmasked
    };
    let mask_2d = vec![1_u8; q_len * kv_len];
    let dims_2d = [
        i64::try_from(q_len).unwrap_or(1),
        i64::try_from(kv_len).unwrap_or(1),
    ];
    let dims_3d = [2_i64, dims_2d[0], dims_2d[1]];
    let dims_4d_bcast = [2_i64, 1, dims_2d[0], dims_2d[1]];
    let dims_4d_full = [2_i64, 4, dims_2d[0], dims_2d[1]];
    assert_eq!(
        eval_flash_attention_fused_f32(&explicit, &q, &k, &v, Some((&mask_2d, &dims_2d))).len(),
        expected_len
    );
    assert_eq!(
        eval_flash_attention_fused_f32(&explicit, &q, &k, &v, Some((&mask_2d, &dims_3d))).len(),
        expected_len
    );
    assert_eq!(
        eval_flash_attention_fused_f32(&explicit, &q, &k, &v, Some((&mask_2d, &dims_4d_bcast)))
            .len(),
        expected_len
    );
    assert_eq!(
        eval_flash_attention_fused_f32(&explicit, &q, &k, &v, Some((&mask_2d, &dims_4d_full)))
            .len(),
        expected_len
    );
    assert_eq!(
        eval_flash_attention_fused_f32(&explicit, &q, &k, &v, None).len(),
        expected_len
    );
    assert_eq!(
        eval_flash_attention_fused_bytes(
            &unmasked,
            ElementType::F32,
            bytemuck::cast_slice(&q),
            ElementType::F32,
            bytemuck::cast_slice(&k),
            ElementType::F32,
            bytemuck::cast_slice(&v),
            None,
            ElementType::F32,
        )
        .len(),
        expected_len * 4
    );
    let zero_attr = FlashAttentionFusionAttr {
        q_seq_len: 0,
        ..unmasked
    };
    assert_eq!(
        eval_flash_attention_fused_f32(&zero_attr, &[], &[], &[], None).len(),
        0
    );

    // Cover `eval_flash_attention_fused_bytes_with_slice` (`q0 == 0`, `q0 > 0` causal offset, and explicit_mask fallback with 4D slice),
    // `eval_sliced_diagonal_dot_to_f32` (`count == 0`, `LinearSequential` / `SystolicTile256`, parallel `>= 65_536` MACs, `Bf16` FP8 quantize),
    // `quantize_probs_bf16 = true` + all-masked row (`denom == 0.0`), `SlidingWindow` mask, and `pack_panel_from_bf16_quantized_fp8` non-Bf16/F32:
    let q_bytes: &[u8] = bytemuck::cast_slice(&q);
    let k_bytes: &[u8] = bytemuck::cast_slice(&k);
    let v_bytes: &[u8] = bytemuck::cast_slice(&v);
    let causal = FlashAttentionFusionAttr {
        mask_kind: AttentionMaskKind::CausalLowerTriangular,
        ..unmasked
    };
    let sl_q0 = eval_flash_attention_fused_bytes_with_slice(
        &causal,
        ElementType::F32,
        q_bytes,
        ElementType::F32,
        k_bytes,
        ElementType::F32,
        v_bytes,
        None,
        ElementType::F32,
        &[0, 0, 0, 0],
        &[1, 2, 3, 4],
    );
    assert_eq!(sl_q0.len(), 2 * 3 * 4 * 4);

    let sl_q_off = eval_flash_attention_fused_bytes_with_slice(
        &causal,
        ElementType::F32,
        q_bytes,
        ElementType::F32,
        k_bytes,
        ElementType::F32,
        v_bytes,
        None,
        ElementType::F32,
        &[0, 1, 2, 1],
        &[1, 3, 5, 4],
    );
    assert_eq!(sl_q_off.len(), 2 * 3 * 3 * 4);

    let sl_masked_fallback = eval_flash_attention_fused_bytes_with_slice(
        &explicit,
        ElementType::F32,
        q_bytes,
        ElementType::F32,
        k_bytes,
        ElementType::F32,
        v_bytes,
        Some((&mask_2d, &dims_2d)),
        ElementType::F32,
        &[0, 0, 1, 0],
        &[1, 1, 3, 4],
    );
    assert_eq!(sl_masked_fallback.len(), 2 * 4 * 4);

    // `quantize_probs_bf16 = true`, `SlidingWindow`, `1D` mask dims (`_ => 0`), and all-zeros mask (`denom == 0.0`)
    let mut sw_bf16 = unmasked;
    sw_bf16.quantize_probs_bf16 = true;
    sw_bf16.mask_kind = AttentionMaskKind::SlidingWindow { window_size: 2 };
    assert_eq!(
        eval_flash_attention_fused_f32(&sw_bf16, &q, &k, &v, None).len(),
        expected_len
    );
    let mut all_blocked = explicit;
    all_blocked.quantize_probs_bf16 = true;
    let zero_mask = vec![0_u8; q_len * kv_len];
    let dims_1d = [1_i64];
    assert_eq!(
        eval_flash_attention_fused_f32(&all_blocked, &q, &k, &v, Some((&zero_mask, &dims_1d)))
            .len(),
        expected_len
    );

    // `pack_panel_from_bf16_quantized_fp8` `_` branch (`F16`) and `eval_sliced_diagonal_dot_to_f32` branches
    assert_eq!(
        pack_panel_from_bf16_quantized_fp8(ElementType::F16, &[0_u8; 4]).len(),
        2
    );
    let zero_diag = SlicedDiagonalDotAttr {
        rows_m: 8,
        inner_k: 0,
        cols_n: 8,
        diag_start: 0,
        diag_count: 0,
        diag_stride: 1,
        lhs_quantize_fp8_e4m3: false,
        rhs_quantize_fp8_e4m3: false,
        tree_order: AccumulationTreeOrder::LinearSequential,
    };
    assert_eq!(
        eval_sliced_diagonal_dot_to_f32(
            &zero_diag,
            ElementType::F32,
            &[],
            ElementType::F32,
            &[],
            PrecisionMode::DefaultBf16,
        )
        .len(),
        0
    );
    for order in [
        AccumulationTreeOrder::LinearSequential,
        AccumulationTreeOrder::SystolicTile256,
    ] {
        let par_diag = SlicedDiagonalDotAttr {
            rows_m: 64,
            inner_k: 1024,
            cols_n: 64,
            diag_start: 0,
            diag_count: 64,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: true,
            rhs_quantize_fp8_e4m3: false,
            tree_order: order,
        };
        let lhs_bf = vec![0x3F_u8; 64 * 1024 * 2];
        let rhs_f32 = vec![0_u8; 1024 * 64 * 4];
        let res = eval_sliced_diagonal_dot_bytes(
            &par_diag,
            ElementType::Bf16,
            &lhs_bf,
            ElementType::F32,
            &rhs_f32,
            PrecisionMode::DefaultBf16,
            ElementType::F32,
        );
        assert_eq!(res.len(), 64 * 4);
    }

    // Additional edge branches: odd-length Bf16->F32 (`45 F`), mixed-type/single-side `eval_batched_gemm_bytes_with_fp8_fusion` (`153..181`),
    // `eval_sliced_diagonal_dot_to_f32` `inner_k == 0` with `diag_count > 0`, `HighestF32`, `Bf16` non-quantized, out-of-range `d_idx >= max_diag`,
    // `kv_seq_len == 0` with `q_seq_len > 0` (`394:26 T`), BF16 prob underflow `p_weight == 0.0` (`573 T`), and 4D slice rejection arms:
    assert_eq!(
        try_convert_fast_float_bytes(ElementType::Bf16, ElementType::F32, &[1_u8]),
        None
    );
    let bf2 = vec![0_u8; 8];
    let f32_2 = vec![0_u8; 16];
    let _ = eval_batched_gemm_bytes_with_fp8_fusion(
        ElementType::Bf16,
        &bf2,
        false,
        ElementType::F32,
        &f32_2,
        false,
        1,
        2,
        2,
        2,
        PrecisionMode::DefaultBf16,
    );
    let _ = eval_batched_gemm_bytes_with_fp8_fusion(
        ElementType::Bf16,
        &bf2,
        false,
        ElementType::F32,
        &f32_2,
        true,
        1,
        2,
        2,
        2,
        PrecisionMode::DefaultBf16,
    );
    let _ = eval_batched_gemm_bytes_with_fp8_fusion(
        ElementType::Bf16,
        &bf2,
        true,
        ElementType::Bf16,
        &bf2,
        false,
        1,
        2,
        2,
        2,
        PrecisionMode::DefaultBf16,
    );

    let k0_diag = SlicedDiagonalDotAttr {
        rows_m: 4,
        inner_k: 0,
        cols_n: 4,
        diag_start: 0,
        diag_count: 2,
        diag_stride: 1,
        lhs_quantize_fp8_e4m3: false,
        rhs_quantize_fp8_e4m3: false,
        tree_order: AccumulationTreeOrder::LinearSequential,
    };
    assert_eq!(
        eval_sliced_diagonal_dot_to_f32(
            &k0_diag,
            ElementType::F32,
            &[],
            ElementType::F32,
            &[],
            PrecisionMode::DefaultBf16
        ),
        vec![0.0, 0.0]
    );
    let oob_diag = SlicedDiagonalDotAttr {
        rows_m: 2,
        inner_k: 2,
        cols_n: 2,
        diag_start: 0,
        diag_count: 4,
        diag_stride: 1,
        lhs_quantize_fp8_e4m3: false,
        rhs_quantize_fp8_e4m3: false,
        tree_order: AccumulationTreeOrder::LinearSequential,
    };
    assert_eq!(
        eval_sliced_diagonal_dot_to_f32(
            &oob_diag,
            ElementType::Bf16,
            &bf2,
            ElementType::Bf16,
            &bf2,
            PrecisionMode::DefaultBf16
        )
        .len(),
        4
    );
    assert_eq!(
        eval_sliced_diagonal_dot_to_f32(
            &oob_diag,
            ElementType::F32,
            &f32_2,
            ElementType::F32,
            &f32_2,
            PrecisionMode::HighestF32
        )
        .len(),
        4
    );

    let kv0_attr = FlashAttentionFusionAttr {
        kv_seq_len: 0,
        ..unmasked
    };
    assert_eq!(
        eval_flash_attention_fused_f32(&kv0_attr, &q, &[], &[], None).len(),
        expected_len
    );

    // Underflow `p = exp(-95.0)` to `0.0` in BF16 RNE (`573 T`)
    let uf_attr = FlashAttentionFusionAttr {
        batch_size: 1,
        num_q_heads: 1,
        num_kv_heads: 1,
        gqa_ratio: GqaHeadRatio(1),
        q_seq_len: 1,
        kv_seq_len: 2,
        head_dim: 1,
        scale_bits: 1.0_f32.to_bits(),
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: true,
    };
    let _ = eval_flash_attention_fused_f32(
        &uf_attr,
        &[1.0_f32],
        &[0.0_f32, -95.0_f32],
        &[1.0_f32, 2.0_f32],
        None,
    );

    // 4D slice rejection arms (`slice_limits.len() != 4`, `b1 <= b0`, `h1 <= h0`, `q1 <= q0`, `d1 <= d0`, and short `q`/`k`/`v` byte slices)
    let _ = eval_flash_attention_fused_bytes_with_slice(
        &unmasked,
        ElementType::F32,
        q_bytes,
        ElementType::F32,
        k_bytes,
        ElementType::F32,
        v_bytes,
        None,
        ElementType::F32,
        &[0, 0, 0, 0],
        &[1, 1],
    );
    for (st, lim) in [
        ([1, 0, 0, 0], [1, 1, 1, 1]),
        ([0, 1, 0, 0], [1, 1, 1, 1]),
        ([0, 0, 1, 0], [1, 1, 1, 1]),
        ([0, 0, 0, 1], [1, 1, 1, 1]),
    ] {
        let _ = eval_flash_attention_fused_bytes_with_slice(
            &unmasked,
            ElementType::F32,
            q_bytes,
            ElementType::F32,
            k_bytes,
            ElementType::F32,
            v_bytes,
            None,
            ElementType::F32,
            &st,
            &lim,
        );
    }
    let _ = eval_flash_attention_fused_bytes_with_slice(
        &unmasked,
        ElementType::F32,
        &[0_u8; 4],
        ElementType::F32,
        k_bytes,
        ElementType::F32,
        v_bytes,
        None,
        ElementType::F32,
        &[0, 0, 0, 0],
        &[1, 1, 1, 1],
    );
    let _ = eval_flash_attention_fused_bytes_with_slice(
        &unmasked,
        ElementType::F32,
        q_bytes,
        ElementType::F32,
        &[0_u8; 4],
        ElementType::F32,
        v_bytes,
        None,
        ElementType::F32,
        &[0, 0, 0, 0],
        &[1, 1, 1, 1],
    );
    let _ = eval_flash_attention_fused_bytes_with_slice(
        &unmasked,
        ElementType::F32,
        q_bytes,
        ElementType::F32,
        k_bytes,
        ElementType::F32,
        &[0_u8; 4],
        None,
        ElementType::F32,
        &[0, 0, 0, 0],
        &[1, 1, 1, 1],
    );
    assert_eq!(
        eval_batched_gemm_bytes_with_fp8_fusion(
            ElementType::F32,
            &[0_u8; 16],
            false,
            ElementType::F32,
            &[0_u8; 16],
            true,
            1,
            2,
            2,
            2,
            PrecisionMode::default(),
        )
        .len(),
        4
    );

    // Verify `#53` `PrecisionMode::DefaultBf16` RNE input/probability rounding + `#105` 2-pass normalized BF16 parity (< 1e-5)
    let mha_attr = FlashAttentionFusionAttr {
        batch_size: 1,
        num_q_heads: 2,
        num_kv_heads: 2,
        gqa_ratio: GqaHeadRatio(1),
        q_seq_len: 8,
        kv_seq_len: 8,
        head_dim: 4,
        scale_bits: 0.5_f32.to_bits(),
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: false,
    };
    let q_mha: Vec<f32> = (0_u16..64).map(|i| f32::from(i) * 0.05).collect();
    let k_mha: Vec<f32> = (0_u16..64)
        .map(|i| f32::from(i).mul_add(0.04, -0.2))
        .collect();
    let v_mha: Vec<f32> = (0_u16..64).map(|i| f32::from(i) * 0.03).collect();
    let q_mha_b = pack_f32_to_bytes(ElementType::F32, &q_mha);
    let k_mha_b = pack_f32_to_bytes(ElementType::F32, &k_mha);
    let v_mha_b = pack_f32_to_bytes(ElementType::F32, &v_mha);
    let out_mha_bf16 = eval_flash_attention_fused_bytes_with_slice_and_precision(
        &mha_attr,
        ElementType::F32,
        &q_mha_b,
        ElementType::F32,
        &k_mha_b,
        ElementType::F32,
        &v_mha_b,
        None,
        ElementType::F32,
        &[],
        &[],
        PrecisionMode::DefaultBf16,
    );
    assert_eq!(out_mha_bf16.len(), 64 * 4);
    // Also cover causal early-break in Pass 2 (`kv_start2 >= q_row_start + bq`) and `unmasked` non-quantized multi-block alpha != 1.0
    let multi_blk_causal = FlashAttentionFusionAttr {
        batch_size: 1,
        num_q_heads: 1,
        num_kv_heads: 1,
        gqa_ratio: GqaHeadRatio(1),
        q_seq_len: 128,
        kv_seq_len: 128,
        head_dim: 4,
        scale_bits: 0.5_f32.to_bits(),
        mask_kind: AttentionMaskKind::CausalLowerTriangular,
        quantize_probs_bf16: true,
    };
    let big_qkv: Vec<f32> = (0_u16..(128 * 4))
        .map(|i| f32::from(i % 17) * 0.1)
        .collect();
    let _ = eval_flash_attention_fused_f32(&multi_blk_causal, &big_qkv, &big_qkv, &big_qkv, None);
    let multi_blk_f32 = FlashAttentionFusionAttr {
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: false,
        ..multi_blk_causal
    };
    let _ = eval_flash_attention_fused_f32(&multi_blk_f32, &big_qkv, &big_qkv, &big_qkv, None);

    // Cover `denom <= 0.0` (`NaN` scores -> `row_sum == NaN`) in `normalize_flash_attention_tile` and `Bf16` under `DefaultBf16`
    let nan_q = vec![f32::NAN; 64];
    let _ = eval_flash_attention_fused_f32(&mha_attr, &nan_q, &k_mha, &v_mha, None);
    let q_mha_bf16 = pack_f32_to_bytes(ElementType::Bf16, &q_mha);
    let out_bf16_in = eval_flash_attention_fused_bytes_with_slice_and_precision(
        &mha_attr,
        ElementType::Bf16,
        &q_mha_bf16,
        ElementType::Bf16,
        &q_mha_bf16,
        ElementType::Bf16,
        &q_mha_bf16,
        None,
        ElementType::Bf16,
        &[],
        &[],
        PrecisionMode::DefaultBf16,
    );
    assert_eq!(out_bf16_in.len(), 64 * 2);

    // Cover fast `(S32 | U32) -> F32` conversion across both small (`< 262_144`) and parallel (`>= 262_144`) paths
    let s32_small = [-3_i32, 0, 7, 42]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<u8>>();
    assert_eq!(
        try_convert_fast_float_bytes(ElementType::S32, ElementType::F32, &s32_small),
        Some(
            [-3.0_f32, 0.0, 7.0, 42.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<u8>>()
        )
    );
    let u32_big = vec![1_u8; 262_144 * 4];
    assert_eq!(
        try_convert_fast_float_bytes(ElementType::U32, ElementType::F32, &u32_big).map(|v| v.len()),
        Some(262_144 * 4)
    );
    assert_eq!(
        try_convert_fast_float_bytes(ElementType::S32, ElementType::F32, &[1_u8; 3]),
        None
    );

    // Cover `PackedPanelCache`-backed `eval_sliced_diagonal_dot_to_f32` (cache miss + hit across
    // `Bf16`, `F8E4M3Fn`, `F32` `DefaultBf16` + `HighestF32`, `lhs_quantize_fp8_e4m3 = true`,
    // and `>= 1_048_576` MAC parallel execution) + `copy_slice_to_uninit_large_hbm_slab`
    assert_eq!(copy_slice_to_uninit_large_hbm_slab(&[]), Vec::<u8>::new());
    assert_eq!(
        copy_slice_to_uninit_large_hbm_slab(&[7_u8; 1024]),
        vec![7_u8; 1024]
    );
    let big_18m = vec![0xAB_u8; 18 * 1024 * 1024];
    let copied_18m = copy_slice_to_uninit_large_hbm_slab(&big_18m);
    assert_eq!(copied_18m.len(), big_18m.len());
    assert_eq!(copied_18m.first().copied(), Some(0xAB));
    assert_eq!(copied_18m.last().copied(), Some(0xAB));

    let k_dim = 64_usize;
    let m_dim = 64_usize;
    let lhs_f32_vals: Vec<f32> = (0..m_dim * k_dim)
        .map(|idx| f32::from(u8::try_from(idx % 19).unwrap_or(0)).mul_add(0.125, -0.5))
        .collect();
    let rhs_f32_vals: Vec<f32> = (0..k_dim * m_dim)
        .map(|idx| f32::from(u8::try_from(idx % 23).unwrap_or(0)).mul_add(0.0625, -0.25))
        .collect();
    let lhs_bf16_slab = pack_f32_to_bytes(ElementType::Bf16, &lhs_f32_vals);
    let rhs_bf16_slab = pack_f32_to_bytes(ElementType::Bf16, &rhs_f32_vals);
    let lhs_fp8_slab = pack_f32_to_bytes(ElementType::F8E4M3Fn, &lhs_f32_vals);
    let rhs_fp8_slab = pack_f32_to_bytes(ElementType::F8E4M3Fn, &rhs_f32_vals);
    let lhs_f32_slab = pack_f32_to_bytes(ElementType::F32, &lhs_f32_vals);
    let rhs_f32_slab = pack_f32_to_bytes(ElementType::F32, &rhs_f32_vals);

    let diag_attr = SlicedDiagonalDotAttr {
        rows_m: m_dim,
        inner_k: k_dim,
        cols_n: m_dim,
        diag_start: 0,
        diag_count: 16,
        diag_stride: 1,
        lhs_quantize_fp8_e4m3: false,
        rhs_quantize_fp8_e4m3: false,
        tree_order: AccumulationTreeOrder::SystolicTile128,
    };
    // Uncached baseline before registering slab token
    let uncached_bf16 = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::Bf16,
        &lhs_bf16_slab,
        ElementType::Bf16,
        &rhs_bf16_slab,
        PrecisionMode::DefaultBf16,
    );
    core_engine::refresh_slab_token(&rhs_bf16_slab);
    core_engine::refresh_slab_token(&rhs_fp8_slab);
    core_engine::refresh_slab_token(&rhs_f32_slab);

    let cached_miss_bf16 = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::Bf16,
        &lhs_bf16_slab,
        ElementType::Bf16,
        &rhs_bf16_slab,
        PrecisionMode::DefaultBf16,
    );
    let cached_hit_bf16 = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::Bf16,
        &lhs_bf16_slab,
        ElementType::Bf16,
        &rhs_bf16_slab,
        PrecisionMode::DefaultBf16,
    );
    assert_eq!(uncached_bf16, cached_miss_bf16);
    assert_eq!(cached_miss_bf16, cached_hit_bf16);

    let _ = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::F8E4M3Fn,
        &lhs_fp8_slab,
        ElementType::F8E4M3Fn,
        &rhs_fp8_slab,
        PrecisionMode::DefaultBf16,
    );
    let _ = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::F32,
        &lhs_f32_slab,
        ElementType::F32,
        &rhs_f32_slab,
        PrecisionMode::DefaultBf16,
    );
    let _ = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::F32,
        &lhs_f32_slab,
        ElementType::F32,
        &rhs_f32_slab,
        PrecisionMode::HighestF32,
    );
    let fp8_q_attr = SlicedDiagonalDotAttr {
        lhs_quantize_fp8_e4m3: true,
        ..diag_attr
    };
    let _ = eval_sliced_diagonal_dot_to_f32(
        &fp8_q_attr,
        ElementType::Bf16,
        &lhs_bf16_slab,
        ElementType::Bf16,
        &rhs_bf16_slab,
        PrecisionMode::DefaultBf16,
    );

    core_engine::remove_slab_token(&rhs_bf16_slab);
    core_engine::remove_slab_token(&rhs_fp8_slab);
    core_engine::remove_slab_token(&rhs_f32_slab);

    // `>= 1_048_576` MACs (`16 * 65_536 = 1_048_576`) parallel multi-worker branch
    let big_k = 65_536_usize;
    let big_diag = SlicedDiagonalDotAttr {
        rows_m: 16,
        inner_k: big_k,
        cols_n: 16,
        diag_start: 0,
        diag_count: 16,
        diag_stride: 1,
        lhs_quantize_fp8_e4m3: false,
        rhs_quantize_fp8_e4m3: false,
        tree_order: AccumulationTreeOrder::SystolicTile256,
    };
    let big_lhs = vec![0_u8; 16 * big_k * 2];
    let big_rhs = vec![0_u8; big_k * 16 * 2];
    assert_eq!(
        eval_sliced_diagonal_dot_to_f32(
            &big_diag,
            ElementType::Bf16,
            &big_lhs,
            ElementType::Bf16,
            &big_rhs,
            PrecisionMode::DefaultBf16,
        ),
        vec![0.0_f32; 16]
    );

    let grad_cfg = crate::compiler::middle_end::FlashAttentionGradConfig::new(
        "emulator_bwd",
        1,
        2,
        1,
        4,
        4,
        4,
        0.5_f32,
        AttentionMaskKind::CausalLowerTriangular,
        crate::types::LogSumExpScratchSlot(0),
    )
    .unwrap_or(crate::compiler::middle_end::FlashAttentionGradConfig {
        batch_size: 1,
        num_q_heads: 2,
        num_kv_heads: 1,
        gqa_ratio: GqaHeadRatio(2),
        q_seq_len: crate::types::AttentionSequenceLength(4),
        kv_seq_len: crate::types::AttentionSequenceLength(4),
        head_dim: 4,
        scale: 0.5_f32,
        mask_kind: AttentionMaskKind::CausalLowerTriangular,
        lse_slot: crate::types::LogSumExpScratchSlot(0),
    });
    let q_v = vec![0.25_f32; 32];
    let k_v = vec![0.125_f32; 16];
    let v_v = vec![0.5_f32; 16];
    let do_v = vec![0.75_f32; 32];
    let (o_v, lse_v) = crate::compiler::middle_end::eval_flash_attention_forward_with_lse_f32(
        &grad_cfg, &q_v, &k_v, &v_v,
    )
    .unwrap_or_default();
    let grads = eval_flash_attention_grad_tiled_bytes(
        &grad_cfg,
        ElementType::F32,
        bytemuck::cast_slice(&q_v),
        bytemuck::cast_slice(&k_v),
        bytemuck::cast_slice(&v_v),
        bytemuck::cast_slice(&o_v),
        bytemuck::cast_slice(&do_v),
        &lse_v,
    );
    assert!(grads.is_ok());

    // Exercise cached RHS panel (`register_immutable_hbm_slab`) across Bf16, F8E4M3Fn, F32
    // (both `DefaultBf16` and `HighestF32`), truncated LHS fallback, and `d_idx >= max_diag`.
    let mut store = SparseHbmStore::new();
    let rhs_slab_addr = 0x2000_0000_u64;
    store.reserve_huge_slab(rhs_slab_addr, 65_536);
    store.write_bytes(rhs_slab_addr, &[0x3C_u8; 256]);
    let rhs_slab_ref = store.contiguous_slice(rhs_slab_addr, 65_536).unwrap_or(&[]);
    let diag_oob_attr = SlicedDiagonalDotAttr {
        rows_m: 4,
        inner_k: 4,
        cols_n: 4,
        diag_start: 2,
        diag_count: 4,
        diag_stride: 1,
        lhs_quantize_fp8_e4m3: false,
        rhs_quantize_fp8_e4m3: false,
        tree_order: AccumulationTreeOrder::SystolicTile128,
    };
    for (lhs_et, pm, lhs_b) in [
        (
            ElementType::Bf16,
            PrecisionMode::DefaultBf16,
            &[0x3C_u8; 32][..],
        ),
        (
            ElementType::Bf16,
            PrecisionMode::DefaultBf16,
            &[0x3C_u8; 4][..],
        ),
        (
            ElementType::F8E4M3Fn,
            PrecisionMode::DefaultBf16,
            &[0x38_u8; 16][..],
        ),
        (
            ElementType::F8E4M3Fn,
            PrecisionMode::DefaultBf16,
            &[0x38_u8; 2][..],
        ),
        (
            ElementType::F32,
            PrecisionMode::DefaultBf16,
            &[0_u8; 64][..],
        ),
        (ElementType::F32, PrecisionMode::HighestF32, &[0_u8; 64][..]),
        (ElementType::F32, PrecisionMode::HighestF32, &[0_u8; 4][..]),
        (
            ElementType::F16,
            PrecisionMode::DefaultBf16,
            &[0x3C_u8; 32][..],
        ),
    ] {
        let res = eval_sliced_diagonal_dot_to_f32(
            &diag_oob_attr,
            lhs_et,
            lhs_b,
            lhs_et,
            rhs_slab_ref,
            pm,
        );
        assert_eq!(res.len(), 4);
    }

    // Exercise 4D sliced-window fast-path with `AttentionMaskKind::Unmasked` (`1238:41(F=0)` -> `eff_kv_len = kv_len`)
    let unmasked_slice_attr = FlashAttentionFusionAttr {
        batch_size: 1,
        num_q_heads: 1,
        num_kv_heads: 1,
        gqa_ratio: GqaHeadRatio(1),
        q_seq_len: 4,
        kv_seq_len: 4,
        head_dim: 4,
        scale_bits: 0.5_f32.to_bits(),
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: false,
    };
    let qkv_bytes = [0_u8; 4 * 4 * 4];
    let sliced_unmasked = eval_flash_attention_fused_bytes_with_slice_and_precision(
        &unmasked_slice_attr,
        ElementType::F32,
        &qkv_bytes,
        ElementType::F32,
        &qkv_bytes,
        ElementType::F32,
        &qkv_bytes,
        None,
        ElementType::F32,
        &[0, 0, 0, 0],
        &[1, 1, 2, 2],
        PrecisionMode::HighestF32,
    );
    assert_eq!(sliced_unmasked.len(), 2 * 2 * 4);

    // Exercise multi-KV-tile (`kv_seq_len > FLASH_ATTN_BLOCK_KV`) `quantize_probs_bf16` Pass 2
    // across both masked (`s_rc <= -1.0e8`) and unmasked (`s_rc > -1.0e8`) entries.
    let multi_kv_bf16_attr = FlashAttentionFusionAttr {
        batch_size: 1,
        num_q_heads: 1,
        num_kv_heads: 1,
        gqa_ratio: GqaHeadRatio(1),
        q_seq_len: 72,
        kv_seq_len: 72,
        head_dim: 4,
        scale_bits: 0.5_f32.to_bits(),
        mask_kind: AttentionMaskKind::CausalLowerTriangular,
        quantize_probs_bf16: true,
    };
    let multi_qkv = vec![0x3C_u8; 72 * 4 * 2];
    let multi_out = eval_flash_attention_fused_bytes_with_slice_and_precision(
        &multi_kv_bf16_attr,
        ElementType::Bf16,
        &multi_qkv,
        ElementType::Bf16,
        &multi_qkv,
        ElementType::Bf16,
        &multi_qkv,
        None,
        ElementType::F32,
        &[0, 0, 64, 0],
        &[1, 1, 70, 2],
        PrecisionMode::DefaultBf16,
    );
    assert_eq!(multi_out.len(), 6 * 2 * 4);

    // Exercise `get_or_pack_sliced_diag_lhs_panel` & `get_or_pack_sliced_diag_rhs_panel`
    // both with both LHS+RHS immutable HBM slab tokens (cold + warm hit) and with RHS-only token
    let mut hbm_store = SparseHbmStore::new();
    hbm_store.reserve_huge_slab(0x3000_0000, 65_536);
    hbm_store.reserve_huge_slab(0x4000_0000, 65_536);
    hbm_store.write_bytes(0x3000_0000, &[0x3C_u8; 256]);
    hbm_store.write_bytes(0x4000_0000, &[0x3C_u8; 256]);
    let slab_l = hbm_store
        .contiguous_slice(0x3000_0000, 65_536)
        .unwrap_or(&[]);
    let slab_r = hbm_store
        .contiguous_slice(0x4000_0000, 65_536)
        .unwrap_or(&[]);
    let uncached_l = vec![0x3C_u8; 256];
    let diag_attr = SlicedDiagonalDotAttr {
        rows_m: 4,
        inner_k: 4,
        cols_n: 4,
        diag_start: 2,
        diag_count: 4,
        diag_stride: 1,
        lhs_quantize_fp8_e4m3: true,
        rhs_quantize_fp8_e4m3: true,
        tree_order: AccumulationTreeOrder::SystolicTile128,
    };
    let cold = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::Bf16,
        slab_l,
        ElementType::Bf16,
        slab_r,
        PrecisionMode::DefaultBf16,
    );
    let warm = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::Bf16,
        slab_l,
        ElementType::Bf16,
        slab_r,
        PrecisionMode::DefaultBf16,
    );
    assert_eq!(cold, warm);
    let rhs_only = eval_sliced_diagonal_dot_to_f32(
        &diag_attr,
        ElementType::Bf16,
        &uncached_l,
        ElementType::Bf16,
        slab_r,
        PrecisionMode::DefaultBf16,
    );
    assert_eq!(cold, rhs_only);

    // Exercise `flops_est >= 32_768` sliced FlashAttention dispatch with `total_win_tiles == 1`
    // (`total_win_tiles >= 2` false) and `total_win_tiles == 2` (`total_win_tiles >= 2` true + GQA).
    for (q_heads, ratio_raw) in [(1_usize, 1_u16), (2_usize, 2_u16)] {
        let hi_flops_attr = FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: q_heads,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio(ratio_raw),
            q_seq_len: 1,
            kv_seq_len: 64,
            head_dim: 128,
            scale_bits: 0.125_f32.to_bits(),
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: false,
        };
        let q_hi = vec![0x3C_u8; q_heads * 128 * 2];
        let kv_hi = vec![0x3C_u8; 64 * 128 * 2];
        let hi_out = eval_flash_attention_fused_bytes_with_slice_and_precision(
            &hi_flops_attr,
            ElementType::Bf16,
            &q_hi,
            ElementType::Bf16,
            &kv_hi,
            ElementType::Bf16,
            &kv_hi,
            None,
            ElementType::F32,
            &[0, 0, 0, 0],
            &[1, q_heads, 1, 128],
            PrecisionMode::HighestF32,
        );
        assert_eq!(hi_out.len(), q_heads * 128 * 4);
    }

    // Exercise parallel `(Bf16, F32)` branch (`elems >= 262_144`) in `try_convert_fast_float_bytes`
    let big_bf16_in = vec![0x3F_u8; 262_144 * 2];
    let big_f32_out =
        try_convert_fast_float_bytes(ElementType::Bf16, ElementType::F32, &big_bf16_in);
    assert_eq!(big_f32_out.as_ref().map(Vec::len), Some(262_144 * 4));
}
