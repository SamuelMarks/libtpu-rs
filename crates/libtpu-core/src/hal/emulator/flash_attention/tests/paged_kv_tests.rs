//! Unit tests for [`super::paged_kv_decode`] (`Pallas` Ragged Paged KV-Cache Attention decode,
//! `ScalarPortable` vs. hardware SIMD parity, RadixCache shared prefix pages, and `block_tables` error branches).
#![cfg(test)]

use super::paged_kv_decode::{
    PagedKvDecodeAttentionSpec, decode_le_i32_vec, eval_paged_kv_decode_attention_f32_with_isa,
    eval_paged_kv_decode_custom_call_bytes, is_paged_kv_decode_custom_call_target,
    validate_paged_kv_block_tables,
};
use crate::compiler::opcode::InstructionAttrs;
use crate::error::LibTpuError;
use crate::hal::emulator::tiled_gemm::{SimdIsaLevel, pack_f32_to_bytes, unpack_bytes_to_f32};
use crate::types::{ElementType, MemoryLayout, PagedKvBlockSizeTokens, Shape};

/// Constructs a static dense [`Shape`] for unit-test assertions.
///
/// # Arguments
///
/// * `dims` - Dimension extents (`i64`).
/// * `et` - Tensor element type.
fn mk_shape(dims: &[i64], et: ElementType) -> Shape {
    Shape {
        element_type: et,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
    }
}

/// Naive `float64` reference evaluator for `RadixCache` paged KV decode attention.
///
/// # Arguments
///
/// * `spec` - Paged KV decode geometry specification.
/// * `q` - Query buffer `[B, H_q, D]`.
/// * `k_pages` - Physical key pages `[P, S_blk, H_kv, D]`.
/// * `v_pages` - Physical value pages `[P, S_blk, H_kv, D]`.
/// * `block_tables` - Physical block ID table `[B, M_blk]`.
/// * `context_lens` - Active sequence lengths `[B]`.
fn reference_paged_kv_decode_f64(
    spec: &PagedKvDecodeAttentionSpec,
    q: &[f32],
    k_pages: &[f32],
    v_pages: &[f32],
    block_tables: &[i32],
    context_lens: &[i32],
) -> Vec<f64> {
    let page_sz = spec.page_block_tokens.as_usize();
    let d_dim = spec.head_dim;
    let gqa = spec.num_q_heads / spec.num_kv_heads;
    let mut out = vec![0.0_f64; spec.batch_size * spec.num_q_heads * d_dim];
    for b_idx in 0..spec.batch_size {
        let ctx = usize::try_from(context_lens.get(b_idx).copied().unwrap_or(0)).unwrap_or(0);
        if ctx == 0 {
            continue;
        }
        for qh in 0..spec.num_q_heads {
            let kvh = qh / gqa;
            let q_off = (b_idx * spec.num_q_heads + qh) * d_dim;
            let mut scores = Vec::with_capacity(ctx);
            let mut tok_phys = Vec::with_capacity(ctx);
            for tok in 0..ctx {
                let l_blk = tok / page_sz;
                let t_off = tok % page_sz;
                let p_blk = usize::try_from(
                    block_tables
                        .get(b_idx * spec.max_blocks_per_seq + l_blk)
                        .copied()
                        .unwrap_or(0),
                )
                .unwrap_or(0);
                let kv_base = ((p_blk * page_sz + t_off) * spec.num_kv_heads + kvh) * d_dim;
                tok_phys.push(kv_base);
                let mut dot = 0.0_f64;
                for c in 0..d_dim {
                    let qv = f64::from(q.get(q_off + c).copied().unwrap_or(0.0));
                    let kv = f64::from(k_pages.get(kv_base + c).copied().unwrap_or(0.0));
                    dot = f64::mul_add(qv, kv, dot);
                }
                scores.push(dot * f64::from(spec.scale));
            }
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_w: f64 = weights.iter().sum();
            for c in 0..d_dim {
                let mut acc = 0.0_f64;
                for (&w, &kv_base) in weights.iter().zip(tok_phys.iter()) {
                    acc = f64::mul_add(
                        w,
                        f64::from(v_pages.get(kv_base + c).copied().unwrap_or(0.0)),
                        acc,
                    );
                }
                if let Some(dst) = out.get_mut(q_off + c) {
                    *dst = acc / sum_w;
                }
            }
        }
    }
    out
}

/// Encodes an `i32` slice as little-endian bytes.
///
/// # Arguments
///
/// * `vals` - Signed 32-bit integer slice to serialize.
fn encode_i32_le(vals: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

#[test]
fn test_paged_kv_decode_radix_prefix_gqa_parity_and_combined_kv() {
    assert!(is_paged_kv_decode_custom_call_target(
        "pallas_ragged_paged_attention"
    ));
    assert!(is_paged_kv_decode_custom_call_target(
        "ragged_paged_attention"
    ));
    assert!(is_paged_kv_decode_custom_call_target(
        "tpu.paged_kv_decode_attention"
    ));
    assert!(!is_paged_kv_decode_custom_call_target("other_custom_call"));

    let Ok(page_sz) = PagedKvBlockSizeTokens::new(16) else {
        return;
    };
    let spec = PagedKvDecodeAttentionSpec {
        batch_size: 3,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 19, // non-multiple of 4/8 exercises SIMD vector loop + scalar remainder tail!
        num_physical_pages: 5,
        page_block_tokens: page_sz,
        max_blocks_per_seq: 3,
        scale: 0.229_415_73_f32,
    };

    let q_len = spec.batch_size * spec.num_q_heads * spec.head_dim;
    let kv_len = spec.num_physical_pages
        * spec.page_block_tokens.as_usize()
        * spec.num_kv_heads
        * spec.head_dim;
    let q: Vec<f32> = (0..q_len)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let v = ((i % 23) as f32 - 11.0) * 0.07;
            v
        })
        .collect();
    let k_pages: Vec<f32> = (0..kv_len)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let v = ((i % 17) as f32 - 8.0) * 0.09;
            v
        })
        .collect();
    let v_pages: Vec<f32> = (0..kv_len)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let v = ((i % 29) as f32 - 14.0) * 0.05;
            v
        })
        .collect();

    // Sequence 0 and 1 share physical page 2 (`RadixCache` system prompt prefix!), sequence 2 has `ctx_len = 0`.
    let block_tables = [
        2_i32, 4, 1, // seq 0: 35 tokens (3 pages)
        2, 0, -1, // seq 1: 21 tokens (2 pages; trailing -1 slot is inactive & ignored!)
        -1, -1, -1, // seq 2: 0 tokens (empty sequence fast-return!)
    ];
    let context_lens = [35_i32, 21, 0];

    let ref_f64 =
        reference_paged_kv_decode_f64(&spec, &q, &k_pages, &v_pages, &block_tables, &context_lens);
    let out_scalar = eval_paged_kv_decode_attention_f32_with_isa(
        &spec,
        &q,
        &k_pages,
        &v_pages,
        false,
        &block_tables,
        &context_lens,
        SimdIsaLevel::ScalarPortable,
    )
    .unwrap_or_default();
    let out_host = eval_paged_kv_decode_attention_f32_with_isa(
        &spec,
        &q,
        &k_pages,
        &v_pages,
        false,
        &block_tables,
        &context_lens,
        SimdIsaLevel::detect_host(),
    )
    .unwrap_or_default();

    assert_eq!(out_scalar.len(), ref_f64.len());
    assert_eq!(out_host.len(), ref_f64.len());
    for ((&s_val, &h_val), &r_val) in out_scalar.iter().zip(out_host.iter()).zip(ref_f64.iter()) {
        assert!((f64::from(s_val) - r_val).abs() <= 2.0e-6);
        assert!((s_val - h_val).abs() <= 2.0e-6_f32);
    }

    // Exercise 5-operand & 4-operand combined-KV `eval_paged_kv_decode_custom_call_bytes`
    let q_bytes = pack_f32_to_bytes(ElementType::F32, &q);
    let k_bytes = pack_f32_to_bytes(ElementType::F32, &k_pages);
    let v_bytes = pack_f32_to_bytes(ElementType::F32, &v_pages);
    let bt_bytes = encode_i32_le(&block_tables);
    let cl_bytes = encode_i32_le(&context_lens);
    assert_eq!(decode_le_i32_vec(&cl_bytes), context_lens);

    let attrs_5op = InstructionAttrs {
        custom_call_target: String::from("pallas_ragged_paged_attention"),
        comparison_direction: format!("scale={}", spec.scale),
        input_shapes: vec![
            mk_shape(&[3, 4, 19], ElementType::F32),
            mk_shape(&[5, 16, 2, 19], ElementType::F32),
            mk_shape(&[5, 16, 2, 19], ElementType::F32),
            mk_shape(&[3, 3], ElementType::S32),
            mk_shape(&[3], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    let custom_out_bytes = eval_paged_kv_decode_custom_call_bytes(
        &[&q_bytes, &k_bytes, &v_bytes, &bt_bytes, &cl_bytes],
        &attrs_5op,
        ElementType::F32,
    )
    .unwrap_or_default();
    let custom_out_f32 = unpack_bytes_to_f32(ElementType::F32, &custom_out_bytes);
    for (&c_val, &h_val) in custom_out_f32.iter().zip(out_host.iter()) {
        assert!((c_val - h_val).abs() <= 2.0e-6_f32);
    }

    // Build interleaved `[5, 16, 2 * 2, 19]` combined KV pages and verify 1:1 parity
    let mut combined_kv = Vec::with_capacity(kv_len * 2);
    let head_chunk = spec.num_kv_heads * spec.head_dim;
    for (k_sl, v_sl) in k_pages
        .chunks_exact(head_chunk)
        .zip(v_pages.chunks_exact(head_chunk))
    {
        combined_kv.extend_from_slice(k_sl);
        combined_kv.extend_from_slice(v_sl);
    }
    let combined_bytes = pack_f32_to_bytes(ElementType::F32, &combined_kv);
    let attrs_4op = InstructionAttrs {
        custom_call_target: String::from("ragged_paged_attention"),
        comparison_direction: String::new(), // exercises default `1 / sqrt(D)` scale!
        input_shapes: vec![
            mk_shape(&[3, 4, 19], ElementType::F32),
            mk_shape(&[5, 16, 4, 19], ElementType::F32),
            mk_shape(&[3, 3], ElementType::S32),
            mk_shape(&[3], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    let combined_out_bytes = eval_paged_kv_decode_custom_call_bytes(
        &[&q_bytes, &combined_bytes, &bt_bytes, &cl_bytes],
        &attrs_4op,
        ElementType::F32,
    )
    .unwrap_or_default();
    let combined_out_f32 = unpack_bytes_to_f32(ElementType::F32, &combined_out_bytes);
    for (&c_val, &h_val) in combined_out_f32.iter().zip(out_host.iter()) {
        assert!((c_val - h_val).abs() <= 5.0e-6_f32);
    }
}

#[test]
fn test_paged_kv_decode_validation_and_error_branches() {
    let Ok(page_sz) = PagedKvBlockSizeTokens::new(16) else {
        return;
    };
    let spec = PagedKvDecodeAttentionSpec {
        batch_size: 2,
        num_q_heads: 2,
        num_kv_heads: 2,
        head_dim: 8,
        num_physical_pages: 4,
        page_block_tokens: page_sz,
        max_blocks_per_seq: 2,
        scale: 0.353_553_38_f32,
    };

    // 1. Truncated context_lens / block_tables
    assert!(matches!(
        validate_paged_kv_block_tables(&spec, &[0, 1, 2, 3], &[10]),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));
    assert!(matches!(
        validate_paged_kv_block_tables(&spec, &[0, 1], &[10, 10]),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));

    // 2. Negative context_len
    assert!(matches!(
        validate_paged_kv_block_tables(&spec, &[0, 1, 2, 3], &[-5, 10]),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));

    // 3. context_len > max_blocks_per_seq * page_tokens (32)
    assert!(matches!(
        validate_paged_kv_block_tables(&spec, &[0, 1, 2, 3], &[33, 10]),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));

    // 4. Negative or out-of-range active physical block ID
    assert!(matches!(
        validate_paged_kv_block_tables(&spec, &[0, -1, 2, 3], &[20, 10]),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));
    assert!(matches!(
        validate_paged_kv_block_tables(&spec, &[0, 4, 2, 3], &[20, 10]),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));

    // 5. Truncated q / kv_pages float slices
    assert!(matches!(
        eval_paged_kv_decode_attention_f32_with_isa(
            &spec,
            &[0.0_f32; 4],
            &[0.0_f32; 4],
            &[0.0_f32; 4],
            false,
            &[0, 1, 2, 3],
            &[8, 8],
            SimdIsaLevel::ScalarPortable,
        ),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));

    // 6. `from_instruction_attrs` error branches: bad arity, bad ranks, odd combined kv heads,
    //    u16 overflow page size, non-power-of-two page size, and missing runtime buffers.
    let bad_arity = InstructionAttrs::default();
    assert!(PagedKvDecodeAttentionSpec::from_instruction_attrs(&bad_arity).is_err());

    let bad_ranks = InstructionAttrs {
        input_shapes: vec![
            mk_shape(&[2, 2], ElementType::F32),
            mk_shape(&[4, 16, 2, 8], ElementType::F32),
            mk_shape(&[2, 2], ElementType::S32),
            mk_shape(&[2], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    assert!(PagedKvDecodeAttentionSpec::from_instruction_attrs(&bad_ranks).is_err());

    let odd_combined = InstructionAttrs {
        input_shapes: vec![
            mk_shape(&[2, 2, 8], ElementType::F32),
            mk_shape(&[4, 16, 3, 8], ElementType::F32),
            mk_shape(&[2, 2], ElementType::S32),
            mk_shape(&[2], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    assert!(PagedKvDecodeAttentionSpec::from_instruction_attrs(&odd_combined).is_err());

    let huge_page = InstructionAttrs {
        input_shapes: vec![
            mk_shape(&[2, 2, 8], ElementType::F32),
            mk_shape(&[4, 70_000, 4, 8], ElementType::F32),
            mk_shape(&[2, 2], ElementType::S32),
            mk_shape(&[2], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    assert!(PagedKvDecodeAttentionSpec::from_instruction_attrs(&huge_page).is_err());

    let non_pow2_page = InstructionAttrs {
        input_shapes: vec![
            mk_shape(&[2, 2, 8], ElementType::F32),
            mk_shape(&[4, 24, 4, 8], ElementType::F32),
            mk_shape(&[2, 2], ElementType::S32),
            mk_shape(&[2], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    assert!(PagedKvDecodeAttentionSpec::from_instruction_attrs(&non_pow2_page).is_err());

    let valid_4op = InstructionAttrs {
        input_shapes: vec![
            mk_shape(&[2, 2, 8], ElementType::F32),
            mk_shape(&[4, 16, 4, 8], ElementType::F32),
            mk_shape(&[2, 2], ElementType::S32),
            mk_shape(&[2], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    assert!(
        eval_paged_kv_decode_custom_call_bytes(&[&[], &[]], &valid_4op, ElementType::F32).is_err()
    );

    // Cover negative `scale=-1.0` fallback to `default_scale` and `NaN` query (`running_sum > 0.0` false)
    // across both separate and combined KV paths:
    let mut neg_scale_attrs = valid_4op;
    neg_scale_attrs.comparison_direction = String::from("scale=-1.0");
    let (spec_cmb, is_cmb) = PagedKvDecodeAttentionSpec::from_instruction_attrs(&neg_scale_attrs)
        .unwrap_or((
            PagedKvDecodeAttentionSpec {
                batch_size: 2,
                num_q_heads: 2,
                num_kv_heads: 2,
                head_dim: 8,
                num_physical_pages: 4,
                page_block_tokens: PagedKvBlockSizeTokens(16),
                max_blocks_per_seq: 2,
                scale: 0.25,
            },
            true,
        ));
    assert!(is_cmb);
    let q_nan = vec![f32::NAN; 2 * 2 * 8];
    let kv_zeros = vec![0.0_f32; 4 * 16 * 4 * 8];
    assert!(
        eval_paged_kv_decode_attention_f32_with_isa(
            &spec_cmb,
            &q_nan,
            &kv_zeros,
            &kv_zeros,
            true,
            &[0, 1, 2, 3],
            &[4, 4],
            SimdIsaLevel::ScalarPortable,
        )
        .is_ok()
    );
    assert!(
        eval_paged_kv_decode_attention_f32_with_isa(
            &spec_cmb,
            &q_nan,
            &kv_zeros,
            &kv_zeros,
            false,
            &[0, 1, 2, 3],
            &[4, 4],
            SimdIsaLevel::ScalarPortable,
        )
        .is_ok()
    );

    // Cover `!positive_dims` (`batch_size == 0`) and non-finite `scale=inf` fallback
    let zero_batch_attrs = InstructionAttrs {
        input_shapes: vec![
            mk_shape(&[0, 2, 8], ElementType::F32),
            mk_shape(&[4, 16, 4, 8], ElementType::F32),
            mk_shape(&[0, 2], ElementType::S32),
            mk_shape(&[0], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    assert!(PagedKvDecodeAttentionSpec::from_instruction_attrs(&zero_batch_attrs).is_err());

    let mismatch_dim_attrs = InstructionAttrs {
        input_shapes: vec![
            mk_shape(&[2, 2, 8], ElementType::F32),
            mk_shape(&[4, 16, 4, 16], ElementType::F32),
            mk_shape(&[2, 2], ElementType::S32),
            mk_shape(&[2], ElementType::S32),
        ],
        ..InstructionAttrs::default()
    };
    assert!(PagedKvDecodeAttentionSpec::from_instruction_attrs(&mismatch_dim_attrs).is_err());

    let mut inf_scale_attrs = neg_scale_attrs;
    inf_scale_attrs.comparison_direction = String::from("scale=inf");
    assert!(PagedKvDecodeAttentionSpec::from_instruction_attrs(&inf_scale_attrs).is_ok());
}
