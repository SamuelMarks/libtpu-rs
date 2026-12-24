//! Unit tests for optimization barriers, constant indices, `DynamicGather`, and `Select` max.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises `OptimizationBarrier` peeling, `S32`/`S64`/splat/`BroadcastInDim`/`Concatenate` constant index decoding, `Slice`/`DynamicSlice`/`Gather` 4D window extraction,
///
/// `fold_single_consumer_4d_slices` fallback arms, and `Select(mask, ReduceMax, 0.0)` unwrapping.
#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_flash_attention_fusion_barrier_const_indices_dynamic_gather_and_select_max() {
    let mk_sh = |et: ElementType, dims: &[i64]| -> Shape {
        Shape {
            element_type: et,
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
            dims: dims.to_vec(),
        }
    };
    let mk_b = |op: TpuOpCode,
                ops: &[usize],
                out: usize,
                attrs: InstructionAttrs|
     -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: op,
            operand_slots: ops.to_vec(),
            output_slot: out,
            sync_flag_id: 0,
            attrs,
        }
    };
    let mk_const_f32 = |out: usize, v: f32| -> TpuInstructionBundle {
        mk_b(
            TpuOpCode::Constant,
            &[],
            out,
            InstructionAttrs {
                constant_bytes: v.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::F32, &[1])),
                ..InstructionAttrs::default()
            },
        )
    };

    // 1. `peel_identity` with `CustomCall` ("OptimizationBarrier" vs non-barrier target)
    let barrier_bundles = vec![
        mk_const_f32(1, 1.0),
        mk_b(
            TpuOpCode::CustomCall,
            &[1],
            2,
            InstructionAttrs {
                custom_call_target: String::from("OptimizationBarrier"),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::CustomCall,
            &[1],
            3,
            InstructionAttrs {
                custom_call_target: String::from("OtherCustomTarget"),
                ..InstructionAttrs::default()
            },
        ),
    ];
    let b_idx = BundleDefIndex::new(&barrier_bundles);
    assert_eq!(b_idx.peel_identity(2), 1);
    assert_eq!(b_idx.peel_identity(3), 3);

    // 2. `decode_const_nonneg_indices` across S64, S32, splat, BroadcastInDim, Concatenate, cyclic, and invalid cases
    let mut s64_bytes = Vec::with_capacity(16);
    s64_bytes.extend_from_slice(&3_i64.to_le_bytes());
    s64_bytes.extend_from_slice(&(-2_i64).to_le_bytes());
    let mut s32_pair_bytes = Vec::with_capacity(8);
    s32_pair_bytes.extend_from_slice(&1_i32.to_le_bytes());
    s32_pair_bytes.extend_from_slice(&(-4_i32).to_le_bytes());

    let const_bundles = vec![
        mk_b(TpuOpCode::NegF32, &[0], 10, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Constant,
            &[],
            11,
            InstructionAttrs {
                constant_bytes: s64_bytes,
                output_shape: Some(mk_sh(ElementType::S64, &[2])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            12,
            InstructionAttrs {
                constant_bytes: Vec::new(),
                output_shape: Some(mk_sh(ElementType::S64, &[0])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            13,
            InstructionAttrs {
                constant_bytes: vec![1, 2, 3],
                output_shape: Some(mk_sh(ElementType::S64, &[1])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            14,
            InstructionAttrs {
                constant_bytes: s32_pair_bytes.clone(),
                output_shape: None,
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            15,
            InstructionAttrs {
                constant_bytes: Vec::new(),
                output_shape: Some(mk_sh(ElementType::S32, &[0])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            16,
            InstructionAttrs {
                constant_bytes: vec![1, 2],
                output_shape: Some(mk_sh(ElementType::S32, &[1])),
                ..InstructionAttrs::default()
            },
        ),
        mk_const_f32(17, 1.0),
        mk_b(TpuOpCode::Identity, &[18], 18, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Constant,
            &[],
            19,
            InstructionAttrs {
                constant_bytes: 5_i32.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::S32, &[32])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            20,
            InstructionAttrs {
                constant_bytes: 5_i32.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::S32, &[2])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::Reshape, &[], 21, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[999],
            22,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[11],
            23,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::S64, &[2])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Reshape,
            &[100],
            24,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::S32, &[1])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[100],
            25,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::S32, &[32])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::BroadcastInDim,
            &[100],
            26,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::S32, &[2])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::Concatenate, &[], 27, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Concatenate,
            &[100, 999],
            28,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Concatenate,
            &[100, 101],
            29,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            100,
            InstructionAttrs {
                constant_bytes: 1_i32.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::S32, &[1])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            101,
            InstructionAttrs {
                constant_bytes: 2_i32.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::S32, &[1])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            102,
            InstructionAttrs {
                constant_bytes: 28_i32.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::S32, &[1])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            103,
            InstructionAttrs {
                constant_bytes: 0_i32.to_le_bytes().to_vec(),
                output_shape: Some(mk_sh(ElementType::S32, &[1])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Constant,
            &[],
            110,
            InstructionAttrs {
                constant_bytes: s32_pair_bytes,
                output_shape: Some(mk_sh(ElementType::S32, &[2])),
                ..InstructionAttrs::default()
            },
        ),
    ];
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 999),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 10),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 11),
        Some(vec![3, 0])
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 12),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 13),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 14),
        Some(vec![1, 0])
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 15),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 16),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 17),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 18),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 19),
        Some(vec![5])
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 20),
        Some(vec![5, 5])
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 21),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 22),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 23),
        Some(vec![3, 0])
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 24),
        Some(vec![1])
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 25),
        Some(vec![1])
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 26),
        Some(vec![1, 1])
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 27),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 28),
        None
    );
    assert_eq!(
        FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 29),
        Some(vec![1, 2])
    );

    // 3. `extract_4d_consumer_window` across `Slice`, `DynamicSlice`, `Gather`, and fallback opcodes
    let fa_dims = [2_usize, 8, 32, 16];
    for bad_sl in vec![
        mk_b(TpuOpCode::Slice, &[1, 2], 50, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Slice,
            &[1],
            50,
            InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![1, 1, 8, 4],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[1],
            50,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[1],
            50,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 8, 4],
                slice_strides: vec![1, 2, 1, 1],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[1],
            50,
            InstructionAttrs {
                slice_starts: vec![0, 0, 8, 0],
                slice_limits: vec![1, 1, 8, 4],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::DynamicSlice,
            &[1, 100],
            50,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::DynamicSlice,
            &[1, 100, 101, 102, 103],
            50,
            InstructionAttrs::default(),
        ),
        mk_b(
            TpuOpCode::DynamicSlice,
            &[1, 100, 101, 102, 103],
            50,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::DynamicSlice,
            &[1, 100, 101, 102, 103],
            50,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[0, 1, 8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::DynamicSlice,
            &[1, 100, 101, 102, 103],
            50,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[99, 1, 8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::DynamicSlice,
            &[1, 999, 101, 102, 103],
            50,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[1, 1, 8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::Gather, &[1], 50, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            50,
            InstructionAttrs {
                gather_operand_batching_dims: vec![0],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            50,
            InstructionAttrs {
                gather_slice_sizes: vec![1, 1],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            50,
            InstructionAttrs {
                gather_slice_sizes: vec![1, 1, 8, 4],
                gather_offset_dims: vec![1, 0],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            50,
            InstructionAttrs {
                gather_slice_sizes: vec![1, 1, 8, 4],
                gather_offset_dims: vec![0, 1],
                output_shape: None,
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Gather,
            &[1, 999],
            50,
            InstructionAttrs {
                gather_slice_sizes: vec![1, 1, 8, 4],
                gather_offset_dims: vec![0, 1],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            50,
            InstructionAttrs {
                gather_slice_sizes: vec![1, 1, 8, 4],
                gather_offset_dims: vec![0, 1],
                gather_start_index_map: vec![0, 1, 2],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            50,
            InstructionAttrs {
                gather_slice_sizes: vec![0, 1, 8, 4],
                gather_offset_dims: vec![0, 1],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            50,
            InstructionAttrs {
                gather_slice_sizes: vec![99, 1, 8, 4],
                gather_offset_dims: vec![0, 1],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            50,
            InstructionAttrs {
                gather_slice_sizes: vec![1, 1, 8, 4],
                gather_offset_dims: vec![0, 1],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 5])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::NegF32, &[1], 50, InstructionAttrs::default()),
    ] {
        assert!(
            FlashAttentionPatternFusionPass::extract_4d_consumer_window(
                &const_bundles,
                fa_dims,
                &bad_sl,
            )
            .is_none()
        );
    }

    let valid_dyn_sl = mk_b(
        TpuOpCode::DynamicSlice,
        &[1, 100, 101, 102, 103],
        51,
        InstructionAttrs {
            output_shape: Some(mk_sh(ElementType::F32, &[1, 1, 8, 4])),
            ..InstructionAttrs::default()
        },
    );
    let dyn_win = FlashAttentionPatternFusionPass::extract_4d_consumer_window(
        &const_bundles,
        fa_dims,
        &valid_dyn_sl,
    );
    assert_eq!(
        dyn_win.map(|(s, l, _, _, slot)| (s, l, slot)),
        Some((vec![1, 2, 24, 0], vec![2, 3, 32, 4], 51))
    );

    let valid_gather = mk_b(
        TpuOpCode::Gather,
        &[1, 110],
        52,
        InstructionAttrs {
            gather_slice_sizes: vec![1, 1, 8, 4],
            gather_offset_dims: vec![0, 1],
            output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
            ..InstructionAttrs::default()
        },
    );
    let gather_win = FlashAttentionPatternFusionPass::extract_4d_consumer_window(
        &const_bundles,
        fa_dims,
        &valid_gather,
    );
    assert_eq!(
        gather_win.map(|(s, l, _, _, slot)| (s, l, slot)),
        Some((vec![1, 0, 0, 0], vec![2, 1, 8, 4], 52))
    );

    // 4. `fold_single_consumer_4d_slices` missing branches (`897 F`, `899 F`, `911 F`, `932 F`, `933 F`, `940 F`, `955 F`)
    let fa_attr = FlashAttentionFusionAttr {
        batch_size: 2,
        num_q_heads: 8,
        num_kv_heads: 2,
        gqa_ratio: GqaHeadRatio(4),
        q_seq_len: 32,
        kv_seq_len: 32,
        head_dim: 16,
        scale_bits: 0.25_f32.to_bits(),
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: false,
    };
    let mut fold_edges = vec![
        // (a) Single consumer is `NegF32` (not Slice/DynamicSlice/Gather -> `899 F`, `897 F`, `906 continue`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            10,
            InstructionAttrs {
                flash_attention: Some(fa_attr),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::NegF32, &[10], 11, InstructionAttrs::default()),
        // (b) Single consumer is non-unit-stride `Slice` (`extract_4d_consumer_window == None` -> `911 F`, `986`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            20,
            InstructionAttrs {
                flash_attention: Some(fa_attr),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[20],
            21,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 8, 4],
                slice_strides: vec![1, 2, 1, 1],
                ..InstructionAttrs::default()
            },
        ),
        // (c) `cur_out_slot` (`31`) IS live-out (`932 F`, `985`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            30,
            InstructionAttrs {
                flash_attention: Some(fa_attr),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[30],
            31,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 8, 4],
                ..InstructionAttrs::default()
            },
        ),
        // (d) `cur_out_slot` (`41`) is non-live-out with 2 consumers (`932 T`, `933 F`, `985`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            40,
            InstructionAttrs {
                flash_attention: Some(fa_attr),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[40],
            41,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 8, 4],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::AddF32,
            &[41, 41],
            42,
            InstructionAttrs::default(),
        ),
        // (e) Unrelated `Reshape(&[0])` (`940 F`) + non-unit-stride secondary `Slice(&[51])` (`955 F`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            50,
            InstructionAttrs {
                flash_attention: Some(fa_attr),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[50],
            51,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 16, 8],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::Reshape, &[0], 58, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Slice,
            &[51],
            52,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 8, 4],
                slice_strides: vec![1, 1, 2, 1],
                ..InstructionAttrs::default()
            },
        ),
        // (f) `Reshape(&[61], 62)` whose output slot `62` has 2 uses (`use_counts == Some(2)` -> `998 F`)
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            60,
            InstructionAttrs {
                flash_attention: Some(fa_attr),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[60],
            61,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 8, 4],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(TpuOpCode::Reshape, &[61], 62, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::AddF32,
            &[62, 62],
            63,
            InstructionAttrs::default(),
        ),
    ];
    FlashAttentionPatternFusionPass::fold_single_consumer_4d_slices(
        &mut fold_edges,
        &[11, 21, 31, 42, 52, 58, 63],
    );
    assert!(
        fold_edges
            .first()
            .is_some_and(|b| b.attrs.slice_limits.is_empty())
    );

    // 5. `Select(cond, ReduceMax, f_slot)` around `ReduceMax` in `try_match_at_dot2` (`1110..1125`)
    let build_select_max_sdpa = |sel_ops: &[usize]| -> Vec<TpuInstructionBundle> {
        vec![
            mk_const_f32(10, 0.0),
            mk_const_f32(11, 1.0),
            mk_b(
                TpuOpCode::DotGeneralF32,
                &[0, 1],
                12,
                InstructionAttrs {
                    dot_lhs_contracting_dims: vec![1],
                    dot_rhs_contracting_dims: vec![1],
                    input_shapes: vec![
                        mk_sh(ElementType::F32, &[4, 8]),
                        mk_sh(ElementType::F32, &[4, 8]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F32, &[4, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::ReduceMax,
                &[12],
                13,
                InstructionAttrs {
                    reduce_dims: vec![1],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::Select, sel_ops, 14, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::SubF32,
                &[12, 14],
                15,
                InstructionAttrs::default(),
            ),
            mk_b(TpuOpCode::ExpF32, &[15], 16, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::ReduceSumF32,
                &[16],
                17,
                InstructionAttrs {
                    reduce_dims: vec![1],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::DivF32,
                &[16, 17],
                18,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::DotGeneralF32,
                &[18, 2],
                19,
                InstructionAttrs {
                    dot_lhs_contracting_dims: vec![1],
                    dot_rhs_contracting_dims: vec![0],
                    input_shapes: vec![
                        mk_sh(ElementType::F32, &[4, 4]),
                        mk_sh(ElementType::F32, &[4, 8]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F32, &[4, 8])),
                    ..InstructionAttrs::default()
                },
            ),
        ]
    };

    let mut bad_arity = build_select_max_sdpa(&[3, 13]);
    assert_eq!(
        FlashAttentionPatternFusionPass
            .fuse_instruction_bundles_with_options(&mut bad_arity, &[19], 16_384, false)
            .fused_attention_ops,
        0
    );
    let mut nonzero_false = build_select_max_sdpa(&[3, 13, 11]);
    assert_eq!(
        FlashAttentionPatternFusionPass
            .fuse_instruction_bundles_with_options(&mut nonzero_false, &[19], 16_384, false)
            .fused_attention_ops,
        0
    );
    let mut zero_false = build_select_max_sdpa(&[3, 13, 10]);
    assert_eq!(
        FlashAttentionPatternFusionPass
            .fuse_instruction_bundles_with_options(&mut zero_false, &[19], 16_384, false)
            .fused_attention_ops,
        1
    );

    // Cover `compose_secondary_4d_consumer_window` (non-`Slice` `Gather` success + failure + short starts/limits)
    let idx_zero_b = mk_b(
        TpuOpCode::Constant,
        &[],
        50,
        InstructionAttrs {
            output_shape: Some(mk_sh(ElementType::S32, &[2])),
            constant_bytes: vec![0_u8; 8],
            ..InstructionAttrs::default()
        },
    );
    let gather_2nd = mk_b(
        TpuOpCode::Gather,
        &[51, 50],
        52,
        InstructionAttrs {
            gather_slice_sizes: vec![1, 1, 16, 4],
            gather_offset_dims: vec![0, 1],
            gather_start_index_map: vec![0, 1],
            output_shape: Some(mk_sh(ElementType::F32, &[16, 4])),
            ..InstructionAttrs::default()
        },
    );
    for (bad_s, bad_l) in [
        (&[][..], &[2_usize, 8, 16, 4][..]),
        (&[0_usize, 0, 0, 0][..], &[][..]),
        (&[0_usize][..], &[2_usize, 8, 16, 4][..]),
        (&[0_usize, 0, 0, 0][..], &[2_usize][..]),
        (&[0_usize, 0][..], &[2_usize, 8, 16, 4][..]),
        (&[0_usize, 0, 0, 0][..], &[2_usize, 8][..]),
        (&[0_usize, 0, 0][..], &[2_usize, 8, 16, 4][..]),
        (&[0_usize, 0, 0, 0][..], &[2_usize, 8, 16][..]),
    ] {
        assert!(
            FlashAttentionPatternFusionPass::compose_secondary_4d_consumer_window(
                std::slice::from_ref(&idx_zero_b),
                bad_s,
                bad_l,
                &gather_2nd,
            )
            .is_none()
        );
    }
    assert!(
        FlashAttentionPatternFusionPass::compose_secondary_4d_consumer_window(
            &[],
            &[0, 0, 0, 0],
            &[2, 8, 16, 4],
            &gather_2nd,
        )
        .is_none()
    );
    let mut slice_then_gather = vec![
        idx_zero_b,
        mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            49,
            InstructionAttrs {
                flash_attention: Some(FlashAttentionFusionAttr {
                    batch_size: 2,
                    num_q_heads: 8,
                    num_kv_heads: 2,
                    gqa_ratio: GqaHeadRatio(4),
                    q_seq_len: 256,
                    kv_seq_len: 256,
                    head_dim: 64,
                    scale_bits: 0.125_f32.to_bits(),
                    mask_kind: AttentionMaskKind::CausalLowerTriangular,
                    quantize_probs_bf16: true,
                }),
                output_shape: Some(mk_sh(ElementType::F32, &[2, 8, 256, 64])),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::Slice,
            &[49],
            51,
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![2, 8, 16, 4],
                slice_strides: vec![1, 1, 1, 1],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 8, 16, 4])),
                ..InstructionAttrs::default()
            },
        ),
        gather_2nd,
    ];
    FlashAttentionPatternFusionPass::fold_single_consumer_4d_slices(&mut slice_then_gather, &[52]);
    assert_eq!(
        slice_then_gather
            .get(1)
            .map(|b| b.attrs.slice_limits.as_slice()),
        Some(&[1_usize, 1, 16, 4][..])
    );
}
