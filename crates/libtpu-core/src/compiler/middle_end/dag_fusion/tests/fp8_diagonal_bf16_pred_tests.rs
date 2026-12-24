//! Unit tests for 1D iota diagonal dots, `FP8` converts, `BF16` FMA, and `Pred` DAGs.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_dag_fusion_iota_fp8_diagonal_bf16_fma_and_pred_guards() {
    let f4 = mk_shape(ElementType::F32, &[2, 2]);
    // Cover `simplify_algebraic_basis_and_linalg_bundles` 1D iota `Reshape`/`Convert` & `Add(iota_1d, 0)` / `Add(0, iota_1d)`,
    // `fuse_fp8_converts_and_sliced_diagonal_dots` (`DotGeneralF32 -> DiagonalExtract -> Slice`, unsliced `DiagonalExtract`,
    // `allow_sliced_diagonal_elision = false`, `V6e` vs `V4`), `promote_bf16_fma_to_f32_in_bundles` (`rhs` `Mul` + shared leaf),
    // and `Pred` constant / logic absorption in `fuse_elementwise_dags_in_bundles`:
    let i32_4 = mk_shape(ElementType::S32, &[4]);
    let i32_4x1 = mk_shape(ElementType::S32, &[4, 1]);
    let f32_4x4 = mk_shape(ElementType::F32, &[4, 4]);
    let f8_4x4 = mk_shape(ElementType::F8E4M3Fn, &[4, 4]);
    let bf16_4 = mk_shape(ElementType::Bf16, &[4]);
    let bf16_4x4 = mk_shape(ElementType::Bf16, &[4, 4]);
    let pred_4 = mk_shape(ElementType::Pred, &[4]);

    // 1. 1D iota propagation through `Convert`, `Add(iota, 0)`, `Add(0, iota)` -> `Concatenate` -> `Gather` (`DiagonalExtract`)
    let mut iota_1d_diag = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                constant_bytes: vec![0_u8; 16],
                output_shape: Some(i32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Iota,
            operand_slots: Vec::new(),
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                iota_dim: 0,
                output_shape: Some(i32_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::Convert,
            vec![2],
            3,
            vec![i32_4.clone()],
            Some(i32_4.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddS32,
            vec![3, 1],
            4,
            vec![i32_4.clone(), i32_4.clone()],
            Some(i32_4.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddS32,
            vec![1, 4],
            5,
            vec![i32_4.clone(), i32_4.clone()],
            Some(i32_4),
        ),
        mk_bundle(TpuOpCode::Reshape, vec![5], 6, Vec::new(), Some(i32_4x1)),
    ];
    let _ = simplify_algebraic_basis_and_linalg_bundles(&mut iota_1d_diag, &[6]);

    // 2. `fuse_fp8_converts_and_sliced_diagonal_dots`: sliced (`Dot -> DiagonalExtract -> Slice`) & unsliced (`Dot -> DiagonalExtract`)
    let mut diag_slice_bundles = vec![
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            10,
            vec![bf16_4x4.clone()],
            Some(f8_4x4.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![1],
            11,
            vec![bf16_4x4],
            Some(f8_4x4.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![10, 11],
            12,
            vec![f8_4x4.clone(), f8_4x4],
            Some(f32_4x4.clone()),
        ),
        mk_bundle(
            TpuOpCode::DiagonalExtract,
            vec![12],
            13,
            vec![f32_4x4.clone()],
            Some(f4.clone()),
        ),
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![13],
            output_slot: 14,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![f4.clone()],
                output_shape: Some(f4.clone()),
                slice_starts: vec![0],
                slice_limits: vec![2],
                slice_strides: vec![1],
                ..InstructionAttrs::default()
            },
        },
        // Second independent `Dot -> DiagonalExtract` without `Slice`
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![2, 3],
            15,
            vec![f32_4x4.clone(), f32_4x4.clone()],
            Some(f32_4x4),
        ),
        mk_bundle(
            TpuOpCode::DiagonalExtract,
            vec![15],
            16,
            Vec::new(),
            None, // exercises `output_shape == None` (`map_or(max_d, ...)`)
        ),
    ];
    // Also test `allow_sliced_diagonal_elision = false` on a clone first (`588:8 F`)
    let mut no_elide_clone = diag_slice_bundles.clone();
    assert!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut no_elide_clone,
            &[14, 16],
            false,
            TpuGeneration::V4,
        ) >= 2
    );
    assert!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut diag_slice_bundles,
            &[14, 16],
            true,
            TpuGeneration::V6e,
        ) >= 4
    );
    assert!(
        diag_slice_bundles
            .iter()
            .any(|b| b.opcode == TpuOpCode::SlicedDiagonalDot)
    );

    // 3. `promote_bf16_fma_to_f32_in_bundles`: `Add(c_bf16, Mul(a_bf16, a_bf16)) -> Convert(F32)` (`mul_is_lhs == false` + shared leaf `a_bf16`)
    let mut bf16_fma_rhs = vec![
        mk_bundle(
            TpuOpCode::MulF32,
            vec![0, 0],
            10,
            vec![bf16_4.clone(), bf16_4.clone()],
            Some(bf16_4.clone()),
        ),
        mk_bundle(
            TpuOpCode::SubF32,
            vec![1, 10],
            11,
            vec![bf16_4.clone(), bf16_4.clone()],
            Some(bf16_4),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![11],
            12,
            Vec::new(),
            Some(f4.clone()),
        ),
    ];
    assert_eq!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut bf16_fma_rhs,
            &[12],
            false,
            TpuGeneration::V5e,
        ),
        1
    );

    // 4. `Pred` constant (`true` & `false`) + `Pred` logic (`And`) + `F32 -> Pred` (`CompareLt`) absorbed into `Select` DAG
    let mut pred_dag = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                constant_bytes: vec![1, 1, 1, 1],
                output_shape: Some(pred_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 11,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                constant_bytes: vec![0, 0, 0, 0],
                output_shape: Some(pred_4.clone()),
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![10],
            12,
            vec![pred_4.clone()],
            Some(pred_4.clone()),
        ),
        mk_bundle(
            TpuOpCode::CompareLt,
            vec![0, 1],
            13,
            vec![f4.clone(), f4.clone()],
            Some(pred_4.clone()),
        ),
        mk_bundle(
            TpuOpCode::Or,
            vec![13, 11],
            14,
            vec![pred_4.clone(), pred_4.clone()],
            Some(pred_4.clone()),
        ),
        mk_bundle(
            TpuOpCode::And,
            vec![14, 12],
            15,
            vec![pred_4.clone(), pred_4.clone()],
            Some(pred_4.clone()),
        ),
        mk_bundle(
            TpuOpCode::Select,
            vec![15, 0, 1],
            16,
            vec![pred_4, f4.clone(), f4.clone()],
            Some(f4),
        ),
    ];
    assert!(fuse_elementwise_dags_in_bundles(&mut pred_dag, &[16]) >= 1);

    // Exercise remaining negative guards across `fuse_fp8_converts_and_sliced_diagonal_dots`,
    // `collect_bf16_fma_candidates`, and `can_absorb_producer_into_dag` (`Pred` non-logic/bad-shape):
    let f4_2 = mk_shape(ElementType::F32, &[4]);
    let p4_2 = mk_shape(ElementType::Pred, &[4]);
    let bf4_2 = mk_shape(ElementType::Bf16, &[4]);
    let fp8_22 = mk_shape(ElementType::F8E4M3Fn, &[2, 2]);
    let bf_22 = mk_shape(ElementType::Bf16, &[2, 2]);
    let f_22 = mk_shape(ElementType::F32, &[2, 2]);
    let f_32 = mk_shape(ElementType::F32, &[3, 2]);
    let f_02 = mk_shape(ElementType::F32, &[0, 2]);
    let f_20 = mk_shape(ElementType::F32, &[2, 0]);
    let mut neg_fp8_diag = vec![
        // Convert guards: 2 operands (`536 F`), 2 consumers (`537 F`), empty input_shapes (`543 F`), valid fp8 convert (slot 13)
        mk_bundle(
            TpuOpCode::Convert,
            vec![0, 1],
            10,
            vec![bf_22.clone()],
            Some(fp8_22.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            11,
            vec![bf_22.clone()],
            Some(fp8_22.clone()),
        ),
        mk_bundle(TpuOpCode::NegF32, vec![11], 90, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![11], 91, Vec::new(), None),
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            12,
            Vec::new(),
            Some(fp8_22.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            13,
            vec![bf_22.clone()],
            Some(fp8_22.clone()),
        ),
        // DotGeneralF32 guards with `fp8_convert_sources` non-empty: 1 operand (`554 F`), 1 input_shape (`555 F`)
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![13],
            14,
            vec![fp8_22.clone(), fp8_22.clone()],
            Some(f_22.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![13, 1],
            15,
            vec![fp8_22],
            Some(f_22.clone()),
        ),
        // Rank-2 dot guards (`604..622`) + DiagonalExtract empty operands (`647 F`) + Slice guards (`664..689`)
        {
            let mut d = mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                20,
                vec![f_22.clone(), f_22.clone()],
                Some(f_22.clone()),
            );
            d.attrs.dot_rhs_batch_dims = vec![0];
            d
        },
        {
            let mut d = mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                21,
                vec![f_22.clone(), f_22.clone()],
                Some(f_22.clone()),
            );
            d.attrs.dot_lhs_contracting_dims = vec![0];
            d
        },
        {
            let mut d = mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                22,
                vec![f_22.clone(), f_22.clone()],
                Some(f_22.clone()),
            );
            d.attrs.dot_lhs_contracting_dims = vec![1];
            d.attrs.dot_rhs_contracting_dims = vec![1];
            d
        },
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            23,
            vec![f4_2.clone(), f_22.clone()],
            Some(f_22.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            24,
            vec![f_22.clone(), f4_2.clone()],
            Some(f_22.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            25,
            vec![f_22.clone(), f_22.clone()],
            Some(bf_22),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            26,
            vec![f_02, f_22.clone()],
            Some(f_22.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            27,
            vec![f_22.clone(), f_20.clone()],
            Some(f_22.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            28,
            vec![f_20, f_22.clone()],
            Some(f_22.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            29,
            vec![f_22.clone(), f_32],
            Some(f_22.clone()),
        ),
        // Single-use consumers for 20..29 so `use_counts == Some(&1)` is reached!
        mk_bundle(TpuOpCode::NegF32, vec![20], 120, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![21], 121, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![22], 122, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![23], 123, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![24], 124, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![25], 125, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![26], 126, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![27], 127, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![28], 128, Vec::new(), None),
        mk_bundle(TpuOpCode::NegF32, vec![29], 129, Vec::new(), None),
        // Empty-operand DiagonalExtract (`647 F`)
        mk_bundle(TpuOpCode::DiagonalExtract, Vec::new(), 30, Vec::new(), None),
        // Valid dot -> DiagonalExtract -> empty Slice (`lim == st`, `689 F -> 692`) + multi-use/live-out Slice guards (`664..669`)
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![0, 1],
            31,
            vec![f_22.clone(), f_22.clone()],
            Some(f_22),
        ),
        mk_bundle(TpuOpCode::DiagonalExtract, vec![31], 32, Vec::new(), None),
        {
            let mut sl0 = mk_bundle(TpuOpCode::Slice, vec![32], 33, Vec::new(), None);
            sl0.attrs.slice_starts = vec![1];
            sl0.attrs.slice_limits = vec![1];
            sl0
        },
        mk_bundle(TpuOpCode::Slice, vec![0, 1], 34, Vec::new(), None),
        {
            let mut sl_bad_lim = mk_bundle(TpuOpCode::Slice, vec![0], 35, Vec::new(), None);
            sl_bad_lim.attrs.slice_starts = vec![0];
            sl_bad_lim
        },
        {
            let mut sl_live_diag = mk_bundle(TpuOpCode::Slice, vec![36], 37, Vec::new(), None);
            sl_live_diag.attrs.slice_starts = vec![0];
            sl_live_diag.attrs.slice_limits = vec![1];
            sl_live_diag
        },
    ];
    let _ = fuse_fp8_converts_and_sliced_diagonal_dots(
        &mut neg_fp8_diag,
        &[33, 36, 37, 90, 91],
        true,
        TpuGeneration::V5e,
    );

    // `collect_bf16_fma_candidates` negative guards (`798..845`)
    let mut fma_guards = vec![
        // 2-operand Convert (`798 T`)
        mk_bundle(
            TpuOpCode::Convert,
            vec![0, 1],
            10,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        // External param `add_slot` (`811 F`)
        mk_bundle(
            TpuOpCode::Convert,
            vec![99],
            11,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        // Multi-use `add_slot` (`808 T1`) and live-out `add_slot` (`808 T2`)
        mk_bundle(
            TpuOpCode::AddF32,
            vec![0, 1],
            12,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![12],
            13,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(TpuOpCode::NegF32, vec![12], 14, Vec::new(), None),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![0, 1],
            15,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![15],
            16,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        // `add_idx >= conv_idx` (`814 T1`)
        mk_bundle(
            TpuOpCode::Convert,
            vec![18],
            17,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![0, 1],
            18,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        // Non-Add/Sub (`820 T`), 1-op Add (`821 T`), F32 Add (`822 T`)
        mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            19,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![19],
            20,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![0],
            21,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![21],
            22,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![0, 1],
            23,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![23],
            24,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        // `cand_s` guards (`833..845`): multi-use mul, live-out mul, `m_idx > add_idx`, non-Mul, 1-op Mul, F32 Mul
        mk_bundle(
            TpuOpCode::MulF32,
            vec![0, 1],
            30,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(TpuOpCode::NegF32, vec![30], 31, Vec::new(), None),
        mk_bundle(
            TpuOpCode::MulF32,
            vec![0, 1],
            32,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![30, 32],
            33,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![33],
            34,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![36, 0],
            35,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::MulF32,
            vec![0, 1],
            36,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![35],
            37,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            38,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::MulF32,
            vec![0],
            39,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![38, 39],
            40,
            Vec::new(),
            Some(bf4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![40],
            41,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::MulF32,
            vec![0, 1],
            42,
            Vec::new(),
            Some(f4_2.clone()),
        ),
        mk_bundle(TpuOpCode::AddF32, vec![42, 0], 43, Vec::new(), Some(bf4_2)),
        mk_bundle(
            TpuOpCode::Convert,
            vec![43],
            44,
            Vec::new(),
            Some(f4_2.clone()),
        ),
    ];
    let _ = promote_bf16_fma_to_f32_in_bundles(&mut fma_guards, &[15, 32, 34, 37, 41, 44]);

    // `Pred` producer with unknown operand shapes (`1597 F`) and non-cmp/non-logic `Pred` producer (`1601 F -> 1609`)
    let mut pred_bad = vec![
        mk_bundle(
            TpuOpCode::CompareLt,
            vec![0, 1],
            10,
            Vec::new(),
            Some(p4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            11,
            vec![f4_2.clone()],
            Some(p4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Select,
            vec![10, 0, 1],
            12,
            vec![p4_2.clone(), f4_2.clone(), f4_2.clone()],
            Some(f4_2.clone()),
        ),
        mk_bundle(
            TpuOpCode::Select,
            vec![11, 12, 1],
            13,
            vec![p4_2, f4_2.clone(), f4_2.clone()],
            Some(f4_2),
        ),
    ];
    let _ = fuse_elementwise_dags_in_bundles(&mut pred_bad, &[13]);

    // Cover `fp8_convert_sources` missing `input_shapes` (`543 F`) and malformed `DotGeneralF32`
    // operand/shape arity (`553 F`, `554 F`).
    let fp8_sh = Shape {
        element_type: ElementType::F8E4M3Fn,
        dims: vec![4, 4],
        dynamic_dims: vec![false, false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(2),
    };
    let f32_4x4 = Shape {
        element_type: ElementType::F32,
        dims: vec![4, 4],
        dynamic_dims: vec![false, false],
        layout: crate::types::MemoryLayout::default_tpu_tiled(2),
    };
    let mut fp8_edges = vec![
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            10,
            Vec::new(),
            Some(fp8_sh.clone()),
        ),
        mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            11,
            vec![f32_4x4.clone()],
            Some(fp8_sh.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![10],
            12,
            vec![fp8_sh.clone()],
            Some(f32_4x4.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![11, 1],
            13,
            vec![fp8_sh],
            Some(f32_4x4),
        ),
    ];
    assert_eq!(
        fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut fp8_edges,
            &[12, 13],
            false,
            TpuGeneration::V5e,
        ),
        0
    );
}
