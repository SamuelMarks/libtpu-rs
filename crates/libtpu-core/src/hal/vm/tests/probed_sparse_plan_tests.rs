//! Unit tests for demand-driven probed `SparseCore` step plans and `BF16`/`MX` guards.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_probed_sparse_step_plan_and_bcast_passthrough_branches() -> LibTpuResult<()> {
    use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;

    let mut vm = TpuCoreVmState::new();

    // 1. Size-preserving ascending `BroadcastInDim` zero-copy passthrough + rejection branches
    let sh_2x2 = make_shape(ElementType::F32, &[2, 2]);
    let sh_1x2x2 = make_shape(ElementType::F32, &[1, 2, 2]);
    let mut b_asc = make_bundle(TpuOpCode::BroadcastInDim, &[0], 1);
    b_asc.attrs.broadcast_dims = vec![1, 2];
    b_asc.attrs.input_shapes = vec![sh_2x2];
    b_asc.attrs.output_shape = Some(sh_1x2x2.clone());
    let mut b_desc = b_asc.clone();
    b_desc.attrs.broadcast_dims = vec![2, 1];
    b_desc.output_slot = 2;
    let mut b_et_mismatch = b_asc.clone();
    b_et_mismatch.attrs.output_shape = Some(make_shape(ElementType::S32, &[1, 2, 2]));
    b_et_mismatch.output_slot = 3;
    let raw_4f = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<u8>>();
    let prog_bcast = make_program(vec![b_asc, b_desc, b_et_mismatch], vec![1], vec![sh_1x2x2]);
    let outs_bcast = vm.execute_compiled_program_borrowed_slices(&prog_bcast, &[&raw_4f], 1)?;
    assert_eq!(outs_bcast.first(), Some(&raw_4f));

    // 2. Full `ProbedSparseStepPlan` execution (`k_rows > 0`, `k_rows == 0`, bloom collision, OOB errors)
    let rows = 64_usize;
    let width = 4_usize;
    let n_ids = 32_usize;
    let tbl_sh = make_shape(ElementType::F32, &[64, 4]);
    let ids_sh = make_shape(ElementType::S32, &[32, 1]);
    let step_sh = make_shape(ElementType::F32, &[32, 4]);
    let probe_sh = make_shape(ElementType::S32, &[2]);
    let scalar_sh = make_shape(ElementType::F32, &[1]);
    let out_sh = make_shape(ElementType::F32, &[2, 4]);

    let mut g_b = make_bundle(TpuOpCode::Gather, &[1, 2], 6);
    g_b.attrs.input_shapes = vec![tbl_sh.clone(), ids_sh.clone()];
    g_b.attrs.output_shape = Some(step_sh.clone());
    g_b.attrs.collapsed_slice_dims = vec![0];
    g_b.attrs.gather_start_index_map = vec![0];
    g_b.attrs.gather_slice_sizes = vec![1, width];

    let dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(1),
        ops: vec![
            FusedMicroInstruction {
                opcode: TpuOpCode::AddF32,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::MulF32,
                dst_reg: 0,
                src0: FusedOperandSource::LocalReg(0),
                src1: FusedOperandSource::ExternalInput(2),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
        ],
        num_local_regs: 1,
        output_reg: 0,
        output_elems: n_ids * width,
        external_strides: vec![
            FusedExternalInputStride::contiguous(n_ids * width),
            FusedExternalInputStride::contiguous(n_ids * width),
            FusedExternalInputStride {
                repeat_inner: 1,
                mod_len: 1,
            },
        ],
    };
    let mut step_b = make_bundle(TpuOpCode::FusedElementwise, &[6, 3, 5], 7);
    step_b.attrs.input_shapes = vec![step_sh.clone(), step_sh.clone(), scalar_sh];
    step_b.attrs.output_shape = Some(step_sh.clone());
    step_b.attrs.fused_dag = Some(dag);

    let sc_attr = SparseCoreEmbeddingUpdateAttr {
        table_rows: rows,
        feature_width: width,
        scatter_overwrite: false,
        has_probe_gather: true,
        probe_col_start: 0,
        probe_col_limit: width,
        probe_col_stride: 1,
    };
    let mut sc_b = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 2, 7, 4], 8);
    sc_b.attrs.input_shapes = vec![tbl_sh, ids_sh, step_sh, probe_sh];
    sc_b.attrs.output_shape = Some(out_sh.clone());
    sc_b.attrs.sparsecore_embedding_update = Some(Box::new(sc_attr.clone()));

    let prog_sc = make_program(
        vec![g_b.clone(), step_b.clone(), sc_b.clone()],
        vec![8],
        vec![out_sh],
    );
    let tbl_bytes: Vec<u8> = (0_u16..256_u16)
        .flat_map(|i| f32::from(i).to_le_bytes())
        .collect();
    let acc_bytes: Vec<u8> = (0_u16..256_u16)
        .flat_map(|i| (f32::from(i) * 0.5).to_le_bytes())
        .collect();
    let ids_match: Vec<u8> = (0..32_i32).flat_map(i32::to_le_bytes).collect();
    let grad_bytes: Vec<u8> = (0_u16..128_u16)
        .flat_map(|i| (f32::from(i) * 0.25).to_le_bytes())
        .collect();
    let probe_match: Vec<u8> = [3_i32, 17_i32]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let scale_bytes = 2.0_f32.to_le_bytes().to_vec();

    let outs_match = vm.execute_compiled_program_borrowed_slices(
        &prog_sc,
        &[
            &tbl_bytes,
            &acc_bytes,
            &ids_match,
            &grad_bytes,
            &probe_match,
            &scale_bytes,
        ],
        1,
    )?;
    assert_eq!(outs_match.first().map(Vec::len), Some(2 * width * 4));

    // Disjoint `probe_ids` (`k_rows == 0`, including bloom hash collision across `0..63`)
    let ids_low: Vec<u8> = (0..32_i32).flat_map(i32::to_le_bytes).collect();
    let probe_disjoint: Vec<u8> = [48_i32, 63_i32]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let outs_disjoint = vm.execute_compiled_program_borrowed_slices(
        &prog_sc,
        &[
            &tbl_bytes,
            &acc_bytes,
            &ids_low,
            &grad_bytes,
            &probe_disjoint,
            &scale_bytes,
        ],
        1,
    )?;
    assert_eq!(outs_disjoint.first().map(Vec::len), Some(2 * width * 4));

    // Out-of-bounds scatter ID (`99 >= 64`) must still fail upfront
    let mut ids_oob = ids_match.clone();
    ids_oob
        .get_mut(0..4)
        .into_iter()
        .for_each(|s| s.copy_from_slice(&99_i32.to_le_bytes()));
    assert!(
        vm.execute_compiled_program_borrowed_slices(
            &prog_sc,
            &[
                &tbl_bytes,
                &acc_bytes,
                &ids_oob,
                &grad_bytes,
                &probe_match,
                &scale_bytes
            ],
            1,
        )
        .is_err()
    );

    // 3. Exercise `compute_borrowed_exec_plan` rejection guards for `ProbedSparseStepPlan`
    let mut sc_no_attr = sc_b.clone();
    sc_no_attr.attrs.sparsecore_embedding_update = None;
    let mut sc_unprobed = sc_b.clone();
    sc_unprobed.attrs.sparsecore_embedding_update = Some(Box::new(SparseCoreEmbeddingUpdateAttr {
        has_probe_gather: false,
        ..sc_attr
    }));
    let mut sc_zero_w = sc_b.clone();
    sc_zero_w.attrs.sparsecore_embedding_update = Some(Box::new(SparseCoreEmbeddingUpdateAttr {
        feature_width: 0,
        ..sc_attr
    }));
    let mut sc_param_step = sc_b.clone();
    sc_param_step.operand_slots = vec![0, 2, 3, 4];
    let mut sc_short_ops = sc_b.clone();
    sc_short_ops.operand_slots = vec![0, 2];
    let mut step_non_fused = step_b.clone();
    step_non_fused.opcode = TpuOpCode::NegF32;
    step_non_fused.output_slot = 9;
    let mut sc_non_fused = sc_b.clone();
    sc_non_fused.operand_slots = vec![0, 2, 9, 4];
    let mut step_no_dag = step_b.clone();
    step_no_dag.attrs.fused_dag = None;
    step_no_dag.output_slot = 10;
    let mut sc_no_dag = sc_b.clone();
    sc_no_dag.operand_slots = vec![0, 2, 10, 4];
    let mut step_unaligned = step_b.clone();
    if let Some(ref mut d) = step_unaligned.attrs.fused_dag {
        d.output_elems = 129;
    }
    step_unaligned.output_slot = 11;
    let mut sc_unaligned = sc_b.clone();
    sc_unaligned.operand_slots = vec![0, 2, 11, 4];
    let mut step_small = step_b.clone();
    if let Some(ref mut d) = step_small.attrs.fused_dag {
        d.output_elems = 16;
    }
    step_small.output_slot = 12;
    let mut sc_small = sc_b.clone();
    sc_small.operand_slots = vec![0, 2, 12, 4];
    let mut g_bad_op = g_b;
    g_bad_op.attrs.gather_operand_batching_dims = vec![0];
    let guard_prog = make_program(
        vec![
            g_bad_op,
            step_b,
            sc_no_attr,
            sc_unprobed,
            sc_zero_w,
            sc_param_step,
            sc_short_ops,
            step_non_fused,
            sc_non_fused,
            step_no_dag,
            sc_no_dag,
            step_unaligned,
            sc_unaligned,
            step_small,
            sc_small,
            sc_b,
        ],
        vec![7, 8],
        vec![
            make_shape(ElementType::F32, &[32, 4]),
            make_shape(ElementType::F32, &[2, 4]),
        ],
    );
    let (_, _, def_m, plans) = TpuCoreVmState::compute_borrowed_exec_plan(&guard_prog, 6, 20);
    assert!(plans.is_empty());
    assert!(def_m.iter().all(|&b| !b));
    Ok(())
}

/// Exercises all remaining guard and fallback arms of `eval_probed_sparse_step_plan` and
/// `compute_borrowed_exec_plan`.
#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_probed_sparse_step_plan_and_borrowed_exec_plan_exhaustive_guards() -> LibTpuResult<()> {
    use crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr;

    let width = 4_usize;
    let n_ids = 32_usize;
    let sc_attr = SparseCoreEmbeddingUpdateAttr {
        table_rows: 64,
        feature_width: width,
        scatter_overwrite: false,
        has_probe_gather: true,
        probe_col_start: 0,
        probe_col_limit: width,
        probe_col_stride: 1,
    };

    // 1. Direct `eval_probed_sparse_step_plan` with `output_shape = None`, `fused_dag = None` (`6642 F`, `6649 F`)
    let mut bare_step = make_bundle(TpuOpCode::NegF32, &[0], 1);
    bare_step.attrs.output_shape = None;
    bare_step.attrs.fused_dag = None;
    let bare_prog = make_program(vec![bare_step], vec![1], Vec::new());
    let bare_plan = ProbedSparseStepPlan {
        sc_b_idx: 0,
        step_b_idx: 0,
        deferred_gathers: Vec::new(),
        width,
    };
    let ids_1 = 0_i32.to_le_bytes();
    let tbl_short: [u8; 0] = [];
    let reg_borrowed = vec![std::borrow::Cow::Borrowed(&tbl_short[..])];
    let direct_out = TpuCoreVmState::eval_probed_sparse_step_plan(
        &bare_prog,
        &bare_plan,
        &sc_attr,
        ElementType::S32,
        ElementType::S32,
        &[&tbl_short, &ids_1, &tbl_short, &ids_1],
        &reg_borrowed,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(direct_out.len(), width * 4);

    // 2. End-to-end execution with `repeat_inner != 1` scalar stride (`6653 F`) and empty `acc`/`grad` slices (`6680 None`, `6703 None`)
    let mut g_base = make_bundle(TpuOpCode::Gather, &[1, 2], 6);
    g_base.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[64, 4]),
        make_shape(ElementType::S32, &[32, 1]),
    ];
    g_base.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));
    g_base.attrs.collapsed_slice_dims = vec![0];
    g_base.attrs.gather_start_index_map = vec![0];
    g_base.attrs.gather_slice_sizes = vec![1, width];

    let base_dag = FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(2),
        ops: vec![
            FusedMicroInstruction {
                opcode: TpuOpCode::AddF32,
                dst_reg: 0,
                src0: FusedOperandSource::ExternalInput(0),
                src1: FusedOperandSource::ExternalInput(1),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
            FusedMicroInstruction {
                opcode: TpuOpCode::MulF32,
                dst_reg: 0,
                src0: FusedOperandSource::LocalReg(0),
                src1: FusedOperandSource::ExternalInput(2),
                src2: FusedOperandSource::InlineConstF32(0),
                cmp_dir: 0,
            },
        ],
        num_local_regs: 1,
        output_reg: 0,
        output_elems: n_ids * width,
        external_strides: vec![
            FusedExternalInputStride::contiguous(n_ids * width),
            FusedExternalInputStride::contiguous(n_ids * width),
            FusedExternalInputStride {
                repeat_inner: 2,
                mod_len: 1,
            },
        ],
    };
    let mut step_base = make_bundle(TpuOpCode::FusedElementwise, &[6, 3, 5], 7);
    step_base.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[32, 4]),
        make_shape(ElementType::F32, &[32, 4]),
        make_shape(ElementType::F32, &[1]),
    ];
    step_base.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));
    step_base.attrs.fused_dag = Some(base_dag.clone());

    let mut sc_base = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 2, 7, 4], 8);
    sc_base.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[64, 4]),
        make_shape(ElementType::S32, &[32, 1]),
        make_shape(ElementType::F32, &[32, 4]),
        make_shape(ElementType::S32, &[2]),
    ];
    sc_base.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 4]));
    sc_base.attrs.sparsecore_embedding_update = Some(Box::new(sc_attr.clone()));

    let short_prog = make_program(
        vec![g_base.clone(), step_base.clone(), sc_base.clone()],
        vec![8],
        vec![make_shape(ElementType::F32, &[2, 4])],
    );
    let ids_32: Vec<u8> = (0..32_i32).flat_map(i32::to_le_bytes).collect();
    let probes_2: Vec<u8> = [1_i32, 5_i32]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let scale_4b = 1.0_f32.to_le_bytes();
    let mut vm = TpuCoreVmState::new();
    let short_outs = vm.execute_compiled_program_borrowed_slices(
        &short_prog,
        &[&[], &[], &ids_32, &[], &probes_2, &scale_4b],
        1,
    )?;
    assert_eq!(short_outs.first().map(Vec::len), Some(2 * width * 4));

    // 3. `compute_borrowed_exec_plan` step-level rejections (`6850:45 T`, `6859 T`, `6863 F`, `6866 T`, `6871 T`, `6887 T`, `6888 F`, `6890 T`, `6891 F`)
    let mut sc_bf16_tbl = sc_base.clone();
    sc_bf16_tbl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[64, 4])];

    let mut step_multi_use = step_base.clone();
    step_multi_use.output_slot = 10;
    let mut sc_multi_use = sc_base.clone();
    sc_multi_use.operand_slots = vec![0, 2, 10, 4];
    let extra_consumer = make_bundle(TpuOpCode::NegF32, &[10], 11);

    let mut sc_undef_step = sc_base.clone();
    sc_undef_step.operand_slots = vec![0, 2, 12, 4];

    let mut sc_before_step = sc_base.clone();
    sc_before_step.operand_slots = vec![0, 2, 13, 4];
    let mut step_after_sc = step_base.clone();
    step_after_sc.output_slot = 13;

    let mut step_bf16_out = step_base.clone();
    step_bf16_out.output_slot = 14;
    step_bf16_out.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[32, 4]));
    let mut sc_bf16_out = sc_base.clone();
    sc_bf16_out.operand_slots = vec![0, 2, 14, 4];

    let mut step_bad_stride = step_base.clone();
    step_bad_stride.output_slot = 15;
    step_bad_stride.attrs.fused_dag = Some(FusedElementwiseDag {
        external_strides: vec![FusedExternalInputStride {
            repeat_inner: 1,
            mod_len: 64,
        }],
        ..base_dag.clone()
    });
    let mut sc_bad_stride = sc_base.clone();
    sc_bad_stride.operand_slots = vec![0, 2, 15, 4];

    let mut step_bad_rep_stride = step_base.clone();
    step_bad_rep_stride.output_slot = 17;
    step_bad_rep_stride.attrs.fused_dag = Some(FusedElementwiseDag {
        external_strides: vec![FusedExternalInputStride {
            repeat_inner: 2,
            mod_len: 64,
        }],
        ..base_dag.clone()
    });
    let mut sc_bad_rep_stride = sc_base.clone();
    sc_bad_rep_stride.operand_slots = vec![0, 2, 17, 4];

    let mut step_bad_in_et = step_base;
    step_bad_in_et.output_slot = 16;
    step_bad_in_et.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[32, 4])];
    let mut sc_bad_in_et = sc_base.clone();
    sc_bad_in_et.operand_slots = vec![0, 2, 16, 4];

    let rej_prog = make_program(
        vec![
            sc_bf16_tbl,
            step_multi_use,
            sc_multi_use,
            extra_consumer,
            sc_undef_step,
            sc_before_step,
            step_after_sc,
            step_bf16_out,
            sc_bf16_out,
            step_bad_stride,
            sc_bad_stride,
            step_bad_rep_stride,
            sc_bad_rep_stride,
            step_bad_in_et,
            sc_bad_in_et,
        ],
        vec![99],
        Vec::new(),
    );
    let (_, _, _, rej_plans) = TpuCoreVmState::compute_borrowed_exec_plan(&rej_prog, 6, 105);
    assert!(rej_plans.is_empty());

    // 4. `compute_borrowed_exec_plan` gather-level rejections inside a valid `step_b` (`6900..6931`)
    let mk_g = |out: usize, mutate: fn(&mut TpuInstructionBundle)| -> TpuInstructionBundle {
        let mut g = g_base.clone();
        g.output_slot = out;
        mutate(&mut g);
        g
    };
    let gather_candidates = vec![
        mk_g(10, |_| {}),
        mk_g(11, |_| {}),
        mk_g(14, |g| g.opcode = TpuOpCode::NegF32),
        mk_g(15, |g| g.operand_slots = vec![1]),
        mk_g(16, |g| g.attrs.gather_operand_batching_dims = vec![0]),
        mk_g(17, |g| g.attrs.gather_slice_sizes = vec![2, 4]),
        mk_g(18, |g| g.attrs.gather_slice_sizes = vec![1, 8]),
        mk_g(19, |g| g.attrs.input_shapes.clear()),
        mk_g(20, |g| {
            g.attrs.input_shapes = vec![
                make_shape(ElementType::Bf16, &[64, 4]),
                make_shape(ElementType::S32, &[32, 1]),
            ];
        }),
        mk_g(21, |g| {
            g.attrs.input_shapes = vec![
                make_shape(ElementType::F32, &[64, 8]),
                make_shape(ElementType::S32, &[32, 1]),
            ];
        }),
        mk_g(22, |g| {
            g.attrs.input_shapes = vec![
                make_shape(ElementType::F32, &[64, 4]),
                make_shape(ElementType::S64, &[32, 1]),
            ];
        }),
        mk_g(23, |g| {
            g.attrs.input_shapes = vec![
                make_shape(ElementType::F32, &[64]),
                make_shape(ElementType::S32, &[32, 1]),
            ];
        }),
    ];
    let op_slots: Vec<usize> = (10..=23).collect();
    let mut step_all = make_bundle(TpuOpCode::FusedElementwise, &op_slots, 30);
    step_all.attrs.input_shapes = vec![make_shape(ElementType::F32, &[32, 4]); op_slots.len()];
    step_all.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));
    step_all.attrs.fused_dag = Some(FusedElementwiseDag {
        external_strides: vec![FusedExternalInputStride::contiguous(n_ids * width); op_slots.len()],
        ..base_dag.clone()
    });
    let g_after_step = mk_g(13, |_| {});
    let extra_g_use = make_bundle(TpuOpCode::NegF32, &[11], 31);
    let mut sc_valid = sc_base;
    sc_valid.operand_slots = vec![0, 2, 30, 4];
    sc_valid.output_slot = 32;

    let mut g_bundles = gather_candidates;
    g_bundles.push(step_all);
    g_bundles.push(g_after_step);
    g_bundles.push(extra_g_use);
    g_bundles.push(sc_valid.clone());
    let g_prog = make_program(g_bundles, vec![10, 31, 32], Vec::new());
    let (_, _, _, g_plans) = TpuCoreVmState::compute_borrowed_exec_plan(&g_prog, 6, 40);
    assert_eq!(g_plans.len(), 1);
    assert!(
        g_plans
            .first()
            .is_some_and(|p| p.deferred_gathers.is_empty())
    );

    // 5. Self-probed intermediate `SparseCoreEmbeddingUpdateFused` deferral + rejection guards
    let mut g_sq_tmp = make_bundle(TpuOpCode::NegF32, &[3], 9);
    g_sq_tmp.attrs.input_shapes = vec![make_shape(ElementType::F32, &[32, 4])];
    g_sq_tmp.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));

    let mut sc_mid_ok = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[1, 2, 9, 2], 10);
    sc_mid_ok.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[64, 4]),
        make_shape(ElementType::S32, &[32, 1]),
        make_shape(ElementType::F32, &[32, 4]),
        make_shape(ElementType::S32, &[32, 1]),
    ];
    sc_mid_ok.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));
    sc_mid_ok.attrs.sparsecore_embedding_update = Some(Box::new(sc_attr.clone()));

    let mut sc_mid_bad_slots = sc_mid_ok.clone();
    sc_mid_bad_slots.operand_slots = vec![1, 2, 9, 4];
    sc_mid_bad_slots.output_slot = 11;

    let mut sc_mid_bad_attr = sc_mid_ok.clone();
    sc_mid_bad_attr.attrs.sparsecore_embedding_update =
        Some(Box::new(SparseCoreEmbeddingUpdateAttr {
            probe_col_stride: 2,
            ..sc_attr
        }));
    sc_mid_bad_attr.output_slot = 12;

    let mut step_sc = make_bundle(TpuOpCode::FusedElementwise, &[10, 11, 12], 13);
    step_sc.attrs.input_shapes = vec![make_shape(ElementType::F32, &[32, 4]); 3];
    step_sc.attrs.output_shape = Some(make_shape(ElementType::F32, &[32, 4]));
    step_sc.attrs.fused_dag = Some(FusedElementwiseDag {
        external_strides: vec![FusedExternalInputStride::contiguous(n_ids * width); 3],
        ..base_dag
    });
    let mut sc_final = sc_valid;
    sc_final.operand_slots = vec![0, 2, 13, 4];
    sc_final.output_slot = 14;
    let sc_chain_prog = make_program(
        vec![
            g_sq_tmp,
            sc_mid_ok,
            sc_mid_bad_slots,
            sc_mid_bad_attr,
            step_sc,
            sc_final,
        ],
        vec![14],
        vec![make_shape(ElementType::F32, &[2, 4])],
    );
    let (_, _, sc_def_m, sc_plans) =
        TpuCoreVmState::compute_borrowed_exec_plan(&sc_chain_prog, 6, 20);
    assert_eq!(sc_plans.len(), 1);
    assert_eq!(sc_def_m.get(1).copied(), Some(true));
    assert_eq!(sc_def_m.get(2).copied(), Some(false));
    assert_eq!(sc_def_m.get(3).copied(), Some(false));
    let mut vm_sc = TpuCoreVmState::new();
    let tbl_bytes = vec![0_u8; 64 * 4 * 4];
    let mut ids_bytes = Vec::with_capacity(32 * 4);
    for r in 0..32_i32 {
        ids_bytes.extend_from_slice(&(r % 8).to_le_bytes());
    }
    let step_in_bytes = vec![0_u8; 32 * 4 * 4];
    let probe_2_bytes = [0_i32, 3_i32]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<u8>>();
    let scalar_bytes = 1.0_f32.to_le_bytes();
    let sc_outs = vm_sc.execute_compiled_program_borrowed_slices(
        &sc_chain_prog,
        &[
            &tbl_bytes,
            &tbl_bytes,
            &ids_bytes,
            &step_in_bytes,
            &probe_2_bytes,
            &scalar_bytes,
        ],
        1,
    )?;
    assert_eq!(sc_outs.first().map(Vec::len), Some(2 * 4 * 4));
    Ok(())
}

/// Exercises non-`F32` fixed-width 2D `Transpose` (`[1, 0]`) execution in
/// `try_step_typed_bundle` and `ironwood_mx_dot` rejection in
/// `can_execute_program_with_borrowed_slices`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_bf16_transpose_2d_and_ironwood_mx_dot_borrowed_slice_rejection() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::default();
    let mut b_tr_bf16 = make_bundle(TpuOpCode::Transpose, &[0], 1);
    b_tr_bf16.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[2, 3])];
    b_tr_bf16.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[3, 2]));
    b_tr_bf16.attrs.permutation = vec![1, 0];
    let mut regs_bf16 = vec![
        TypedRegisterSlot::Bytes(vec![1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(vm.try_step_typed_bundle(&b_tr_bf16, ElementType::Bf16, &mut regs_bf16, &mut pool,));
    assert_eq!(
        regs_bf16.get(1).map(TypedRegisterSlot::as_bytes_slice),
        Some([1_u8, 0, 4, 0, 2, 0, 5, 0, 3, 0, 6, 0].as_slice())
    );
    let mut regs_bf16_short = vec![
        TypedRegisterSlot::Bytes(vec![1, 0, 2, 0]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(
        &b_tr_bf16,
        ElementType::Bf16,
        &mut regs_bf16_short,
        &mut pool,
    ));
    let mut b_tr_c128 = b_tr_bf16;
    b_tr_c128.attrs.input_shapes = vec![make_shape(ElementType::C128, &[2, 3])];
    b_tr_c128.attrs.output_shape = Some(make_shape(ElementType::C128, &[3, 2]));
    assert!(!vm.try_step_typed_bundle(
        &b_tr_c128,
        ElementType::C128,
        &mut regs_bf16_short,
        &mut pool,
    ));

    let mut b_dot_mx = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 2);
    b_dot_mx.attrs.input_shapes = vec![
        make_shape(ElementType::F8E4M3Fn, &[8, 32]),
        make_shape(ElementType::F8E4M3Fn, &[32, 8]),
    ];
    b_dot_mx.attrs.output_shape = Some(make_shape(ElementType::F32, &[8, 8]));
    b_dot_mx.attrs.ironwood_mx_dot = Some(crate::compiler::opcode::IronwoodMxBlockScaledDotAttrs {
        lhs_payload_dtype: ElementType::F8E4M3Fn,
        rhs_payload_dtype: ElementType::F8E4M3Fn,
        block_size: crate::types::MxScalingBlockSize::Block32OcpMxV1,
        rows_m: 8,
        inner_k: 32,
        cols_n: 8,
    });
    let prog_dot_mx = make_program(
        vec![b_dot_mx],
        vec![2],
        vec![make_shape(ElementType::F32, &[8, 8])],
    );
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &prog_dot_mx
    ));

    let mut sealed_prog_a = make_program(
        vec![make_bundle(TpuOpCode::Identity, &[0], 1)],
        vec![1],
        vec![make_shape(ElementType::F32, &[1])],
    );
    sealed_prog_a.sealed_resident_hash64 = 0x1003;
    let plan_miss = TpuCoreVmState::resolve_borrowed_exec_plan(&sealed_prog_a, 1, 4);
    let plan_hit = TpuCoreVmState::resolve_borrowed_exec_plan(&sealed_prog_a, 1, 4);
    assert!(std::rc::Rc::ptr_eq(&plan_miss, &plan_hit));
    let tl_miss = TpuCoreVmState::resolve_typed_liveness_plan(&sealed_prog_a, 1, 1);
    let tl_hit = TpuCoreVmState::resolve_typed_liveness_plan(&sealed_prog_a, 1, 1);
    assert!(std::rc::Rc::ptr_eq(&tl_miss, &tl_hit));
    let mut sealed_prog_b = sealed_prog_a;
    sealed_prog_b.sealed_resident_hash64 = 0x2003;
    let plan_collide = TpuCoreVmState::resolve_borrowed_exec_plan(&sealed_prog_b, 1, 4);
    assert!(!std::rc::Rc::ptr_eq(&plan_hit, &plan_collide));
    let tl_collide = TpuCoreVmState::resolve_typed_liveness_plan(&sealed_prog_b, 1, 1);
    assert!(!std::rc::Rc::ptr_eq(&tl_hit, &tl_collide));

    // Cover `try_contiguous_leading_slice` and `resolve_stationary_borrowed_slice` across all branches
    let raw_mat: Vec<u8> = (0_u16..32_768).flat_map(u16::to_le_bytes).collect();
    let mut hbm_sl = SparseHbmStore::new();
    hbm_sl.write_owned_bytes(0x7600_0000, raw_mat.clone());
    let reg_mat = hbm_sl
        .contiguous_slice(0x7600_0000, raw_mat.len())
        .unwrap_or(&[]);
    assert_eq!(reg_mat.len(), 65_536);

    let mut bad_attrs = InstructionAttrs::default();
    assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
    bad_attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 64])];
    assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
    bad_attrs.output_shape = Some(make_shape(ElementType::Bf16, &[]));
    bad_attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[])];
    assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
    bad_attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[-1, 64])];
    bad_attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2, 64]));
    assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
    bad_attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 64])];
    assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());
    bad_attrs.slice_starts = vec![0, 0];
    assert!(TpuCoreVmState::try_contiguous_leading_slice(reg_mat, &bad_attrs).is_none());

    for (in_et, out_et, starts, limits, strides, src_len, expect_some) in [
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![0_usize],
            vec![2_usize, 64],
            vec![1_usize, 1],
            65_536_usize,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![0, 0],
            vec![2],
            vec![1, 1],
            65_536,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![0, 0],
            vec![2, 64],
            vec![2, 1],
            65_536,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::F32,
            vec![0, 0],
            vec![2, 64],
            vec![1, 1],
            65_536,
            false,
        ),
        (
            ElementType::S4,
            ElementType::S4,
            vec![0, 0],
            vec![2, 64],
            vec![1, 1],
            65_536,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![4, 0],
            vec![2, 64],
            vec![1, 1],
            65_536,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![0, 0],
            vec![1024, 64],
            vec![1, 1],
            65_536,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![0, 1],
            vec![2, 64],
            vec![1, 1],
            65_536,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![0, 0],
            vec![2, 4],
            vec![1, 1],
            65_536,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![0, 0],
            vec![2, 64],
            vec![1, 1],
            16,
            false,
        ),
        (
            ElementType::Bf16,
            ElementType::Bf16,
            vec![1, 0],
            vec![3, 64],
            vec![1, 1],
            65_536,
            true,
        ),
    ] {
        let mut a = InstructionAttrs {
            input_shapes: vec![make_shape(in_et, &[512, 64])],
            output_shape: Some(make_shape(out_et, &[2, 64])),
            slice_starts: starts,
            slice_limits: limits,
            slice_strides: strides,
            ..InstructionAttrs::default()
        };
        let res =
            TpuCoreVmState::try_contiguous_leading_slice(reg_mat.get(..src_len).unwrap_or(&[]), &a);
        assert_eq!(res.is_some(), expect_some);
        a.slice_strides.clear();
    }

    let mut b_row_sl = make_bundle(TpuOpCode::Slice, &[0], 2);
    b_row_sl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 64])];
    b_row_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2, 64]));
    b_row_sl.attrs.slice_starts = vec![0, 0];
    b_row_sl.attrs.slice_limits = vec![2, 64];
    b_row_sl.attrs.slice_strides = vec![1, 1];

    let mut b_col_sl = make_bundle(TpuOpCode::Slice, &[1], 3);
    b_col_sl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 64])];
    b_col_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[512, 4]));
    b_col_sl.attrs.slice_starts = vec![0, 0];
    b_col_sl.attrs.slice_limits = vec![512, 4];
    b_col_sl.attrs.slice_strides = vec![1, 1];

    let mut b_owned_sl = b_col_sl.clone();
    b_owned_sl.operand_slots = vec![3];
    b_owned_sl.output_slot = 4;
    b_owned_sl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 4])];
    b_owned_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[512, 2]));
    b_owned_sl.attrs.slice_limits = vec![512, 2];

    let mut b_empty_sl = make_bundle(TpuOpCode::Slice, &[], 5);
    b_empty_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[1]));

    let mut sl_prog = make_program(
        vec![b_row_sl, b_col_sl.clone(), b_owned_sl, b_empty_sl],
        vec![2, 4],
        vec![
            make_shape(ElementType::Bf16, &[2, 64]),
            make_shape(ElementType::Bf16, &[512, 2]),
        ],
    );
    let mut vm_sl = TpuCoreVmState::new();
    // Unsealed (`sealed_resident_hash64 == 0`) + non-slab (`raw_mat.as_slice()`) fallback
    let unsealed_outs =
        vm_sl.execute_compiled_program_borrowed_slices(&sl_prog, &[reg_mat, raw_mat.as_slice()], 2);
    assert!(unsealed_outs.is_ok());
    // Sealed miss -> hit -> exact same-slot collision (`^ 0x10`) + oversized output
    sl_prog.sealed_resident_hash64 = 0x5501;
    let cold_sl = vm_sl.execute_compiled_program_borrowed_slices(&sl_prog, &[reg_mat, reg_mat], 2);
    let warm_sl = vm_sl.execute_compiled_program_borrowed_slices(&sl_prog, &[reg_mat, reg_mat], 2);
    assert_eq!(cold_sl, warm_sl);
    let real_tok = lookup_immutable_hbm_slab_token(reg_mat).unwrap_or(1);
    let rc_seed = TpuCoreVmState::resolve_stationary_borrowed_slice(
        0x5501,
        real_tok,
        1,
        &b_col_sl,
        ElementType::Bf16,
        reg_mat,
    );
    let rc_hit = TpuCoreVmState::resolve_stationary_borrowed_slice(
        0x5501,
        real_tok,
        1,
        &b_col_sl,
        ElementType::Bf16,
        reg_mat,
    );
    assert_eq!(rc_seed.as_slice(), rc_hit.as_slice());
    let rc_collide = TpuCoreVmState::resolve_stationary_borrowed_slice(
        0x5511,
        real_tok,
        1,
        &b_col_sl,
        ElementType::Bf16,
        reg_mat,
    );
    assert_eq!(rc_collide.as_slice().len(), 512 * 4 * 2);
    sl_prog.sealed_resident_hash64 = 0x7501;
    let non_tok_outs =
        vm_sl.execute_compiled_program_borrowed_slices(&sl_prog, &[reg_mat, raw_mat.as_slice()], 2);
    assert_eq!(non_tok_outs, warm_sl);

    let mut b_huge_sl = make_bundle(TpuOpCode::Slice, &[0], 1);
    b_huge_sl.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[512, 512])];
    b_huge_sl.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[512, 300]));
    b_huge_sl.attrs.slice_starts = vec![0, 0];
    b_huge_sl.attrs.slice_limits = vec![512, 300];
    b_huge_sl.attrs.slice_strides = vec![1, 1];
    let mut huge_prog = make_program(
        vec![b_huge_sl],
        vec![1],
        vec![make_shape(ElementType::Bf16, &[512, 300])],
    );
    huge_prog.sealed_resident_hash64 = 0x8501;
    let huge_vec = vec![0_u8; 512 * 512 * 2];
    hbm_sl.write_owned_bytes(0x7700_0000, huge_vec);
    let huge_reg = hbm_sl
        .contiguous_slice(0x7700_0000, 512 * 512 * 2)
        .unwrap_or(&[]);
    assert!(
        vm_sl
            .execute_compiled_program_borrowed_slices(&huge_prog, &[huge_reg], 1)
            .is_ok()
    );

    // Phase 1 §4.2: Exercise `apply_live_out_sparsecore_cow_slab` (`Arc::strong_count == 1` zero-clone
    // in-place vs `Arc::strong_count > 1` CoW copy), `TypedRegisterSlot` last-use in-place scatter,
    // `Cow::Owned` intermediate last-use scatter, `SparseHbmStore::try_reserve_huge_slab_with_quota`,
    // and `validate_program_embedding_bounds` Paged-KV `block_tables` error propagation.
    let sc_attr = crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr {
        table_rows: 8,
        feature_width: 2,
        scatter_overwrite: false,
        has_probe_gather: false,
        probe_col_start: 0,
        probe_col_limit: 2,
        probe_col_stride: 1,
    };
    let init_f32 = [1.0_f32; 16];
    let init_bytes = bytemuck::cast_slice::<f32, u8>(&init_f32);
    let ids_raw = [1_i32.to_le_bytes(), 3_i32.to_le_bytes()].concat();
    let step_f32 = [2.0_f32, 4.0, -1.0, 0.5];
    let step_raw = bytemuck::cast_slice::<f32, u8>(&step_f32);

    let mut unique_slab = std::sync::Arc::new(
        crate::pjrt::AlignedTensorSlab::from_slice_with_capacity(64, init_bytes, init_bytes.len()),
    );
    let ptr_before = unique_slab.as_slice().as_ptr();
    assert_eq!(
        TpuCoreVmState::apply_live_out_sparsecore_cow_slab(
            &sc_attr,
            ElementType::F32,
            ElementType::S32,
            &mut unique_slab,
            &ids_raw,
            step_raw,
            CollectiveReductionOp::Sum,
        ),
        Ok(true)
    );
    assert_eq!(unique_slab.as_slice().as_ptr(), ptr_before);

    let mut shared_slab = std::sync::Arc::new(
        crate::pjrt::AlignedTensorSlab::from_slice_with_capacity(64, init_bytes, init_bytes.len()),
    );
    let observer_clone = std::sync::Arc::clone(&shared_slab);
    assert_eq!(
        TpuCoreVmState::apply_live_out_sparsecore_cow_slab(
            &sc_attr,
            ElementType::F32,
            ElementType::S32,
            &mut shared_slab,
            &ids_raw,
            step_raw,
            CollectiveReductionOp::Sum,
        ),
        Ok(false)
    );
    assert_eq!(observer_clone.as_slice(), init_bytes);
    assert_eq!(shared_slab.as_slice(), unique_slab.as_slice());

    // Chained `SparseCoreEmbeddingUpdateFused` exercises intermediate `Cow::Owned` + `TypedRegisterSlot` in-place!
    let mut b_sc1 = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 1, 2], 3);
    b_sc1.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[8, 2]),
        make_shape(ElementType::S32, &[2]),
        make_shape(ElementType::F32, &[2, 2]),
    ];
    b_sc1.attrs.output_shape = Some(make_shape(ElementType::F32, &[8, 2]));
    b_sc1.attrs.sparsecore_embedding_update = Some(Box::new(sc_attr.clone()));
    b_sc1.attrs.reduce_op_kind = CollectiveReductionOp::Sum;

    let mut b_sc2 = b_sc1.clone();
    b_sc2.operand_slots = vec![3, 1, 2];
    b_sc2.output_slot = 4;
    let chained_prog = make_program(
        vec![b_sc1, b_sc2],
        vec![4],
        vec![make_shape(ElementType::F32, &[8, 2])],
    );
    let mut vm_chain = TpuCoreVmState::new();
    let borrowed_chain = vm_chain
        .execute_compiled_program_borrowed_slices(
            &chained_prog,
            &[init_bytes, &ids_raw, step_raw],
            1,
        )
        .unwrap_or_default();
    let typed_chain = vm_chain.execute_compiled_program(
        &chained_prog,
        vec![init_bytes.to_vec(), ids_raw, step_raw.to_vec()],
        1,
    );
    assert_eq!(borrowed_chain, typed_chain);

    // `SparseHbmStore::try_reserve_huge_slab_with_quota`
    let mut quota_store = SparseHbmStore::new();
    quota_store.set_emulated_hbm_quota(crate::types::EmulatedHbmQuotaBytes(128 * 1024));
    assert_eq!(
        quota_store.emulated_hbm_quota(),
        crate::types::EmulatedHbmQuotaBytes(128 * 1024)
    );
    assert!(
        quota_store
            .try_reserve_huge_slab_with_quota(DeviceId(0), "v5e", 0x1000_0000, 64 * 1024)
            .is_ok()
    );
    assert!(matches!(
        quota_store.try_reserve_huge_slab_with_quota(DeviceId(0), "v5e", 0x2000_0000, 128 * 1024),
        Err(LibTpuError::EmulatedHbmQuotaExceededError(_))
    ));

    // `validate_program_embedding_bounds` Paged-KV `block_tables` error catch
    let mut b_pkv = make_bundle(TpuOpCode::CustomCall, &[0, 1, 2, 3], 4);
    b_pkv.attrs.custom_call_target = String::from("pallas_ragged_paged_attention");
    b_pkv.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[1, 2, 8]),
        make_shape(ElementType::F32, &[2, 16, 2, 8]),
        make_shape(ElementType::S32, &[1, 2]),
        make_shape(ElementType::S32, &[1]),
    ];
    b_pkv.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 2, 8]));
    let pkv_prog = make_program(
        vec![b_pkv],
        vec![4],
        vec![make_shape(ElementType::F32, &[1, 2, 8])],
    );
    let bad_bt = [99_i32.to_le_bytes(), 0_i32.to_le_bytes()].concat();
    let cl_16 = 16_i32.to_le_bytes();
    assert!(matches!(
        TpuCoreVmState::validate_program_embedding_bounds(
            &pkv_prog,
            &[&[0_u8; 64], &[0_u8; 2048], &bad_bt, &cl_16]
        ),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));
    assert!(TpuCoreVmState::prefers_borrowed_slice_execution(
        &pkv_prog, 64
    ));
    let mut pkv_vm = TpuCoreVmState::new();
    assert!(matches!(
        pkv_vm.execute_compiled_program_borrowed_slices(
            &pkv_prog,
            &[&[0_u8; 64], &[0_u8; 2048], &bad_bt, &cl_16],
            1,
        ),
        Err(LibTpuError::PagedKvCacheBlockTableError(_))
    ));
    let ok_bt = [0_i32.to_le_bytes(), 1_i32.to_le_bytes()].concat();
    assert!(
        pkv_vm
            .execute_compiled_program_borrowed_slices(
                &pkv_prog,
                &[&[0_u8; 64], &[0_u8; 2048], &ok_bt, &cl_16],
                1,
            )
            .is_ok()
    );

    // Donated in-place `SparseCoreEmbeddingUpdateFused` with mid-step downstream `Gather` overlay
    // (`a_next[ix]` in Adagrad/Adam) + zero-copy `Constant` slab token registration + `Bf16` parallel ALU
    let rows_sc = 64_usize;
    let width_sc = 4_usize;
    let sc_tbl_bytes = vec![0_u8; rows_sc * width_sc * 4];
    let mut probe_40_ids = Vec::with_capacity(40 * 4);
    let mut step_40_bytes = Vec::with_capacity(40 * width_sc * 4);
    for idx in 0..40_i32 {
        probe_40_ids.extend_from_slice(&(idx % 32).to_le_bytes());
        for _ in 0..width_sc {
            step_40_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        }
    }
    let sc_attr_don = crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr {
        table_rows: rows_sc,
        feature_width: width_sc,
        scatter_overwrite: false,
        has_probe_gather: false,
        probe_col_start: 0,
        probe_col_limit: width_sc,
        probe_col_stride: 1,
    };
    let mut b_don_sc = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 1, 2], 3);
    b_don_sc.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[64, 4]),
        make_shape(ElementType::S32, &[40]),
        make_shape(ElementType::F32, &[40, 4]),
    ];
    b_don_sc.attrs.output_shape = Some(make_shape(ElementType::F32, &[64, 4]));
    b_don_sc.attrs.sparsecore_embedding_update = Some(Box::new(sc_attr_don.clone()));
    b_don_sc.attrs.sub_computations = vec![Vec::new()];

    let mut b_mid_gather = make_bundle(TpuOpCode::Gather, &[3, 1], 4);
    b_mid_gather.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[64, 4]),
        make_shape(ElementType::S32, &[40, 1]),
    ];
    b_mid_gather.attrs.output_shape = Some(make_shape(ElementType::F32, &[40, 4]));
    b_mid_gather.attrs.gather_start_index_map = vec![0];
    b_mid_gather.attrs.collapsed_slice_dims = vec![0];
    b_mid_gather.attrs.gather_slice_sizes = vec![1, 4];
    assert!(TpuCoreVmState::is_compatible_pending_sparsecore_row_gather(
        &b_mid_gather,
        3,
        &sc_attr_don
    ));
    let mut b_bad_gather = b_mid_gather.clone();
    b_bad_gather.attrs.gather_slice_sizes = vec![1, 2];
    assert!(
        !TpuCoreVmState::is_compatible_pending_sparsecore_row_gather(
            &b_bad_gather,
            3,
            &sc_attr_don
        )
    );

    let mut b_big_const = make_bundle(TpuOpCode::Constant, &[], 5);
    b_big_const.attrs.constant_bytes = vec![0_u8; 65_536];
    b_big_const.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[32_768]));
    let b_noop_out_dma = make_bundle(TpuOpCode::OutboundDma, &[0], 0);
    let b_noop_wait_dma = make_bundle(TpuOpCode::WaitDma, &[3], 3);

    let overlay_prog = make_program(
        vec![
            b_noop_out_dma,
            b_don_sc,
            b_mid_gather,
            b_big_const,
            b_noop_wait_dma,
        ],
        vec![3, 4, 5],
        vec![
            make_shape(ElementType::F32, &[64, 4]),
            make_shape(ElementType::F32, &[40, 4]),
            make_shape(ElementType::Bf16, &[32_768]),
        ],
    );
    assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &overlay_prog
    ));
    let mut overlay_vm = TpuCoreVmState::new();
    for _ in 0..2 {
        let (ov_outs, ov_pending) = overlay_vm
            .execute_compiled_program_borrowed_slices_with_donations(
                &overlay_prog,
                &[&sc_tbl_bytes, &probe_40_ids, &step_40_bytes],
                3,
                &[Some(0), None, None],
            )
            .unwrap_or_default();
        assert_eq!(ov_pending.len(), 1);
        assert!(ov_outs.first().is_some_and(Vec::is_empty));
        let gathered_40 = ov_outs.get(1).map_or(&[][..], Vec::as_slice);
        assert_eq!(gathered_40.len(), 40 * 4 * 4);
        // Index 0 appeared twice in `probe_40_ids` (`0` and `32`), so `0 + 1.0 + 1.0 = 2.0`!
        let g0 = gathered_40
            .first_chunk::<4>()
            .map_or(0.0_f32, |&b4| f32::from_le_bytes(b4));
        assert!((g0 - 2.0_f32).abs() <= 1.0e-6);
    }

    // Exercise `ElementType::Bf16` SIMD `eval_unary_op` and `eval_binary_op` (splat, medium, and `>= 65_536` parallel)
    let bf16_one = half::bf16::from_f32(1.0_f32).to_le_bytes();
    let bf16_two = half::bf16::from_f32(2.0_f32).to_le_bytes();
    let bf16_512 = bf16_one.repeat(512);
    let large_vec_bf16 = bf16_two.repeat(1_050_000);
    for u_op in [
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
        TpuOpCode::Erf,
        TpuOpCode::Floor,
        TpuOpCode::Ceil,
        TpuOpCode::RoundNearestEven,
        TpuOpCode::RoundNearestAfz,
        TpuOpCode::Sign,
    ] {
        let u_res = SimulatedTpuHal::eval_unary_op(u_op, ElementType::Bf16, &bf16_512);
        assert_eq!(u_res.len(), 1024);
    }
    let u_par =
        SimulatedTpuHal::eval_unary_op(TpuOpCode::ExpF32, ElementType::Bf16, &large_vec_bf16);
    assert_eq!(u_par.len(), 2_100_000);
    for b_op in [
        TpuOpCode::AddF32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::DivF32,
        TpuOpCode::Rem,
        TpuOpCode::MaxF32,
        TpuOpCode::MinF32,
    ] {
        let m_res = SimulatedTpuHal::eval_binary_op(b_op, ElementType::Bf16, &bf16_512, &bf16_one);
        assert_eq!(m_res.len(), 1024);
    }
    let p_res = SimulatedTpuHal::eval_binary_op(
        TpuOpCode::AddF32,
        ElementType::Bf16,
        &bf16_one,
        &large_vec_bf16,
    );
    assert_eq!(p_res.len(), 2_100_000);

    // Cover `sparsecore_borrowed_plan::validate_program_embedding_bounds` 5-operand (`is_combined_kv == false`)
    // `pallas_ragged_paged_attention` plus missing `operand_slots` / short `input_slices` branches.
    let mk_sh = |dims: &[i64], et: ElementType| {
        Shape::new(et, dims.to_vec(), None, None).unwrap_or_else(|_| Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        })
    };
    let Ok(base_stub_prog) = CompiledProgram::compile(
        "mlir",
        br"module @stub {
          func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {
            return %a : tensor<4xf32>
          }
        }",
        b"",
    ) else {
        return;
    };
    let paged_5op_attrs = InstructionAttrs {
        custom_call_target: String::from("pallas_ragged_paged_attention"),
        input_shapes: vec![
            mk_sh(&[1, 2, 8], ElementType::F32),
            mk_sh(&[2, 16, 2, 8], ElementType::F32),
            mk_sh(&[2, 16, 2, 8], ElementType::F32),
            mk_sh(&[1, 1], ElementType::S32),
            mk_sh(&[1], ElementType::S32),
        ],
        output_shape: Some(mk_sh(&[1, 2, 8], ElementType::F32)),
        ..InstructionAttrs::default()
    };
    let mut paged_prog = base_stub_prog.clone();
    paged_prog.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0, 1, 2, 3, 4],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: paged_5op_attrs.clone(),
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0, 1],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: paged_5op_attrs,
        },
    ];
    let bt_zero = 0_i32.to_le_bytes();
    let cl_four = 4_i32.to_le_bytes();
    assert!(
        TpuCoreVmState::validate_program_embedding_bounds(
            &paged_prog,
            &[
                &[0_u8; 64],
                &[0_u8; 1024],
                &[0_u8; 1024],
                &bt_zero,
                &cl_four
            ],
        )
        .is_ok()
    );
    assert!(
        TpuCoreVmState::validate_program_embedding_bounds(&paged_prog, &[&[0_u8; 64], &[0_u8; 64]])
            .is_ok()
    );

    // Cover `is_compatible_pending_sparsecore_row_gather` short-circuit arms
    let sc_g_attr = crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr {
        table_rows: 4,
        feature_width: 4,
        scatter_overwrite: false,
        has_probe_gather: false,
        probe_col_start: 0,
        probe_col_limit: 4,
        probe_col_stride: 1,
    };
    let mk_gather =
        |ops: Vec<usize>, sim: Vec<usize>, csd: Vec<usize>, gob: Vec<usize>, gss: Vec<usize>| {
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Gather,
                operand_slots: ops,
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    gather_start_index_map: sim,
                    collapsed_slice_dims: csd,
                    gather_operand_batching_dims: gob,
                    gather_slice_sizes: gss,
                    ..InstructionAttrs::default()
                },
            }
        };
    assert!(TpuCoreVmState::is_compatible_pending_sparsecore_row_gather(
        &mk_gather(vec![1, 2], vec![], vec![], vec![], vec![]),
        1,
        &sc_g_attr,
    ));
    for bad_g in [
        mk_gather(vec![1], vec![], vec![], vec![], vec![]),
        mk_gather(vec![9, 2], vec![], vec![], vec![], vec![]),
        mk_gather(vec![1, 1], vec![], vec![], vec![], vec![]),
        mk_gather(vec![1, 2], vec![1], vec![], vec![], vec![]),
        mk_gather(vec![1, 2], vec![0], vec![1], vec![], vec![]),
        mk_gather(vec![1, 2], vec![0], vec![0], vec![0], vec![]),
        mk_gather(vec![1, 2], vec![0], vec![0], vec![], vec![2, 4]),
        mk_gather(vec![1, 2], vec![0], vec![0], vec![], vec![1, 9]),
    ] {
        assert!(
            !TpuCoreVmState::is_compatible_pending_sparsecore_row_gather(&bad_g, 1, &sc_g_attr,)
        );
    }

    // Cover `compiled_program_exec` owned in-place `SparseCoreEmbeddingUpdateFused` with
    // `bundle.output_slot == t_slot`, dead `Cow::Owned` operand slab recycling, and empty `operand_slots`.
    let tbl_4x4 = mk_sh(&[4, 4], ElementType::F32);
    let ids_1 = mk_sh(&[1], ElementType::S32);
    let step_1x4 = mk_sh(&[1, 4], ElementType::F32);
    let mut owned_sc_prog = base_stub_prog;
    owned_sc_prog.parameter_shapes = vec![tbl_4x4.clone(), ids_1.clone(), step_1x4.clone()];
    owned_sc_prog.output_shapes = vec![tbl_4x4.clone()];
    owned_sc_prog.output_slots = vec![3];
    owned_sc_prog.instruction_bundles = vec![
        // Slot 3 <- `Cow::Owned` table copy
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 0],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![tbl_4x4.clone(), tbl_4x4.clone()],
                output_shape: Some(tbl_4x4.clone()),
                ..InstructionAttrs::default()
            },
        },
        // Slot 4 <- `Cow::Owned` step copy (dead after bundle 2 -> recycled via `recycle_large_hbm_slab`!)
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![2, 2],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![step_1x4.clone(), step_1x4.clone()],
                output_shape: Some(step_1x4.clone()),
                ..InstructionAttrs::default()
            },
        },
        // In-place owned SparseCore update with `output_slot == t_slot == 3`
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
            operand_slots: vec![3, 1, 4],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![tbl_4x4.clone(), ids_1.clone(), step_1x4.clone()],
                output_shape: Some(tbl_4x4.clone()),
                sparsecore_embedding_update: Some(Box::new(sc_g_attr.clone())),
                ..InstructionAttrs::default()
            },
        },
        // Empty `operand_slots` (`table_slot_opt == None`) fallback
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
            operand_slots: vec![],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                sparsecore_embedding_update: Some(Box::new(sc_g_attr.clone())),
                ..InstructionAttrs::default()
            },
        },
    ];
    let mut vm_owned = TpuCoreVmState::new();
    let (owned_outs, _) = vm_owned
        .execute_compiled_program_borrowed_slices_with_donations(
            &owned_sc_prog,
            &[&[0_u8; 64], &0_i32.to_le_bytes(), &[0_u8; 16]],
            1,
            &[None, None, None],
        )
        .unwrap_or_default();
    assert_eq!(owned_outs.first().map_or(0, Vec::len), 64);

    // Cover `typed_bundle_step_exec` `SparseCoreEmbeddingUpdateFused` guard and in-place branches
    let mk_typed_sc =
        |ops: Vec<usize>,
         out_slot: usize,
         attr_opt: Option<crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr>| {
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
                operand_slots: ops,
                output_slot: out_slot,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![tbl_4x4.clone(), ids_1.clone(), step_1x4.clone()],
                    output_shape: Some(tbl_4x4.clone()),
                    sparsecore_embedding_update: attr_opt.map(Box::new),
                    ..InstructionAttrs::default()
                },
            }
        };
    let mut sc_probe_true = sc_g_attr.clone();
    sc_probe_true.has_probe_gather = true;
    let mut last_res = Vec::new();
    for b_case in [
        mk_typed_sc(vec![0, 1, 2], 0, None),
        mk_typed_sc(vec![0, 1, 2], 0, Some(sc_probe_true)),
        mk_typed_sc(vec![0, 1], 0, Some(sc_g_attr.clone())),
        mk_typed_sc(vec![0, 1, 99], 0, Some(sc_g_attr.clone())),
        mk_typed_sc(vec![0, 0, 2], 3, Some(sc_g_attr.clone())),
        mk_typed_sc(vec![0, 1, 0], 3, Some(sc_g_attr.clone())),
        // `t_slot == output_slot == 0` and `slot_last_uses == None`
        mk_typed_sc(vec![0, 1, 2], 0, Some(sc_g_attr.clone())),
    ] {
        let mut regs = vec![
            TypedRegisterSlot::Bytes(vec![0_u8; 64]),
            TypedRegisterSlot::Bytes(0_i32.to_le_bytes().to_vec()),
            TypedRegisterSlot::Bytes(vec![0_u8; 16]),
            TypedRegisterSlot::default(),
        ];
        vm_owned.step_bundles_on_typed_registers_span(
            std::slice::from_ref(&b_case),
            0,
            ElementType::F32,
            &mut regs,
            &mut last_res,
            None,
        );
    }
    // `i_slot == output_slot == 1` with `slot_last_uses = Some(&[0, 0, 0, 0])`
    let b_islot_out = mk_typed_sc(vec![0, 1, 2], 1, Some(sc_g_attr.clone()));
    let mut regs_io = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 64]),
        TypedRegisterSlot::Bytes(0_i32.to_le_bytes().to_vec()),
        TypedRegisterSlot::Bytes(vec![0_u8; 16]),
        TypedRegisterSlot::default(),
    ];
    vm_owned.step_bundles_on_typed_registers_span(
        std::slice::from_ref(&b_islot_out),
        0,
        ElementType::F32,
        &mut regs_io,
        &mut last_res,
        Some(&[0, 0, 0, 0]),
    );
    // Invalid `ids` (`-1_i32`) hits `if let Ok(validated_ids) = ids_ok` false branch
    let b_bad_ids = mk_typed_sc(vec![0, 1, 2], 0, Some(sc_g_attr));
    let mut regs_bad = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 64]),
        TypedRegisterSlot::Bytes((-1_i32).to_le_bytes().to_vec()),
        TypedRegisterSlot::Bytes(vec![0_u8; 16]),
    ];
    vm_owned.step_bundles_on_typed_registers_span(
        std::slice::from_ref(&b_bad_ids),
        0,
        ElementType::F32,
        &mut regs_bad,
        &mut last_res,
        None,
    );
}
