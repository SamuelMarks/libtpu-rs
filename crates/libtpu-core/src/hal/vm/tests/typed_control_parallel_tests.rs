//! Unit tests for typed reductions, `While`/`Conditional` loops, liveness, and parallel `F32` ops.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises `try_step_typed_bundle` strided reductions and `F32`, `Bf16`, `F64`, and `S64` binary ops.
#[test]
#[allow(clippy::too_many_lines)]
fn test_typed_bundle_reductions_f32_bf16_f64_s64_and_fallbacks() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let bf16_two = [0x00_u8, 0x40, 0xC0, 0x7F];
    let mut regs = vec![
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0, 4.0]),
        TypedRegisterSlot::F32(vec![2.0]),
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
        TypedRegisterSlot::Bytes(bf16_two.to_vec()),
        TypedRegisterSlot::Bytes(vec![1, 2, 3]),
        TypedRegisterSlot::Bytes(Vec::new()),
        TypedRegisterSlot::F64(vec![2.0, 5.0]),
        TypedRegisterSlot::F64(vec![1.0]),
        TypedRegisterSlot::I64(vec![10, -4]),
        TypedRegisterSlot::I64(vec![3]),
        TypedRegisterSlot::default(),
    ];

    let mut b_extra = make_bundle(TpuOpCode::TopK, &[0], 10);
    b_extra.attrs.extra_output_shapes = vec![make_shape(ElementType::S32, &[2])];
    assert!(!vm.try_step_typed_bundle(&b_extra, ElementType::F32, &mut regs, &mut pool));

    for (op, rkind) in [
        (TpuOpCode::ReduceMax, CollectiveReductionOp::Max),
        (TpuOpCode::ReduceMin, CollectiveReductionOp::Min),
        (TpuOpCode::ReduceSumF32, CollectiveReductionOp::Product),
        (TpuOpCode::ReduceSumF32, CollectiveReductionOp::Sum),
    ] {
        let mut rb = make_bundle(op, &[0], 10);
        rb.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
        rb.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
        rb.attrs.reduce_dims = vec![1];
        rb.attrs.reduce_op_kind = rkind;
        assert!(vm.try_step_typed_bundle(&rb, ElementType::F32, &mut regs, &mut pool));
    }
    let mut rb_s32 = make_bundle(TpuOpCode::ReduceSumF32, &[0], 10);
    rb_s32.attrs.reduce_dims = vec![0];
    assert!(!vm.try_step_typed_bundle(&rb_s32, ElementType::S32, &mut regs, &mut pool));
    let mut rb_out_s32 = rb_s32.clone();
    rb_out_s32.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    rb_out_s32.attrs.output_shape = Some(make_shape(ElementType::S32, &[1]));
    assert!(!vm.try_step_typed_bundle(&rb_out_s32, ElementType::F32, &mut regs, &mut pool));
    let mut rb_no_op = make_bundle(TpuOpCode::ReduceSumF32, &[], 10);
    rb_no_op.attrs.reduce_dims = vec![0];
    assert!(!vm.try_step_typed_bundle(&rb_no_op, ElementType::F32, &mut regs, &mut pool));
    let mut rb_oob = make_bundle(TpuOpCode::ReduceSumF32, &[99], 10);
    rb_oob.attrs.reduce_dims = vec![0];
    assert!(!vm.try_step_typed_bundle(&rb_oob, ElementType::F32, &mut regs, &mut pool));
    let mut rb_np = make_bundle(TpuOpCode::ReduceSumF32, &[4], 10);
    rb_np.attrs.reduce_dims = vec![0];
    assert!(!vm.try_step_typed_bundle(&rb_np, ElementType::F32, &mut regs, &mut pool));
    let mut b_sub = make_bundle(TpuOpCode::Identity, &[0], 10);
    b_sub.attrs.sub_computations = vec![Vec::new()];
    assert!(!vm.try_step_typed_bundle(&b_sub, ElementType::F32, &mut regs, &mut pool));

    for op in [
        TpuOpCode::AddF32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::DivF32,
        TpuOpCode::MaxF32,
        TpuOpCode::MinF32,
    ] {
        assert!(vm.try_step_typed_bundle(
            &make_bundle(op, &[0, 0], 10),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
        assert!(vm.try_step_typed_bundle(
            &make_bundle(op, &[0, 1], 10),
            ElementType::F32,
            &mut regs,
            &mut pool
        ));
    }
    assert!(vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddS32, &[1, 0], 10),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[0, 2], 10),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[4, 0], 10),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[0, 4], 10),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[99, 0], 10),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[0, 99], 10),
        ElementType::F32,
        &mut regs,
        &mut pool
    ));
    let mut mis_bin = make_bundle(TpuOpCode::AddF32, &[0, 0], 10);
    mis_bin.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    mis_bin.attrs.output_shape = Some(make_shape(ElementType::S32, &[4]));
    assert!(!vm.try_step_typed_bundle(&mis_bin, ElementType::F32, &mut regs, &mut pool));
    let mut mis_rhs_et = make_bundle(TpuOpCode::AddF32, &[0, 0], 10);
    mis_rhs_et.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[4]),
        make_shape(ElementType::S32, &[4]),
    ];
    assert!(!vm.try_step_typed_bundle(&mis_rhs_et, ElementType::F32, &mut regs, &mut pool));

    for op in [TpuOpCode::AddF32, TpuOpCode::SubF32, TpuOpCode::MulF32] {
        assert!(vm.try_step_typed_bundle(
            &make_bundle(op, &[3, 3], 10),
            ElementType::Bf16,
            &mut regs,
            &mut pool
        ));
        assert!(vm.try_step_typed_bundle(
            &make_bundle(op, &[6, 6], 10),
            ElementType::F64,
            &mut regs,
            &mut pool
        ));
    }
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[5, 3], 10),
        ElementType::Bf16,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[3, 4], 10),
        ElementType::Bf16,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[4, 4], 10),
        ElementType::Bf16,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[4, 6], 10),
        ElementType::F64,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[6, 4], 10),
        ElementType::F64,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[6, 7], 10),
        ElementType::F64,
        &mut regs,
        &mut pool
    ));

    for op in [
        TpuOpCode::AddF32,
        TpuOpCode::AddS32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::And,
        TpuOpCode::Or,
        TpuOpCode::XorBytes,
    ] {
        assert!(vm.try_step_typed_bundle(
            &make_bundle(op, &[8, 8], 10),
            ElementType::S64,
            &mut regs,
            &mut pool
        ));
    }
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[4, 8], 10),
        ElementType::S64,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[8, 4], 10),
        ElementType::S64,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[8, 9], 10),
        ElementType::S64,
        &mut regs,
        &mut pool
    ));
    assert!(!vm.try_step_typed_bundle(
        &make_bundle(TpuOpCode::AddF32, &[3, 3], 10),
        ElementType::S8,
        &mut regs,
        &mut pool
    ));
}

/// Exercises `step_while_bundle_typed` and missing-operand PRNG dynamic bounds fallbacks.
#[test]
fn test_typed_while_loop_and_missing_prng_bounds() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut last_res = Vec::new();

    let mut u_missing = make_bundle(TpuOpCode::Threefry2x32Fused, &[], 0);
    u_missing.attrs.prng_fusion = Some(RngDistributionFusionAttr::UniformF32 {
        key_mode: PrngKeyInputMode::PackedKey2xU32,
        half_lanes: 1,
        output_elems: 2,
        iota_counters: true,
        mantissa_shift: 9,
        const_minval_bits: None,
        const_maxval_bits: None,
    });
    let mut r_missing = make_bundle(TpuOpCode::Threefry2x32Fused, &[], 0);
    r_missing.attrs.prng_fusion = Some(RngDistributionFusionAttr::RandIntI32 {
        key_mode: PrngKeyInputMode::SplitKeyWords,
        half_lanes: 1,
        output_elems: 2,
        const_minval: None,
        const_maxval: None,
    });
    let mut one_reg = vec![TypedRegisterSlot::default()];
    assert!(vm.try_step_threefry_fused_typed(&u_missing, &mut one_reg, &mut pool));
    assert!(vm.try_step_threefry_fused_typed(&r_missing, &mut one_reg, &mut pool));

    let mut wb = make_bundle(TpuOpCode::While, &[0], 1);
    wb.attrs.while_state_slots = vec![1];
    wb.attrs.while_cond_slot = Some(2);
    wb.attrs.while_body_slots = vec![3];
    let mut cond_cmp = make_bundle(TpuOpCode::CompareLt, &[1, 4], 2);
    cond_cmp.attrs.input_shapes = vec![
        make_shape(ElementType::S32, &[1]),
        make_shape(ElementType::S32, &[1]),
    ];
    cond_cmp.attrs.output_shape = Some(make_shape(ElementType::Pred, &[1]));
    let mut body_inc = make_bundle(TpuOpCode::AddS32, &[1, 5], 3);
    body_inc.attrs.input_shapes = vec![
        make_shape(ElementType::S32, &[1]),
        make_shape(ElementType::S32, &[1]),
    ];
    body_inc.attrs.output_shape = Some(make_shape(ElementType::S32, &[1]));
    wb.attrs.sub_computations = vec![vec![cond_cmp], vec![body_inc]];
    let mut w_regs = vec![
        TypedRegisterSlot::I32(vec![0]),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::I32(vec![2]),
        TypedRegisterSlot::I32(vec![1]),
    ];
    vm.step_while_bundle_typed(&wb, ElementType::S32, &mut w_regs, &mut pool, &mut last_res);
    assert_eq!(
        w_regs.get(1).map(TypedRegisterSlot::as_i32_slice),
        Some(&[2_i32][..])
    );

    let wb_empty = make_bundle(TpuOpCode::While, &[99], 0);
    vm.step_while_bundle_typed(
        &wb_empty,
        ElementType::S32,
        &mut one_reg,
        &mut pool,
        &mut last_res,
    );
    let mut wb_oob = make_bundle(TpuOpCode::While, &[99], 0);
    wb_oob.attrs.while_state_slots = vec![99];
    wb_oob.attrs.while_cond_slot = Some(0);
    wb_oob.attrs.while_body_slots = vec![99];
    one_reg = vec![TypedRegisterSlot::Bytes(vec![1])];
    let clr_cond = TpuInstructionBundle {
        attrs: InstructionAttrs {
            constant_bytes: vec![0],
            ..InstructionAttrs::default()
        },
        ..make_bundle(TpuOpCode::Constant, &[], 0)
    };
    wb_oob.attrs.sub_computations = vec![Vec::new(), vec![clr_cond]];
    vm.step_while_bundle_typed(
        &wb_oob,
        ElementType::S32,
        &mut one_reg,
        &mut pool,
        &mut last_res,
    );
}

/// Exercises `step_conditional_bundle_typed` across indexed and predicate modes.
#[test]
fn test_typed_conditional_indexed_and_predicate() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut last_res = Vec::new();
    let br_first = TpuInstructionBundle {
        attrs: InstructionAttrs {
            constant_bytes: vec![10, 0, 0, 0],
            ..InstructionAttrs::default()
        },
        ..make_bundle(TpuOpCode::Constant, &[], 2)
    };
    let br_second = TpuInstructionBundle {
        attrs: InstructionAttrs {
            constant_bytes: vec![20, 0, 0, 0],
            ..InstructionAttrs::default()
        },
        ..make_bundle(TpuOpCode::Constant, &[], 3)
    };
    for (indexed, sel_slot, with_shape, with_br_outs) in [
        (true, Some(0_usize), true, true),
        (true, Some(1), false, true),
        (true, None, false, false),
        (false, Some(0), false, true),
        (false, Some(1), false, true),
        (false, None, false, true),
    ] {
        let mut cb = make_bundle(TpuOpCode::Conditional, sel_slot.as_slice(), 4);
        cb.attrs.conditional_is_indexed = indexed;
        if with_shape {
            cb.attrs.input_shapes = vec![make_shape(ElementType::S32, &[1])];
        }
        cb.attrs.sub_computations = vec![vec![br_first.clone()], vec![br_second.clone()]];
        if with_br_outs {
            cb.attrs.branch_output_slots = vec![vec![2, 99], vec![3]];
        }
        cb.attrs.conditional_result_slots = vec![4, 5];
        let mut c_regs = vec![
            TypedRegisterSlot::I32(vec![-1]),
            TypedRegisterSlot::I32(vec![0]),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
            TypedRegisterSlot::default(),
        ];
        vm.step_typed_bundle_list(
            std::slice::from_ref(&cb),
            ElementType::S32,
            &mut c_regs,
            &mut pool,
            &mut last_res,
        );
    }
}

/// Exercises `compute_top_level_slot_last_uses`, degenerate control-flow fallbacks, and `execute_compiled_program_typed_slots`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_liveness_bounds_fallbacks_and_duplicate_program_outputs() {
    let mut vm = TpuCoreVmState::new();
    let mut pool = ExecutionScratchPool::new();
    let mut last_res = Vec::new();

    let mut nested_child = make_bundle(TpuOpCode::Conditional, &[0], 1);
    nested_child.attrs.conditional_result_slots = vec![1];
    nested_child.attrs.branch_output_slots = vec![vec![0]];
    nested_child.attrs.sub_computations = vec![vec![make_bundle(TpuOpCode::Identity, &[0], 1)]];
    let mut parent_cf = make_bundle(TpuOpCode::While, &[0], 2);
    parent_cf.attrs.while_state_slots = vec![1];
    parent_cf.attrs.while_cond_slot = Some(2);
    parent_cf.attrs.while_body_slots = vec![1];
    parent_cf.attrs.branch_output_slots = vec![vec![1]];
    parent_cf.attrs.sub_computations = vec![vec![nested_child], Vec::new()];
    let dup_def1 = make_bundle(TpuOpCode::Identity, &[1], 3);
    let dup_def2 = make_bundle(TpuOpCode::Identity, &[1], 3);
    let bundles_for_lu = vec![parent_cf, dup_def1, dup_def2];
    let lu_full = TpuCoreVmState::compute_top_level_slot_last_uses(&bundles_for_lu, &[3], 5);
    assert_eq!(lu_full.get(1).copied(), Some(usize::MAX));
    assert_eq!(lu_full.get(3).copied(), Some(usize::MAX));
    let lu_empty = TpuCoreVmState::compute_top_level_slot_last_uses(&bundles_for_lu, &[3], 0);
    assert_eq!(lu_empty, Vec::<usize>::new());

    let while_no_state = make_bundle(TpuOpCode::While, &[0], 0);
    let mut while_single_sub = make_bundle(TpuOpCode::While, &[0], 0);
    while_single_sub.attrs.while_state_slots = vec![0];
    while_single_sub.attrs.sub_computations = vec![Vec::new()];
    let cond_no_results = make_bundle(TpuOpCode::Conditional, &[0], 0);
    let mut cond_no_subs = make_bundle(TpuOpCode::Conditional, &[0], 0);
    cond_no_subs.attrs.conditional_result_slots = vec![0];
    let mut multi_b = make_bundle(TpuOpCode::TopK, &[0], 0);
    multi_b.attrs.extra_output_shapes = vec![make_shape(ElementType::S32, &[1])];
    let oob_fb = make_bundle(TpuOpCode::Cholesky, &[99, 2], 99);
    let mut tiny_regs = vec![
        TypedRegisterSlot::F32(vec![4.0]),
        TypedRegisterSlot::default(),
    ];
    vm.step_typed_bundle_list_with_liveness(
        &[
            while_no_state,
            while_single_sub,
            cond_no_results,
            cond_no_subs,
            multi_b,
            oob_fb,
        ],
        ElementType::F32,
        &mut tiny_regs,
        &mut pool,
        &mut last_res,
        Some((0, &[5, 5, 5])),
    );

    let b_neg = make_bundle(TpuOpCode::NegF32, &[0], 1);
    let prog_dup = make_program(
        vec![b_neg],
        vec![1, 1],
        vec![make_shape(ElementType::F32, &[1])],
    );
    let outs_dup = vm.execute_compiled_program_typed_slots(
        &prog_dup,
        vec![TypedRegisterSlot::F32(vec![3.0])],
        3,
    );
    assert_eq!(outs_dup.len(), 3);

    let prog_empty_fb = make_program(Vec::new(), Vec::new(), Vec::new());
    let outs_empty = vm.execute_compiled_program_typed_slots(
        &prog_empty_fb,
        vec![TypedRegisterSlot::U32(vec![77])],
        1,
    );
    assert_eq!(outs_empty.len(), 1);

    let mut wb_fb = make_bundle(TpuOpCode::While, &[0], 0);
    wb_fb.attrs.while_state_slots = vec![0];
    wb_fb.attrs.while_cond_slot = Some(1);
    wb_fb.attrs.sub_computations = vec![Vec::new(), Vec::new()];
    let prog_w_fb = make_program(vec![wb_fb], Vec::new(), Vec::new());
    let outs_w_fb = vm.execute_compiled_program_typed_slots(
        &prog_w_fb,
        vec![
            TypedRegisterSlot::I32(vec![9]),
            TypedRegisterSlot::Bytes(vec![0]),
        ],
        1,
    );
    assert_eq!(outs_w_fb.len(), 1);

    let mut chip = MultiCoreChipVmState::new(TpuGeneration::V6e, 1024);
    assert_eq!(chip.generation, TpuGeneration::V6e);
    assert!(
        chip.execute_spmd_and_sparse_program(&prog_empty_fb, &[], &[])
            .is_err()
    );

    // Exercise large parallel F32 Iota (>= 262_144), F32 Rem (equal & scalar-broadcast), and Pred binary ops
    let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
        element_type: et,
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
        dims,
    };
    let mut pool = ExecutionScratchPool::default();
    let mut big_iota = make_bundle(TpuOpCode::Iota, &[], 0);
    big_iota.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![262_144]));
    let mut regs_big = vec![TypedRegisterSlot::Bytes(Vec::new()); 4];
    assert!(vm.try_step_typed_bundle(&big_iota, ElementType::F32, &mut regs_big, &mut pool));
    let big_slice = regs_big
        .first()
        .map_or(&[][..], TypedRegisterSlot::as_f32_slice);
    assert_eq!(big_slice.len(), 262_144);
    let bf16_big = emulator::simd_microkernels::convert_f32_bytes_to_bf16_fast(
        bytemuck::cast_slice::<f32, u8>(big_slice),
    );
    assert_eq!(bf16_big.len(), 262_144 * 2);

    let mut regs_pred = vec![
        TypedRegisterSlot::Bytes(vec![0, 1, 0, 1]),
        TypedRegisterSlot::Bytes(vec![1, 1, 0, 0]),
        TypedRegisterSlot::Bytes(vec![1]),
        TypedRegisterSlot::Bytes(vec![1, 0]),
        TypedRegisterSlot::F32(vec![7.5, -5.5]),
        TypedRegisterSlot::F32(vec![3.0, 2.0]),
        TypedRegisterSlot::F32(vec![2.0]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    for (op, dir) in [
        (TpuOpCode::CompareEq, "EQ"),
        (TpuOpCode::CompareEq, "NE"),
        (TpuOpCode::CompareLt, "LE"),
        (TpuOpCode::CompareGt, "GE"),
        (TpuOpCode::CompareLt, "LT"),
        (TpuOpCode::CompareGt, "GT"),
        (TpuOpCode::And, ""),
        (TpuOpCode::Or, ""),
        (TpuOpCode::XorBytes, ""),
    ] {
        let mut b_eq = make_bundle(op, &[0, 1], 7);
        b_eq.attrs.input_shapes = vec![
            mk_sh(ElementType::Pred, vec![4]),
            mk_sh(ElementType::Pred, vec![4]),
        ];
        b_eq.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![4]));
        b_eq.attrs.comparison_direction = String::from(dir);
        assert!(vm.try_step_typed_bundle(&b_eq, ElementType::Pred, &mut regs_pred, &mut pool));
    }
    let mut b_pred_splat = make_bundle(TpuOpCode::And, &[0, 2], 7);
    b_pred_splat.attrs.input_shapes = vec![
        mk_sh(ElementType::Pred, vec![4]),
        mk_sh(ElementType::Pred, vec![1]),
    ];
    b_pred_splat.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![4]));
    assert!(vm.try_step_typed_bundle(&b_pred_splat, ElementType::Pred, &mut regs_pred, &mut pool));

    let mut b_pred_mis = make_bundle(TpuOpCode::And, &[0, 3], 7);
    b_pred_mis.attrs.input_shapes = vec![
        mk_sh(ElementType::Pred, vec![4]),
        mk_sh(ElementType::Pred, vec![2]),
    ];
    b_pred_mis.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![4]));
    assert!(!vm.try_step_typed_bundle(&b_pred_mis, ElementType::Pred, &mut regs_pred, &mut pool));

    for rhs_slot in [5_usize, 6_usize] {
        let mut b_rem = make_bundle(TpuOpCode::Rem, &[4, rhs_slot], 7);
        b_rem.attrs.input_shapes = vec![
            mk_sh(ElementType::F32, vec![2]),
            mk_sh(ElementType::F32, vec![if rhs_slot == 5 { 2 } else { 1 }]),
        ];
        b_rem.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![2]));
        assert!(vm.try_step_typed_bundle(&b_rem, ElementType::F32, &mut regs_pred, &mut pool));
    }
}

/// Verifies `xla_tpu_rem_f32` edge cases, `copy_bytes_parallel_fast` (`>= 8 MiB` & `< 8 MiB`), and multi-threaded `>= 262_144`-element `BroadcastInDim`, `Compare*`,
///
/// `Select`, and `F32` binary ops.
#[test]
#[allow(clippy::too_many_lines)]
fn test_parallel_f32_ops_and_xla_tpu_rem_f32() {
    let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
        element_type: et,
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
        dims,
    };
    assert!((xla_tpu_rem_f32(10.0, 3.0) - 1.0).abs() < 1.0e-6);
    assert!(xla_tpu_rem_f32(10.0, 0.0).is_nan());
    assert!(xla_tpu_rem_f32(f32::INFINITY, 3.0).is_nan());
    assert!((xla_tpu_rem_f32(1.0e-32, 1.0e-31) - (1.0e-32_f32 % 1.0e-31_f32)).abs() < 1.0e-35);
    assert!(xla_tpu_rem_f32(f32::MAX, 1.0e-10).is_finite());
    // Check large integer multiple wrapping (`16383 * 16384 % 25` on TPU VPU)
    let r_large = xla_tpu_rem_f32(16_383.0 * 16_384.0, 25.0);
    assert!(r_large.abs() < 25.0);

    let mut empty_dst = [0_u8; 0];
    copy_bytes_parallel_fast(&[], &mut empty_dst);
    let big_len = PARALLEL_MEMCPY_THRESHOLD_BYTES + 4096;
    let big_src = vec![0x5A_u8; big_len];
    let mut big_dst = vec![0_u8; big_len];
    copy_bytes_parallel_fast(&big_src, &mut big_dst);
    assert_eq!(big_dst.first().copied(), Some(0x5A));
    assert_eq!(big_dst.last().copied(), Some(0x5A));

    let mut pool = ExecutionScratchPool::new();
    let slot_big_b = TypedRegisterSlot::Bytes(big_src);
    let pooled_b = slot_big_b.to_le_bytes_pooled(&mut pool);
    assert_eq!(pooled_b.len(), big_len);
    let slot_big_f = TypedRegisterSlot::F32(vec![1.5_f32; big_len / 4]);
    let pooled_f = slot_big_f.to_le_bytes_pooled(&mut pool);
    assert_eq!(pooled_f.len(), big_len);

    let n_par = 262_144_usize;
    let n_i64 = 262_144_i64;
    let mut vm = TpuCoreVmState::new();
    let mut regs = vec![
        TypedRegisterSlot::F32(vec![2.5_f32]),
        TypedRegisterSlot::F32(vec![3.0_f32; n_par]),
        TypedRegisterSlot::Bytes(vec![1_u8; n_par]),
        TypedRegisterSlot::default(),
    ];

    let mut b_bcast = make_bundle(TpuOpCode::BroadcastInDim, &[0], 3);
    b_bcast.attrs.input_shapes = vec![mk_sh(ElementType::F32, vec![1])];
    b_bcast.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![n_i64]));
    assert!(vm.try_step_typed_bundle(&b_bcast, ElementType::F32, &mut regs, &mut pool));

    for (lhs_s, rhs_s) in [(3_usize, 1_usize), (3_usize, 0_usize)] {
        let mut b_add = make_bundle(TpuOpCode::AddF32, &[lhs_s, rhs_s], 3);
        b_add.attrs.input_shapes = vec![
            mk_sh(ElementType::F32, vec![n_i64]),
            mk_sh(ElementType::F32, vec![if rhs_s == 1 { n_i64 } else { 1 }]),
        ];
        b_add.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![n_i64]));
        assert!(vm.try_step_typed_bundle(&b_add, ElementType::F32, &mut regs, &mut pool));
    }

    for (op, dir) in [
        (TpuOpCode::CompareEq, "EQ"),
        (TpuOpCode::CompareEq, "NE"),
        (TpuOpCode::CompareLt, "LT"),
        (TpuOpCode::CompareLt, "LE"),
        (TpuOpCode::CompareGt, "GT"),
        (TpuOpCode::CompareGt, "GE"),
    ] {
        let mut b_cmp = make_bundle(op, &[1, 0], 2);
        b_cmp.attrs.comparison_direction = String::from(dir);
        b_cmp.attrs.input_shapes = vec![
            mk_sh(ElementType::F32, vec![n_i64]),
            mk_sh(ElementType::F32, vec![1]),
        ];
        b_cmp.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![n_i64]));
        assert!(vm.try_step_typed_bundle(&b_cmp, ElementType::F32, &mut regs, &mut pool));
    }

    let mut b_sel = make_bundle(TpuOpCode::Select, &[2, 1, 0], 3);
    b_sel.attrs.input_shapes = vec![
        mk_sh(ElementType::Pred, vec![n_i64]),
        mk_sh(ElementType::F32, vec![n_i64]),
        mk_sh(ElementType::F32, vec![1]),
    ];
    b_sel.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![n_i64]));
    assert!(vm.try_step_typed_bundle(&b_sel, ElementType::F32, &mut regs, &mut pool));

    // Parallel S32/U32 Iota, Convert, binary, Compare*, and S32/U32/Pred Select
    let run_par_s32_u32_ops = |vm: &mut TpuCoreVmState,
                               regs: &mut Vec<TypedRegisterSlot>,
                               pool: &mut ExecutionScratchPool| {
        for et in [ElementType::S32, ElementType::U32] {
            let mut b_io = make_bundle(TpuOpCode::Iota, &[], 3);
            b_io.attrs.output_shape = Some(mk_sh(et, vec![n_i64]));
            assert!(vm.try_step_typed_bundle(&b_io, et, regs, pool));

            let mut b_cv = make_bundle(TpuOpCode::Convert, &[3], 1);
            b_cv.attrs.input_shapes = vec![mk_sh(et, vec![n_i64])];
            b_cv.attrs.output_shape = Some(mk_sh(ElementType::F32, vec![n_i64]));
            assert!(vm.try_step_typed_bundle(&b_cv, ElementType::F32, regs, pool));
        }

        if let Some(r0) = regs.get_mut(0) {
            *r0 = TypedRegisterSlot::I32(vec![17_i32]);
        }
        let mut b_io_s32 = make_bundle(TpuOpCode::Iota, &[], 1);
        b_io_s32.attrs.output_shape = Some(mk_sh(ElementType::S32, vec![n_i64]));
        assert!(vm.try_step_typed_bundle(&b_io_s32, ElementType::S32, regs, pool));

        for (lhs_s, rhs_s) in [(1_usize, 1_usize), (1_usize, 0_usize)] {
            let mut b_rem = make_bundle(TpuOpCode::Rem, &[lhs_s, rhs_s], 3);
            b_rem.attrs.input_shapes = vec![
                mk_sh(ElementType::S32, vec![n_i64]),
                mk_sh(ElementType::S32, vec![if rhs_s == 1 { n_i64 } else { 1 }]),
            ];
            b_rem.attrs.output_shape = Some(mk_sh(ElementType::S32, vec![n_i64]));
            assert!(vm.try_step_typed_bundle(&b_rem, ElementType::S32, regs, pool));
        }

        let mut b_cmp_s32 = make_bundle(TpuOpCode::CompareLt, &[1, 0], 2);
        b_cmp_s32.attrs.comparison_direction = String::from("LT");
        b_cmp_s32.attrs.input_shapes = vec![
            mk_sh(ElementType::S32, vec![n_i64]),
            mk_sh(ElementType::S32, vec![1]),
        ];
        b_cmp_s32.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![n_i64]));
        assert!(vm.try_step_typed_bundle(&b_cmp_s32, ElementType::S32, regs, pool));

        let mut b_sel_s32 = make_bundle(TpuOpCode::Select, &[2, 1, 0], 3);
        b_sel_s32.attrs.input_shapes = vec![
            mk_sh(ElementType::Pred, vec![n_i64]),
            mk_sh(ElementType::S32, vec![n_i64]),
            mk_sh(ElementType::S32, vec![1]),
        ];
        b_sel_s32.attrs.output_shape = Some(mk_sh(ElementType::S32, vec![n_i64]));
        assert!(vm.try_step_typed_bundle(&b_sel_s32, ElementType::S32, regs, pool));
    };
    run_par_s32_u32_ops(&mut vm, &mut regs, &mut pool);

    let mut small_regs = vec![
        TypedRegisterSlot::Bytes(vec![1_u8, 0_u8]),
        TypedRegisterSlot::I32(vec![10_i32, 20_i32]),
        TypedRegisterSlot::I32(vec![30_i32]),
        TypedRegisterSlot::U32(vec![11_u32, 22_u32]),
        TypedRegisterSlot::U32(vec![33_u32]),
        TypedRegisterSlot::Bytes(vec![0_u8, 1_u8]),
        TypedRegisterSlot::default(),
    ];
    let mut sel_signed = make_bundle(TpuOpCode::Select, &[0, 1, 2], 6);
    sel_signed.attrs.output_shape = Some(mk_sh(ElementType::S32, vec![2]));
    assert!(vm.try_step_typed_bundle(&sel_signed, ElementType::S32, &mut small_regs, &mut pool));
    assert_eq!(
        small_regs.get(6).map(TypedRegisterSlot::as_i32_slice),
        Some(&[10_i32, 30_i32][..])
    );

    let mut sel_unsigned = make_bundle(TpuOpCode::Select, &[0, 3, 4], 6);
    sel_unsigned.attrs.output_shape = Some(mk_sh(ElementType::U32, vec![2]));
    assert!(vm.try_step_typed_bundle(&sel_unsigned, ElementType::U32, &mut small_regs, &mut pool));
    assert_eq!(
        small_regs.get(6).map(TypedRegisterSlot::as_u32_slice),
        Some(&[11_u32, 33_u32][..])
    );

    let mut sel_bool = make_bundle(TpuOpCode::Select, &[0, 5, 0], 6);
    sel_bool.attrs.output_shape = Some(mk_sh(ElementType::Pred, vec![2]));
    assert!(vm.try_step_typed_bundle(&sel_bool, ElementType::Pred, &mut small_regs, &mut pool));
    assert_eq!(
        small_regs.get(6).map(TypedRegisterSlot::as_bytes_slice),
        Some(&[0_u8, 0_u8][..])
    );
}
