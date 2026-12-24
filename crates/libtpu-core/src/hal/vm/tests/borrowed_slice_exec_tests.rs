//! Unit tests for borrowed HBM slice execution, stationary slice caching, and donations.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises `take_zeroed_*` undersized re-push, `>= 8 MiB` parallel memcpy & pooled serialization, `xla_tpu_rem_f32` edge cases,
///
/// typed FP8/BF16/FlashAttention/SlicedDiagonalDot, and borrowed slices.
#[test]
#[allow(clippy::similar_names)]
#[allow(clippy::too_many_lines)]
fn test_vm_remaining_parallel_and_borrowed_slice_paths() -> LibTpuResult<()> {
    use crate::compiler::opcode::{
        FlashAttentionFusionAttr, SlicedDiagonalDotAttr, SparseCoreEmbeddingUpdateAttr,
    };
    use crate::types::{AccumulationTreeOrder, AttentionMaskKind, GqaHeadRatio};

    // 1. `take_zeroed_{bytes,f32,i32,u32}` undersized re-push & exact reuse
    let mut pool = ExecutionScratchPool::new();
    pool.recycle_bytes(Vec::with_capacity(8));
    assert_eq!(pool.take_zeroed_bytes(64).len(), 64);
    pool.recycle_bytes(Vec::with_capacity(128));
    assert_eq!(pool.take_zeroed_bytes(32).len(), 32);

    pool.recycle_f32(Vec::with_capacity(8));
    assert_eq!(pool.take_zeroed_f32(64).len(), 64);
    pool.recycle_f32(Vec::with_capacity(128));
    assert_eq!(pool.take_zeroed_f32(32).len(), 32);

    pool.recycle_i32(Vec::with_capacity(8));
    assert_eq!(pool.take_zeroed_i32(64).len(), 64);
    pool.recycle_i32(Vec::with_capacity(128));
    assert_eq!(pool.take_zeroed_i32(32).len(), 32);

    pool.recycle_u32(Vec::with_capacity(8));
    assert_eq!(pool.take_zeroed_u32(64).len(), 64);
    pool.recycle_u32(Vec::with_capacity(128));
    assert_eq!(pool.take_zeroed_u32(32).len(), 32);

    // 2. `copy_bytes_parallel_fast` (`0` bytes & `>= 8 MiB`) and `to_le_bytes_pooled` `>= 8 MiB`
    copy_bytes_parallel_fast(&[], &mut []);
    let big_elems = PARALLEL_MEMCPY_THRESHOLD_BYTES / 4;
    for big_slot in [
        TypedRegisterSlot::Bytes(vec![7_u8; PARALLEL_MEMCPY_THRESHOLD_BYTES]),
        TypedRegisterSlot::F32(vec![1.0_f32; big_elems]),
        TypedRegisterSlot::I32(vec![-3_i32; big_elems]),
        TypedRegisterSlot::U32(vec![5_u32; big_elems]),
    ] {
        let out_b = big_slot.to_le_bytes_pooled(&mut pool);
        assert_eq!(out_b.len(), PARALLEL_MEMCPY_THRESHOLD_BYTES);
        pool.recycle_bytes(out_b);
    }

    // 3. `xla_tpu_rem_f32`: non-finite, `ay < 1e-30`, `!q.is_finite()`, and `r.abs() >= ay` (`7.0 % 7.0`)
    assert!(xla_tpu_rem_f32(f32::NAN, 2.0).is_nan());
    assert!(xla_tpu_rem_f32(2.0, 0.0).is_nan());
    assert_eq!(xla_tpu_rem_f32(0.0, 1.0e-35_f32), 0.0_f32);
    let _ = xla_tpu_rem_f32(1.0e30_f32, 1.0e-20_f32);
    assert_eq!(xla_tpu_rem_f32(7.0_f32, 7.0_f32), 0.0_f32);
    assert_eq!(xla_tpu_rem_f32(5.5_f32, 2.0_f32), 1.5_f32);

    // 4. `try_step_typed_bundle`: `Convert` (FP8/BF16 <-> F32 & U32<->S32 fail), scalar `BroadcastInDim`
    //    (`F32` parallel 0.0 & 2.5, `U32`/`S32`/`Pred` 0 & non-zero, `F64` false), parallel `S32`/`Pred`/`F32`
    //    binary/compare, `Select` guard failures, `FlashAttentionFused`, and `SlicedDiagonalDot`
    let mut vm = TpuCoreVmState::new();
    let n_par = 262_144_usize;
    let n_i64 = i64::try_from(n_par).unwrap_or(262_144);
    let mut cv_regs = vec![
        TypedRegisterSlot::Bytes(vec![0x00, 0x3F, 0x80, 0x3F]),
        TypedRegisterSlot::F32(vec![1.0_f32, -2.0_f32]),
        TypedRegisterSlot::Bytes(vec![1_u8, 2_u8, 3_u8]), // invalid 3-byte for U32<->S32
        TypedRegisterSlot::default(),
    ];
    for (in_et, out_et, slot, expected) in [
        (ElementType::Bf16, ElementType::F32, 0_usize, true),
        (ElementType::F8E4M3Fn, ElementType::F32, 0, true),
        (ElementType::F8E5M2, ElementType::F32, 0, true),
        (ElementType::F32, ElementType::Bf16, 1, true),
        (ElementType::F32, ElementType::Bf16, 0, true),
        (ElementType::F32, ElementType::F8E4M3Fn, 1, true),
        (ElementType::Bf16, ElementType::F8E4M3Fn, 0, true),
        (ElementType::U32, ElementType::S32, 2, false),
    ] {
        let mut b = make_bundle(TpuOpCode::Convert, &[slot], 3);
        b.attrs.input_shapes = vec![make_shape(in_et, &[2])];
        b.attrs.output_shape = Some(make_shape(out_et, &[2]));
        assert_eq!(
            vm.try_step_typed_bundle(&b, out_et, &mut cv_regs, &mut pool),
            expected
        );
    }

    let mut bc_regs = vec![
        TypedRegisterSlot::F32(vec![0.0_f32]),
        TypedRegisterSlot::F32(vec![2.5_f32]),
        TypedRegisterSlot::U32(vec![0_u32]),
        TypedRegisterSlot::U32(vec![7_u32]),
        TypedRegisterSlot::I32(vec![0_i32]),
        TypedRegisterSlot::I32(vec![-5_i32]),
        TypedRegisterSlot::Bytes(vec![0_u8]),
        TypedRegisterSlot::Bytes(vec![1_u8]),
        TypedRegisterSlot::F64(vec![1.0_f64]),
        TypedRegisterSlot::default(),
    ];
    for (et, slot, count, ok) in [
        (ElementType::F32, 0_usize, n_i64, true),
        (ElementType::F32, 1, n_i64, true),
        (ElementType::F32, 0, 8, true),
        (ElementType::F32, 1, 8, true),
        (ElementType::U32, 2, 8, true),
        (ElementType::U32, 3, 8, true),
        (ElementType::S32, 4, 8, true),
        (ElementType::S32, 5, 8, true),
        (ElementType::Pred, 6, 8, true),
        (ElementType::Pred, 7, 8, true),
        (ElementType::F64, 8, 8, false),
    ] {
        let mut b = make_bundle(TpuOpCode::BroadcastInDim, &[slot], 9);
        b.attrs.input_shapes = vec![make_shape(et, &[1])];
        b.attrs.output_shape = Some(make_shape(et, &[count]));
        assert_eq!(
            vm.try_step_typed_bundle(&b, et, &mut bc_regs, &mut pool),
            ok
        );
    }

    // Parallel `S32` same-len binary & `Compare*` (`NE`, `LE`, `GE`, `EQ`, `LT`, `GT`),
    // parallel `Pred` (`same_len` & broadcast `CompareLt` + `And`/`Or`/`XorBytes`),
    // and parallel `F32` scalar-broadcast binary (`[262_144, 1]`)
    let mut par_regs = vec![
        TypedRegisterSlot::I32(vec![3_i32; n_par]),
        TypedRegisterSlot::I32(vec![2_i32; n_par]),
        TypedRegisterSlot::Bytes(vec![1_u8; n_par]),
        TypedRegisterSlot::Bytes(vec![0_u8; n_par]),
        TypedRegisterSlot::Bytes(vec![1_u8]),
        TypedRegisterSlot::F32(vec![4.0_f32; n_par]),
        TypedRegisterSlot::F32(vec![2.0_f32]),
        TypedRegisterSlot::default(),
    ];
    let mut b_s32_same = make_bundle(TpuOpCode::AddS32, &[0, 1], 7);
    b_s32_same.attrs.input_shapes = vec![
        make_shape(ElementType::S32, &[n_i64]),
        make_shape(ElementType::S32, &[n_i64]),
    ];
    b_s32_same.attrs.output_shape = Some(make_shape(ElementType::S32, &[n_i64]));
    assert!(vm.try_step_typed_bundle(&b_s32_same, ElementType::S32, &mut par_regs, &mut pool));

    for (cop, cdir) in [
        (TpuOpCode::CompareEq, "NE"),
        (TpuOpCode::CompareEq, "LE"),
        (TpuOpCode::CompareEq, "GE"),
        (TpuOpCode::CompareEq, "EQ"),
        (TpuOpCode::CompareLt, "LT"),
        (TpuOpCode::CompareGt, "GT"),
    ] {
        let mut bc = make_bundle(cop, &[0, 1], 7);
        bc.attrs.comparison_direction = String::from(cdir);
        bc.attrs.input_shapes = vec![
            make_shape(ElementType::S32, &[n_i64]),
            make_shape(ElementType::S32, &[n_i64]),
        ];
        bc.attrs.output_shape = Some(make_shape(ElementType::Pred, &[n_i64]));
        assert!(vm.try_step_typed_bundle(&bc, ElementType::Pred, &mut par_regs, &mut pool));
    }

    for (pop, rhs_slot, rhs_len) in [
        (TpuOpCode::And, 3_usize, n_i64),
        (TpuOpCode::Or, 4, 1),
        (TpuOpCode::XorBytes, 3, n_i64),
        (TpuOpCode::CompareLt, 4, 1),
    ] {
        let mut bp = make_bundle(pop, &[2, rhs_slot], 7);
        bp.attrs.input_shapes = vec![
            make_shape(ElementType::Pred, &[n_i64]),
            make_shape(ElementType::Pred, &[rhs_len]),
        ];
        bp.attrs.output_shape = Some(make_shape(ElementType::Pred, &[n_i64]));
        assert!(vm.try_step_typed_bundle(&bp, ElementType::Pred, &mut par_regs, &mut pool));
    }

    let mut bf_bcast = make_bundle(TpuOpCode::AddF32, &[5, 6], 7);
    bf_bcast.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[n_i64]),
        make_shape(ElementType::F32, &[1]),
    ];
    bf_bcast.attrs.output_shape = Some(make_shape(ElementType::F32, &[n_i64]));
    assert!(vm.try_step_typed_bundle(&bf_bcast, ElementType::F32, &mut par_regs, &mut pool));

    // `Select` guard rejections across `S32`, `U32`, `Pred`, and `F32`
    let mut bad_sel_regs = vec![
        TypedRegisterSlot::Bytes(vec![1_u8, 0_u8]),
        TypedRegisterSlot::F64(vec![1.0_f64]), // unpromotable to i32/u32/f32
        TypedRegisterSlot::I32(vec![1, 2, 3]),
        TypedRegisterSlot::U32(vec![1, 2, 3]),
        TypedRegisterSlot::Bytes(vec![1, 0, 1]),
        TypedRegisterSlot::F32(vec![1.0, 2.0, 3.0]),
        TypedRegisterSlot::default(),
    ];
    for (et, s1, s2) in [
        (ElementType::S32, 1_usize, 2_usize),
        (ElementType::S32, 2, 2), // cond len 2 != vals len 3
        (ElementType::U32, 1, 3),
        (ElementType::U32, 3, 3),
        (ElementType::Pred, 4, 4),
        (ElementType::F32, 1, 5),
        (ElementType::F32, 5, 5),
    ] {
        let mut b_bad = make_bundle(TpuOpCode::Select, &[0, s1, s2], 6);
        b_bad.attrs.output_shape = Some(make_shape(et, &[2]));
        assert!(!vm.try_step_typed_bundle(&b_bad, et, &mut bad_sel_regs, &mut pool));
    }

    // `FlashAttentionFused` and `SlicedDiagonalDot` in `try_step_typed_bundle`
    let mut fa_regs = vec![
        TypedRegisterSlot::F32(vec![0.5_f32; 4]),
        TypedRegisterSlot::Bytes(ElementType::Bf16.pack_from_f64_slice(&[0.5; 4])),
        TypedRegisterSlot::Bytes(vec![1_u8; 4]),
        TypedRegisterSlot::default(),
    ];
    let mut b_fa = make_bundle(TpuOpCode::FlashAttentionFused, &[0, 1, 1, 2], 3);
    b_fa.attrs.flash_attention = Some(FlashAttentionFusionAttr {
        batch_size: 1,
        num_q_heads: 1,
        num_kv_heads: 1,
        gqa_ratio: GqaHeadRatio(1),
        q_seq_len: 2,
        kv_seq_len: 2,
        head_dim: 2,
        scale_bits: 0.5_f32.to_bits(),
        mask_kind: AttentionMaskKind::ExplicitBooleanMask,
        quantize_probs_bf16: false,
    });
    b_fa.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[1, 1, 2, 2]),
        make_shape(ElementType::Bf16, &[1, 1, 2, 2]),
        make_shape(ElementType::Bf16, &[1, 1, 2, 2]),
        make_shape(ElementType::Pred, vec![2, 2].as_slice()),
    ];
    b_fa.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 1, 2, 2]));
    assert!(vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut fa_regs, &mut pool));

    let mut b_sd = make_bundle(TpuOpCode::SlicedDiagonalDot, &[0, 0], 3);
    b_sd.attrs.sliced_diagonal_dot = Some(SlicedDiagonalDotAttr {
        rows_m: 2,
        inner_k: 2,
        cols_n: 2,
        diag_start: 0,
        diag_count: 2,
        diag_stride: 1,
        lhs_quantize_fp8_e4m3: false,
        rhs_quantize_fp8_e4m3: false,
        tree_order: AccumulationTreeOrder::SystolicTile128,
    });
    b_sd.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[2, 2]),
        make_shape(ElementType::F32, &[2, 2]),
    ];
    b_sd.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
    assert!(vm.try_step_typed_bundle(&b_sd, ElementType::F32, &mut fa_regs, &mut pool));

    // 5. `can_execute_program_with_borrowed_slices`, `execute_compiled_program_borrowed_slices`,
    //    and `validate_program_embedding_bounds`
    let empty_prog = make_program(
        Vec::new(),
        vec![0],
        vec![make_shape(ElementType::F32, &[4])],
    );
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &empty_prog
    ));
    assert_eq!(
        vm.execute_compiled_program_borrowed_slices(&empty_prog, &[&[1_u8, 2, 3, 4]], 2)?
            .len(),
        2
    );

    for (op, in_et, out_et, expected) in [
        (TpuOpCode::Iota, ElementType::F32, ElementType::F32, true),
        (TpuOpCode::Iota, ElementType::F64, ElementType::F64, false),
        (
            TpuOpCode::DotGeneralF32,
            ElementType::F32,
            ElementType::F32,
            true,
        ),
        (
            TpuOpCode::Convert,
            ElementType::F32,
            ElementType::Bf16,
            true,
        ),
        (TpuOpCode::Convert, ElementType::S32, ElementType::F32, true),
        (
            TpuOpCode::Convert,
            ElementType::S32,
            ElementType::S64,
            false,
        ),
        (TpuOpCode::AddF32, ElementType::F32, ElementType::F32, true),
        (TpuOpCode::Sine, ElementType::F32, ElementType::F32, true),
        (
            TpuOpCode::Threefry2x32Fused,
            ElementType::U32,
            ElementType::F32,
            true,
        ),
        (
            TpuOpCode::BitcastConvert,
            ElementType::U32,
            ElementType::F32,
            true,
        ),
        (
            TpuOpCode::Transpose,
            ElementType::F32,
            ElementType::F32,
            true,
        ),
        (
            TpuOpCode::Transpose,
            ElementType::S4,
            ElementType::S4,
            false,
        ),
    ] {
        let mut b = make_bundle(op, &[0, 0], 1);
        b.attrs.input_shapes = vec![make_shape(in_et, &[32])];
        b.attrs.output_shape = Some(make_shape(out_et, &[32]));
        let p = make_program(vec![b], vec![1], vec![make_shape(out_et, &[32])]);
        assert_eq!(
            TpuCoreVmState::can_execute_program_with_borrowed_slices(&p),
            expected
        );
    }

    // `Identity` `Cow::Borrowed` with `>= 8 MiB` output (`clone_fast` parallel memcpy) + `AddF32` `Cow::Owned`
    let id_big_len = PARALLEL_MEMCPY_THRESHOLD_BYTES;
    let mut b_id_big = make_bundle(TpuOpCode::Identity, &[0], 1);
    b_id_big.attrs.output_shape = Some(make_shape(
        ElementType::U8,
        &[i64::try_from(id_big_len).unwrap_or(1)],
    ));
    let prog_id_big = make_program(
        vec![b_id_big],
        vec![1],
        vec![make_shape(
            ElementType::U8,
            &[i64::try_from(id_big_len).unwrap_or(1)],
        )],
    );
    let big_in_bytes = vec![0xAB_u8; id_big_len];
    let borrowed_big_out =
        vm.execute_compiled_program_borrowed_slices(&prog_id_big, &[&big_in_bytes], 1)?;
    assert_eq!(borrowed_big_out.first().map(Vec::len), Some(id_big_len));

    let b_owned = make_bundle(TpuOpCode::AddF32, &[0, 0], 1);
    let prog_owned = make_program(
        vec![b_owned],
        vec![1],
        vec![make_shape(ElementType::F32, &[1])],
    );
    assert_eq!(
        vm.execute_compiled_program_borrowed_slices(&prog_owned, &[&1.0_f32.to_le_bytes()], 1,)?
            .len(),
        1
    );

    // `SparseCoreEmbeddingUpdateFused` in `execute_compiled_program_borrowed_slices` & `validate_program_embedding_bounds`
    let mut b_sc = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 1, 2, 3], 4);
    let b_sc_no_attr = b_sc.clone();
    b_sc.attrs.sparsecore_embedding_update = Some(Box::new(SparseCoreEmbeddingUpdateAttr {
        table_rows: 4,
        feature_width: 2,
        scatter_overwrite: false,
        has_probe_gather: true,
        probe_col_start: 0,
        probe_col_limit: 2,
        probe_col_stride: 1,
    }));
    b_sc.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[4, 2]),
        make_shape(ElementType::S32, &[1, 1]),
        make_shape(ElementType::F32, &[1, 2]),
        make_shape(ElementType::S32, &[1, 1]),
    ];
    let prog_sc = make_program(
        vec![
            make_bundle(TpuOpCode::Identity, &[0], 0),
            b_sc_no_attr,
            b_sc,
        ],
        vec![4],
        vec![make_shape(ElementType::F32, &[1, 2])],
    );
    assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &prog_sc
    ));
    let tbl_b = vec![0_u8; 32];
    let upd_b = vec![0_u8; 8];
    let ok_b = 1_i32.to_le_bytes();
    let bad_b = 9_i32.to_le_bytes();
    TpuCoreVmState::validate_program_embedding_bounds(&prog_sc, &[&tbl_b, &ok_b, &upd_b, &ok_b])?;
    assert!(
        TpuCoreVmState::validate_program_embedding_bounds(
            &prog_sc,
            &[&tbl_b, &bad_b, &upd_b, &ok_b],
        )
        .is_err()
    );
    assert!(
        TpuCoreVmState::validate_program_embedding_bounds(
            &prog_sc,
            &[&tbl_b, &ok_b, &upd_b, &bad_b],
        )
        .is_err()
    );
    assert_eq!(
        vm.execute_compiled_program_borrowed_slices(&prog_sc, &[&tbl_b, &ok_b, &upd_b, &ok_b], 1,)?
            .len(),
        1
    );
    assert!(
        vm.execute_compiled_program_borrowed_slices(&prog_sc, &[&tbl_b, &bad_b, &upd_b, &ok_b], 1,)
            .is_err()
    );

    // Exercise remaining `xla_tpu_rem_f32`, VLIW untyped `ReduceMax`/`ReduceMin`/`Select`,
    // typed guard fallbacks, `Select` parallel `c == 0` branch, and negative/partial embedding bounds.
    assert!(xla_tpu_rem_f32(1.0_f32, f32::INFINITY).is_finite());
    assert_eq!(xla_tpu_rem_f32(2_686_976.0_f32, 41.0_f32), 0.0_f32);

    // Untyped `step_vliw_bundle` (`ReduceMax`, `ReduceMin`, and `Select` with `a == 0.0`)
    let zero16 = [0_u8; 16];
    let one16 = [1_u8; 16];
    vm.vreg_tiles.insert(0, zero16.to_vec());
    vm.vreg_tiles.insert(1, one16.to_vec());
    vm.vreg_tiles.insert(2, zero16.to_vec());
    for ir_b in [
        make_bundle(TpuOpCode::ReduceMax, &[0], 1),
        make_bundle(TpuOpCode::ReduceMin, &[0], 1),
        make_bundle(TpuOpCode::Select, &[0, 1, 2], 3),
    ] {
        let llo_b = crate::compiler::llo::LloBundle::from_ir_bundle(&ir_b)?;
        vm.step_vliw_bundle(&llo_b);
    }

    // `valid_ternary_broadcast_lens` edge cases
    assert_eq!(TpuCoreVmState::valid_ternary_broadcast_lens(0, 0, 0), None);
    assert_eq!(TpuCoreVmState::valid_ternary_broadcast_lens(2, 4, 4), None);
    assert_eq!(TpuCoreVmState::valid_ternary_broadcast_lens(4, 2, 4), None);
    assert_eq!(TpuCoreVmState::valid_ternary_broadcast_lens(4, 4, 2), None);
    assert_eq!(
        TpuCoreVmState::valid_ternary_broadcast_lens(1, 4, 1),
        Some(4)
    );
    assert_eq!(
        TpuCoreVmState::valid_ternary_broadcast_lens(4, 4, 4),
        Some(4)
    );

    // Typed fast-path fallbacks via `try_step_typed_bundle`
    let mut pool = ExecutionScratchPool::default();
    let mut b_conv_fp8_cross = make_bundle(TpuOpCode::Convert, &[0], 1);
    b_conv_fp8_cross.attrs.input_shapes = vec![make_shape(ElementType::F8E5M2, &[2])];
    b_conv_fp8_cross.attrs.output_shape = Some(make_shape(ElementType::F8E4M3Fn, &[2]));
    let mut regs_fp8_cross = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 2]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(
        &b_conv_fp8_cross,
        ElementType::F8E4M3Fn,
        &mut regs_fp8_cross,
        &mut pool
    ));
    let mut b_conv_f64 = make_bundle(TpuOpCode::Convert, &[0], 1);
    b_conv_f64.attrs.input_shapes = vec![make_shape(ElementType::F64, &[1])];
    b_conv_f64.attrs.output_shape = Some(make_shape(ElementType::F64, &[1]));
    let mut regs_f64 = vec![
        TypedRegisterSlot::F64(vec![1.0_f64]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_conv_f64, ElementType::F64, &mut regs_f64, &mut pool));

    let mut b_tr_id = make_bundle(TpuOpCode::Transpose, &[0], 1);
    b_tr_id.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
    b_tr_id.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 2]));
    b_tr_id.attrs.permutation = vec![0, 1];
    let mut regs_f32_4 = vec![
        TypedRegisterSlot::F32(vec![1.0_f32; 4]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_tr_id, ElementType::F32, &mut regs_f32_4, &mut pool));

    // `-0.0_f32` scalar `BroadcastInDim` (small `< 262_144` and parallel `>= 262_144`)
    let mut b_bc_small = make_bundle(TpuOpCode::BroadcastInDim, &[0], 1);
    b_bc_small.attrs.input_shapes = vec![make_shape(ElementType::F32, &[1])];
    b_bc_small.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
    let mut regs_neg_zero = vec![
        TypedRegisterSlot::F32(vec![-0.0_f32]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(vm.try_step_typed_bundle(&b_bc_small, ElementType::F32, &mut regs_neg_zero, &mut pool));
    let mut b_bc_big = b_bc_small.clone();
    b_bc_big.attrs.output_shape = Some(make_shape(ElementType::F32, &[262_144]));
    assert!(vm.try_step_typed_bundle(&b_bc_big, ElementType::F32, &mut regs_neg_zero, &mut pool));

    // 1D->2D `BroadcastInDim` col mismatch (`src.len() != cols`)
    let mut b_bc_col_mis = make_bundle(TpuOpCode::BroadcastInDim, &[0], 1);
    b_bc_col_mis.attrs.input_shapes = vec![make_shape(ElementType::F32, &[3])];
    b_bc_col_mis.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 4]));
    b_bc_col_mis.attrs.broadcast_dims = vec![1];
    let mut regs_f32_3 = vec![
        TypedRegisterSlot::F32(vec![1.0_f32; 3]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_bc_col_mis, ElementType::F32, &mut regs_f32_3, &mut pool));

    // 1D `Slice` with `stride == 2` + 2D `BF16` `Slice` (valid + short-src + F32 unaligned fallback)
    let mut b_sl_str2 = make_bundle(TpuOpCode::Slice, &[0], 1);
    b_sl_str2.attrs.slice_starts = vec![0];
    b_sl_str2.attrs.slice_limits = vec![4];
    b_sl_str2.attrs.slice_strides = vec![2];
    assert!(!vm.try_step_typed_bundle(&b_sl_str2, ElementType::F32, &mut regs_f32_4, &mut pool));
    let mut b_sl_bf16_2d = make_bundle(TpuOpCode::Slice, &[0], 1);
    b_sl_bf16_2d.attrs.input_shapes = vec![make_shape(ElementType::Bf16, &[2, 4])];
    b_sl_bf16_2d.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2, 2]));
    b_sl_bf16_2d.attrs.slice_starts = vec![0, 1];
    b_sl_bf16_2d.attrs.slice_limits = vec![2, 3];
    b_sl_bf16_2d.attrs.slice_strides = vec![1, 1];
    let mut regs_bf16_2x4 = vec![
        TypedRegisterSlot::Bytes((0_u8..16_u8).collect()),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(vm.try_step_typed_bundle(
        &b_sl_bf16_2d,
        ElementType::Bf16,
        &mut regs_bf16_2x4,
        &mut pool
    ));
    assert_eq!(
        regs_bf16_2x4
            .get(1)
            .map(TypedRegisterSlot::as_le_bytes_slice),
        Some(&[2_u8, 3, 4, 5, 10, 11, 12, 13][..])
    );
    let mut regs_bf16_short = vec![
        TypedRegisterSlot::Bytes(Vec::new()),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(vm.try_step_typed_bundle(
        &b_sl_bf16_2d,
        ElementType::Bf16,
        &mut regs_bf16_short,
        &mut pool
    ));
    assert_eq!(
        regs_bf16_short
            .get(1)
            .map(TypedRegisterSlot::as_le_bytes_slice),
        Some(&[][..])
    );
    let mut b_sl_f32_2d = b_sl_bf16_2d;
    b_sl_f32_2d.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2, 2])];
    b_sl_f32_2d.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 1]));
    let mut regs_f32_unaligned = vec![
        TypedRegisterSlot::Bytes(vec![1_u8, 2, 3]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(
        &b_sl_f32_2d,
        ElementType::F32,
        &mut regs_f32_unaligned,
        &mut pool
    ));

    // `Pred` `And` with `lhs.len() == 1, rhs.len() == 4` and incompatible `2 vs 3`
    let mut b_pred_and = make_bundle(TpuOpCode::And, &[0, 1], 2);
    b_pred_and.attrs.input_shapes = vec![
        make_shape(ElementType::Pred, &[1]),
        make_shape(ElementType::Pred, &[4]),
    ];
    b_pred_and.attrs.output_shape = Some(make_shape(ElementType::Pred, &[4]));
    let mut regs_pred_1_4 = vec![
        TypedRegisterSlot::Bytes(vec![1_u8]),
        TypedRegisterSlot::Bytes(vec![1_u8, 0_u8, 1_u8, 0_u8]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(vm.try_step_typed_bundle(
        &b_pred_and,
        ElementType::Pred,
        &mut regs_pred_1_4,
        &mut pool
    ));
    let mut regs_pred_2_3 = vec![
        TypedRegisterSlot::Bytes(vec![1_u8; 2]),
        TypedRegisterSlot::Bytes(vec![1_u8; 3]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(
        &b_pred_and,
        ElementType::Pred,
        &mut regs_pred_2_3,
        &mut pool
    ));

    // `DotGeneralF32` rank-3 without batch dims (`lhs_sh.dims.len() != 2`)
    let mut b_dot_r3 = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 2);
    b_dot_r3.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[2, 2, 2]),
        make_shape(ElementType::F32, &[2, 2]),
    ];
    b_dot_r3.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 2, 2]));
    let mut regs_dot_r3 = vec![
        TypedRegisterSlot::F32(vec![1.0_f32; 8]),
        TypedRegisterSlot::F32(vec![1.0_f32; 4]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_dot_r3, ElementType::F32, &mut regs_dot_r3, &mut pool));

    // Typed `Select` (`S32`/`U32` bad `s2`, `S32`/`U32`/`Pred`/`F32` mismatched lens, parallel `F32` `c == 0`) & `Clamp` `S32` / mismatched lens
    let mut b_sel = make_bundle(TpuOpCode::Select, &[0, 1, 2], 3);
    let mut regs_bad_s2 = vec![
        TypedRegisterSlot::Bytes(vec![1_u8]),
        TypedRegisterSlot::Bytes(vec![0_u8; 4]),
        TypedRegisterSlot::Bytes(vec![0_u8; 1]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_sel, ElementType::S32, &mut regs_bad_s2, &mut pool));
    let mut regs_bad_u32_s2 = vec![
        TypedRegisterSlot::Bytes(vec![1_u8]),
        TypedRegisterSlot::Bytes(vec![0_u8; 4]),
        TypedRegisterSlot::Bytes(vec![0_u8; 1]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_sel, ElementType::U32, &mut regs_bad_u32_s2, &mut pool));
    let mut regs_mis_i32 = vec![
        TypedRegisterSlot::Bytes(vec![1_u8; 2]),
        TypedRegisterSlot::I32(vec![1_i32; 3]),
        TypedRegisterSlot::I32(vec![2_i32; 3]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_sel, ElementType::S32, &mut regs_mis_i32, &mut pool));
    let mut regs_mis_u32 = vec![
        TypedRegisterSlot::Bytes(vec![1_u8; 2]),
        TypedRegisterSlot::U32(vec![1_u32; 3]),
        TypedRegisterSlot::U32(vec![2_u32; 3]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_sel, ElementType::U32, &mut regs_mis_u32, &mut pool));
    let mut regs_mis_pred = vec![
        TypedRegisterSlot::Bytes(vec![1_u8; 2]),
        TypedRegisterSlot::Bytes(vec![1_u8; 3]),
        TypedRegisterSlot::Bytes(vec![0_u8; 3]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_sel, ElementType::Pred, &mut regs_mis_pred, &mut pool));
    let mut regs_par_sel_zero = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 262_144]),
        TypedRegisterSlot::F32(vec![1.0_f32]),
        TypedRegisterSlot::F32(vec![2.0_f32]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    b_sel.attrs.output_shape = Some(make_shape(ElementType::F32, &[262_144]));
    assert!(vm.try_step_typed_bundle(&b_sel, ElementType::F32, &mut regs_par_sel_zero, &mut pool));

    let mut b_clamp = make_bundle(TpuOpCode::Clamp, &[0, 1, 2], 3);
    let mut regs_clamp_s32 = vec![
        TypedRegisterSlot::I32(vec![0_i32]),
        TypedRegisterSlot::I32(vec![1_i32]),
        TypedRegisterSlot::I32(vec![2_i32]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(!vm.try_step_typed_bundle(&b_clamp, ElementType::S32, &mut regs_clamp_s32, &mut pool));
    let mut regs_clamp_mis = vec![
        TypedRegisterSlot::F32(vec![0.0_f32; 2]),
        TypedRegisterSlot::F32(vec![1.0_f32; 3]),
        TypedRegisterSlot::F32(vec![2.0_f32; 3]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    b_clamp.attrs.output_shape = Some(make_shape(ElementType::F32, &[3]));
    assert!(!vm.try_step_typed_bundle(&b_clamp, ElementType::F32, &mut regs_clamp_mis, &mut pool));

    // Typed `FlashAttentionFused`, `SlicedDiagonalDot`, `Constant`, `ReduceSumF32` guard branches
    let fa_attr = FlashAttentionFusionAttr {
        batch_size: 1,
        num_q_heads: 1,
        num_kv_heads: 1,
        gqa_ratio: GqaHeadRatio::new(1, 1)?,
        q_seq_len: 2,
        kv_seq_len: 2,
        head_dim: 2,
        scale_bits: 1.0_f32.to_bits(),
        mask_kind: AttentionMaskKind::Unmasked,
        quantize_probs_bf16: false,
    };
    let mut b_fa = make_bundle(TpuOpCode::FlashAttentionFused, &[0, 1, 2], 3);
    b_fa.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[1, 1, 2, 2]));
    assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::Bf16, &mut regs_clamp_mis, &mut pool));
    b_fa.attrs.output_shape = Some(make_shape(ElementType::F32, &[1, 1, 2, 2]));
    b_fa.attrs.slice_limits = vec![1];
    assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_clamp_mis, &mut pool));
    b_fa.attrs.slice_limits.clear();
    b_fa.operand_slots = vec![0, 1];
    assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_clamp_mis, &mut pool));
    b_fa.operand_slots = vec![0, 1, 9];
    assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_clamp_mis, &mut pool));
    b_fa.operand_slots = vec![0, 1, 2];
    assert!(!vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_clamp_mis, &mut pool));
    b_fa.attrs.flash_attention = Some(fa_attr);
    b_fa.attrs.input_shapes = vec![
        make_shape(ElementType::F32, &[1, 1, 2, 2]),
        make_shape(ElementType::F32, &[1, 1, 2, 2]),
        make_shape(ElementType::F32, &[1, 1, 2, 2]),
    ];
    let mut regs_fa_unaligned = vec![
        TypedRegisterSlot::Bytes(vec![0_u8; 1]),
        TypedRegisterSlot::F32(vec![1.0_f32; 4]),
        TypedRegisterSlot::F32(vec![1.0_f32; 4]),
        TypedRegisterSlot::Bytes(Vec::new()),
    ];
    assert!(vm.try_step_typed_bundle(&b_fa, ElementType::F32, &mut regs_fa_unaligned, &mut pool));

    let mut b_sd = make_bundle(TpuOpCode::SlicedDiagonalDot, &[0, 1], 2);
    b_sd.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[2]));
    assert!(!vm.try_step_typed_bundle(&b_sd, ElementType::Bf16, &mut regs_dot_r3, &mut pool));
    b_sd.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
    b_sd.operand_slots = vec![0];
    assert!(!vm.try_step_typed_bundle(&b_sd, ElementType::F32, &mut regs_dot_r3, &mut pool));
    b_sd.operand_slots = vec![0, 9];
    assert!(!vm.try_step_typed_bundle(&b_sd, ElementType::F32, &mut regs_dot_r3, &mut pool));
    b_sd.operand_slots = vec![0, 1];
    assert!(!vm.try_step_typed_bundle(&b_sd, ElementType::F32, &mut regs_dot_r3, &mut pool));

    let b_empty_const = make_bundle(TpuOpCode::Constant, &[], 0);
    assert!(!vm.try_step_typed_bundle(
        &b_empty_const,
        ElementType::F32,
        &mut regs_dot_r3,
        &mut pool
    ));
    let b_empty_red = make_bundle(TpuOpCode::ReduceSumF32, &[0], 1);
    assert!(!vm.try_step_typed_bundle(&b_empty_red, ElementType::F32, &mut regs_dot_r3, &mut pool));

    // `can_execute_program_with_borrowed_slices` extra_output_shapes & DotGeneralF32 with fused_dag
    let mut b_extra_out = make_bundle(TpuOpCode::Identity, &[0], 1);
    b_extra_out.attrs.extra_output_shapes = vec![make_shape(ElementType::F32, &[4])];
    let prog_extra_out = make_program(
        vec![b_extra_out],
        vec![1],
        vec![make_shape(ElementType::F32, &[4])],
    );
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &prog_extra_out
    ));

    let mut b_dot_fused = make_bundle(TpuOpCode::DotGeneralF32, &[0, 1], 2);
    b_dot_fused.attrs.output_shape = Some(make_shape(ElementType::F32, &[8, 8]));
    b_dot_fused.attrs.fused_dag = Some(FusedElementwiseDag {
        kind: FusionKind::LoopElementwise,
        region_id: FusionRegionId(0),
        num_local_regs: 1,
        output_reg: 0,
        output_elems: 64,
        external_strides: Vec::new(),
        ops: Vec::new(),
    });
    let prog_dot_fused = make_program(
        vec![b_dot_fused.clone()],
        vec![2],
        vec![make_shape(ElementType::F32, &[8, 8])],
    );
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &prog_dot_fused
    ));
    let mut b_dot_epilogue_empty = b_dot_fused.clone();
    b_dot_epilogue_empty.attrs.fused_dag = Some(FusedElementwiseDag {
        kind: FusionKind::OutputDotEpilogue,
        region_id: FusionRegionId(1),
        num_local_regs: 1,
        output_reg: 0,
        output_elems: 64,
        external_strides: Vec::new(),
        ops: Vec::new(),
    });
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &make_program(
            vec![b_dot_epilogue_empty],
            vec![2],
            vec![make_shape(ElementType::F32, &[8, 8])],
        )
    ));
    let mut b_dot_epilogue_bf16 = b_dot_fused;
    b_dot_epilogue_bf16.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[8, 8]));
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &make_program(
            vec![b_dot_epilogue_bf16.clone()],
            vec![2],
            vec![make_shape(ElementType::Bf16, &[8, 8])],
        )
    ));
    let mut b_dot_epilogue_ok = b_dot_epilogue_bf16;
    b_dot_epilogue_ok.attrs.output_shape = Some(make_shape(ElementType::F32, &[8, 8]));
    b_dot_epilogue_ok.attrs.fused_dag = Some(FusedElementwiseDag {
        kind: FusionKind::OutputDotEpilogue,
        region_id: FusionRegionId(2),
        num_local_regs: 1,
        output_reg: 0,
        output_elems: 64,
        external_strides: Vec::new(),
        ops: vec![FusedMicroInstruction {
            opcode: TpuOpCode::NegF32,
            src0: FusedOperandSource::ExternalInput(0),
            src1: FusedOperandSource::InlineConstF32(0),
            src2: FusedOperandSource::InlineConstF32(0),
            dst_reg: 0,
            cmp_dir: 0,
        }],
    });
    assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &make_program(
            vec![b_dot_epilogue_ok],
            vec![2],
            vec![make_shape(ElementType::F32, &[8, 8])],
        )
    ));

    // Exercise `as_le_bytes_slice`, `clone_pooled` `>= PARALLEL_MEMCPY_THRESHOLD_BYTES`,
    // `step_bundles_on_typed_registers_span`, and `is_typed_passthrough` branches.
    for slot in [
        TypedRegisterSlot::Bytes(vec![1_u8, 2_u8]),
        TypedRegisterSlot::F32(vec![1.0_f32]),
        TypedRegisterSlot::F64(vec![1.0_f64]),
        TypedRegisterSlot::I32(vec![7_i32]),
        TypedRegisterSlot::U32(vec![9_u32]),
        TypedRegisterSlot::I64(vec![11_i64]),
    ] {
        assert_ne!(slot.as_le_bytes_slice().len(), 0);
    }
    let large_bytes_slot = TypedRegisterSlot::Bytes(vec![0x5A_u8; PARALLEL_MEMCPY_THRESHOLD_BYTES]);
    let cloned_large = large_bytes_slot.clone_pooled(&mut pool);
    assert_eq!(
        cloned_large.as_le_bytes_slice().len(),
        PARALLEL_MEMCPY_THRESHOLD_BYTES
    );
    pool.recycle_slot(cloned_large);

    let mut b_sharding = make_bundle(TpuOpCode::CustomCall, &[0], 1);
    b_sharding.attrs.custom_call_target = String::from("Sharding");
    b_sharding.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    b_sharding.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
    let mut b_id_inplace = make_bundle(TpuOpCode::Identity, &[1], 1);
    b_id_inplace.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    b_id_inplace.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
    let mut b_id_clone = make_bundle(TpuOpCode::Identity, &[1], 2);
    b_id_clone.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    b_id_clone.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
    let mut b_id_mis = make_bundle(TpuOpCode::Reshape, &[1], 3);
    b_id_mis.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    b_id_mis.attrs.output_shape = Some(make_shape(ElementType::F32, &[2]));
    let mut b_id_ty_mis = make_bundle(TpuOpCode::Reshape, &[1], 3);
    b_id_ty_mis.attrs.input_shapes = vec![make_shape(ElementType::F32, &[4])];
    b_id_ty_mis.attrs.output_shape = Some(make_shape(ElementType::S32, &[4]));
    let b_id_oob_src = make_bundle(TpuOpCode::Identity, &[99], 3);
    let b_id_oob_dst = make_bundle(TpuOpCode::Identity, &[1], 99);
    let span_bundles = vec![
        b_sharding,
        b_id_inplace,
        b_id_clone,
        b_id_mis,
        b_id_ty_mis,
        b_id_oob_src,
        b_id_oob_dst,
    ];
    let span_lu = TpuCoreVmState::compute_top_level_slot_last_uses(&span_bundles, &[2, 3], 4);
    let mut span_regs = vec![
        TypedRegisterSlot::F32(vec![3.0_f32; 4]),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
    ];
    let mut span_last = Vec::new();
    vm.step_bundles_on_typed_registers_span(
        &span_bundles,
        0,
        ElementType::F32,
        &mut span_regs,
        &mut span_last,
        Some(&span_lu),
    );
    assert_eq!(
        span_regs.get(2).map(TypedRegisterSlot::as_f32_slice),
        Some([3.0_f32; 4].as_slice())
    );

    // Negative & partial `validate_program_embedding_bounds` branches
    let neg_b = (-1_i32).to_le_bytes();
    assert!(
        TpuCoreVmState::validate_program_embedding_bounds(
            &prog_sc,
            &[&tbl_b, &neg_b, &upd_b, &ok_b],
        )
        .is_err()
    );
    assert!(
        TpuCoreVmState::validate_program_embedding_bounds(
            &prog_sc,
            &[&tbl_b, &ok_b, &upd_b, &neg_b],
        )
        .is_err()
    );
    TpuCoreVmState::validate_program_embedding_bounds(&prog_sc, &[&tbl_b])?;

    let mut b_sc_no_ops = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[], 0);
    b_sc_no_ops.attrs.sparsecore_embedding_update = Some(Box::new(SparseCoreEmbeddingUpdateAttr {
        table_rows: 4,
        feature_width: 2,
        scatter_overwrite: false,
        has_probe_gather: false,
        probe_col_start: 0,
        probe_col_limit: 2,
        probe_col_stride: 1,
    }));
    let mut b_sc_no_probe_slot =
        make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 1, 2], 3);
    b_sc_no_probe_slot.attrs.sparsecore_embedding_update =
        Some(Box::new(SparseCoreEmbeddingUpdateAttr {
            table_rows: 4,
            feature_width: 2,
            scatter_overwrite: false,
            has_probe_gather: true,
            probe_col_start: 0,
            probe_col_limit: 2,
            probe_col_stride: 1,
        }));
    let prog_sc_variants = make_program(
        vec![b_sc_no_ops, b_sc_no_probe_slot],
        vec![3],
        vec![make_shape(ElementType::F32, &[1, 2])],
    );
    TpuCoreVmState::validate_program_embedding_bounds(&prog_sc_variants, &[&tbl_b, &ok_b, &upd_b])?;

    // `execute_program_with_borrowed_slices` where `Reshape` consumes a `Cow::Owned` intermediate (`6111 F`)
    let f32_2_sh = make_shape(ElementType::F32, &[2]);
    let mut b_add_owned = make_bundle(TpuOpCode::AddF32, &[0, 1], 2);
    b_add_owned.attrs.input_shapes = vec![f32_2_sh.clone(), f32_2_sh.clone()];
    b_add_owned.attrs.output_shape = Some(f32_2_sh.clone());
    let mut b_reshape_owned = make_bundle(TpuOpCode::Reshape, &[2], 3);
    b_reshape_owned.attrs.input_shapes = vec![f32_2_sh];
    b_reshape_owned.attrs.output_shape = Some(make_shape(ElementType::F32, &[2, 1]));
    let prog_owned_reshape = make_program(
        vec![b_add_owned, b_reshape_owned],
        vec![3],
        vec![make_shape(ElementType::F32, &[2, 1])],
    );
    let in_f32_2 = [0_u8; 8];
    let borrowed_outs = vm.execute_compiled_program_borrowed_slices(
        &prog_owned_reshape,
        &[&in_f32_2, &in_f32_2],
        1,
    )?;
    assert_eq!(borrowed_outs.len(), 1);

    // Exercise `execute_compiled_program_borrowed_slices_with_donations` in-place donated mutation,
    // conflicting downstream consumer fallback, and OOB scatter error
    let tbl_sh = make_shape(ElementType::F32, &[4, 2]);
    let ids_sh = make_shape(ElementType::S32, &[1]);
    let upd_sh = make_shape(ElementType::F32, &[1, 2]);
    let mut b_don = make_bundle(TpuOpCode::SparseCoreEmbeddingUpdateFused, &[0, 1, 2], 3);
    b_don.attrs.input_shapes = vec![tbl_sh.clone(), ids_sh, upd_sh.clone()];
    b_don.attrs.output_shape = Some(tbl_sh.clone());
    b_don.attrs.sparsecore_embedding_update = Some(Box::new(SparseCoreEmbeddingUpdateAttr {
        table_rows: 4,
        feature_width: 2,
        scatter_overwrite: false,
        has_probe_gather: false,
        probe_col_start: 0,
        probe_col_limit: 2,
        probe_col_stride: 1,
    }));
    let prog_don = make_program(vec![b_don.clone()], vec![3], vec![tbl_sh.clone()]);
    let raw_tbl = [0_u8; 32];
    let raw_id = 1_i32.to_le_bytes();
    let raw_upd = [1.0_f32, 2.0_f32].map(f32::to_le_bytes).concat();
    let (don_outs, pending_muts) = vm.execute_compiled_program_borrowed_slices_with_donations(
        &prog_don,
        &[&raw_tbl, &raw_id, &raw_upd],
        1,
        &[Some(0), None, None],
    )?;
    assert_eq!(don_outs.first().map(Vec::len), Some(0));
    assert_eq!(pending_muts.len(), 1);

    // OOB scatter index on donated path returns EmbeddingScatterBoundsError
    let bad_id = 99_i32.to_le_bytes();
    assert!(
        vm.execute_compiled_program_borrowed_slices_with_donations(
            &prog_don,
            &[&raw_tbl, &bad_id, &raw_upd],
            1,
            &[Some(0), None, None],
        )
        .is_err()
    );

    // Downstream consumer of `table_slot` or duplicate output slot falls back safely to owned clone
    let mut b_after = make_bundle(TpuOpCode::Identity, &[0], 4);
    b_after.attrs.output_shape = Some(tbl_sh.clone());
    let prog_don_aliased = make_program(
        vec![b_don.clone(), b_after],
        vec![3, 4],
        vec![tbl_sh.clone(), tbl_sh.clone()],
    );
    let (_, no_pending_1) = vm.execute_compiled_program_borrowed_slices_with_donations(
        &prog_don_aliased,
        &[&raw_tbl, &raw_id, &raw_upd],
        2,
        &[Some(0), None, None],
    )?;
    assert!(no_pending_1.is_empty());

    let prog_don_dup_out = make_program(
        vec![b_don.clone()],
        vec![3, 0],
        vec![tbl_sh.clone(), tbl_sh.clone()],
    );
    let (_, no_pending_2) = vm.execute_compiled_program_borrowed_slices_with_donations(
        &prog_don_dup_out,
        &[&raw_tbl, &raw_id, &raw_upd],
        2,
        &[Some(0), None, None],
    )?;
    assert!(no_pending_2.is_empty());

    // Cover remaining donation guards: `has_probe_gather == true`, `o_idx >= output_count`,
    // `output_slots.get(o_idx) != Some(&bundle.output_slot)`, and trailing unrelated bundle
    let mut b_probed = b_don.clone();
    if let Some(sc) = b_probed.attrs.sparsecore_embedding_update.as_mut() {
        sc.has_probe_gather = true;
    }
    let prog_probed = make_program(vec![b_probed], vec![3], vec![tbl_sh.clone()]);
    let (_, no_pending_probed) = vm.execute_compiled_program_borrowed_slices_with_donations(
        &prog_probed,
        &[&raw_tbl, &raw_id, &raw_upd, &raw_id],
        1,
        &[Some(0), None, None, None],
    )?;
    assert!(no_pending_probed.is_empty());

    let (_, no_pending_oob_out) = vm.execute_compiled_program_borrowed_slices_with_donations(
        &prog_don,
        &[&raw_tbl, &raw_id, &raw_upd],
        1,
        &[Some(99), None, None],
    )?;
    assert!(no_pending_oob_out.is_empty());

    let mut b_unrelated = make_bundle(TpuOpCode::Identity, &[2], 4);
    b_unrelated.attrs.output_shape = Some(upd_sh.clone());
    let prog_with_unrelated = make_program(
        vec![b_don.clone(), b_unrelated],
        vec![3, 4],
        vec![tbl_sh.clone(), upd_sh],
    );
    let (_, pending_with_unrelated) = vm.execute_compiled_program_borrowed_slices_with_donations(
        &prog_with_unrelated,
        &[&raw_tbl, &raw_id, &raw_upd],
        2,
        &[Some(0), None, None],
    )?;
    assert_eq!(pending_with_unrelated.len(), 1);
    let (_, no_pending_wrong_slot) = vm.execute_compiled_program_borrowed_slices_with_donations(
        &prog_with_unrelated,
        &[&raw_tbl, &raw_id, &raw_upd],
        2,
        &[Some(1), None, None],
    )?;
    assert!(no_pending_wrong_slot.is_empty());

    let mut b_reads_out = make_bundle(TpuOpCode::Identity, &[3], 4);
    b_reads_out.attrs.output_shape = Some(tbl_sh.clone());
    let prog_reads_out = make_program(
        vec![b_don, b_reads_out],
        vec![3, 4],
        vec![tbl_sh.clone(), tbl_sh.clone()],
    );
    let (_, no_pending_reads_out) = vm.execute_compiled_program_borrowed_slices_with_donations(
        &prog_reads_out,
        &[&raw_tbl, &raw_id, &raw_upd],
        2,
        &[Some(0), None, None],
    )?;
    assert!(no_pending_reads_out.is_empty());

    // Cover `Slice` (`F32` vs `S4`) and `CustomCall` (`Sharding` vs other) zero-copy borrowing
    let mut b_sl_ok = make_bundle(TpuOpCode::Slice, &[0], 1);
    b_sl_ok.attrs.output_shape = Some(tbl_sh.clone());
    assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &make_program(vec![b_sl_ok], vec![1], vec![tbl_sh])
    ));
    let mut b_sl_s4 = make_bundle(TpuOpCode::Slice, &[0], 1);
    let s4_sh = Shape {
        element_type: ElementType::S4,
        dims: vec![32],
        dynamic_dims: vec![false],
        layout: MemoryLayout::default_tpu_tiled(1),
    };
    b_sl_s4.attrs.output_shape = Some(s4_sh.clone());
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &make_program(vec![b_sl_s4], vec![1], vec![s4_sh])
    ));

    let sh_cc_32 = make_shape(ElementType::F32, &[32]);
    let raw_cc_32 = vec![0_u8; 128];
    let mut b_cc_sharding = make_bundle(TpuOpCode::CustomCall, &[0], 1);
    b_cc_sharding.attrs.custom_call_target = String::from("Sharding");
    b_cc_sharding.attrs.output_shape = Some(sh_cc_32.clone());
    let prog_cc_sharding = make_program(vec![b_cc_sharding], vec![1], vec![sh_cc_32.clone()]);
    assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &prog_cc_sharding
    ));
    let cc_outs =
        vm.execute_compiled_program_borrowed_slices(&prog_cc_sharding, &[&raw_cc_32], 1)?;
    assert_eq!(
        cc_outs.first().map(Vec::as_slice),
        Some(raw_cc_32.as_slice())
    );

    let mut b_cc_other = make_bundle(TpuOpCode::CustomCall, &[0], 1);
    b_cc_other.attrs.custom_call_target = String::from("OtherCustom");
    b_cc_other.attrs.output_shape = Some(sh_cc_32.clone());
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &make_program(vec![b_cc_other], vec![1], vec![sh_cc_32])
    ));

    // Cover `compute_borrowed_exec_plan` scalar-splat `BroadcastInDim` elision + dead-register recycling
    let sh_1 = make_shape(ElementType::F32, &[1]);
    let sh_big = make_shape(ElementType::F32, &[262_144]);
    let mut b_bcast_ok = make_bundle(TpuOpCode::BroadcastInDim, &[1], 2);
    b_bcast_ok.attrs.input_shapes = vec![sh_1.clone()];
    b_bcast_ok.attrs.output_shape = Some(sh_big.clone());
    let mut b_bcast_dup = make_bundle(TpuOpCode::BroadcastInDim, &[1], 3);
    b_bcast_dup.attrs.input_shapes = vec![sh_1.clone()];
    b_bcast_dup.attrs.output_shape = Some(sh_big.clone());
    let mut b_add_big = make_bundle(TpuOpCode::AddF32, &[0, 2], 4);
    b_add_big.attrs.input_shapes = vec![sh_big.clone(), sh_big.clone()];
    b_add_big.attrs.output_shape = Some(sh_big.clone());
    let mut b_mul_big = make_bundle(TpuOpCode::MulF32, &[4, 2], 5);
    b_mul_big.attrs.input_shapes = vec![sh_big.clone(), sh_big.clone()];
    b_mul_big.attrs.output_shape = Some(sh_big.clone());
    // `b_bcast_dup` consumed against another splat `[2, 3]` -> `sibling_full == false` -> not elided!
    let mut b_bad_pair = make_bundle(TpuOpCode::AddF32, &[2, 3], 6);
    b_bad_pair.attrs.input_shapes = vec![sh_big.clone(), sh_big.clone()];
    b_bad_pair.attrs.output_shape = Some(sh_big.clone());
    // Unused splat (`has_consumer == false`) + splat feeding non-splat op (`Tanh` -> `op_ok == false`)
    let mut b_bcast_unused = make_bundle(TpuOpCode::BroadcastInDim, &[1], 7);
    b_bcast_unused.attrs.input_shapes = vec![sh_1.clone()];
    b_bcast_unused.attrs.output_shape = Some(sh_big.clone());
    let mut b_bcast_tanh = make_bundle(TpuOpCode::BroadcastInDim, &[1], 8);
    b_bcast_tanh.attrs.input_shapes = vec![sh_1.clone()];
    b_bcast_tanh.attrs.output_shape = Some(sh_big.clone());
    let mut b_tanh = make_bundle(TpuOpCode::TanhF32, &[8], 9);
    b_tanh.attrs.input_shapes = vec![sh_big.clone()];
    b_tanh.attrs.output_shape = Some(sh_big.clone());
    // Splat checks: non-empty broadcast_dims, output_slots member, non-1 input, small output, Bf16 output, 2-op bcast
    let mut b_bc_dims = b_bcast_ok.clone();
    b_bc_dims.output_slot = 10;
    b_bc_dims.attrs.broadcast_dims = vec![0];
    let mut b_bc_in2 = b_bcast_ok.clone();
    b_bc_in2.output_slot = 11;
    b_bc_in2.attrs.input_shapes = vec![make_shape(ElementType::F32, &[2])];
    let mut b_bc_small = b_bcast_ok.clone();
    b_bc_small.output_slot = 12;
    b_bc_small.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
    let mut b_bc_bf16 = b_bcast_ok.clone();
    b_bc_bf16.output_slot = 13;
    b_bc_bf16.attrs.output_shape = Some(make_shape(ElementType::Bf16, &[262_144]));
    let mut b_bc_2op = make_bundle(TpuOpCode::BroadcastInDim, &[0, 1], 14);
    b_bc_2op.attrs.input_shapes = vec![sh_1];
    b_bc_2op.attrs.output_shape = Some(sh_big.clone());
    // Self-overwriting temporary register (`op_slot == bundle.output_slot`)
    let mut b_inplace_reg = make_bundle(TpuOpCode::Identity, &[5], 5);
    b_inplace_reg.attrs.input_shapes = vec![sh_big.clone()];
    b_inplace_reg.attrs.output_shape = Some(sh_big.clone());

    let prog_splat = make_program(
        vec![
            b_bcast_ok,
            b_bcast_dup,
            b_add_big,
            b_mul_big,
            b_bad_pair,
            b_bcast_unused,
            b_bcast_tanh,
            b_tanh,
            b_bc_dims,
            b_bc_in2,
            b_bc_small,
            b_bc_bf16,
            b_bc_2op,
            b_inplace_reg,
        ],
        vec![5],
        vec![sh_big],
    );
    let big_in = vec![0_u8; 262_144 * 4];
    let one_in = 2.0_f32.to_le_bytes();
    let splat_outs =
        vm.execute_compiled_program_borrowed_slices(&prog_splat, &[&big_in, &one_in], 1)?;
    assert_eq!(splat_outs.first().map(Vec::len), Some(262_144 * 4));

    // Cover zero-copy passthrough (`OutboundDma`, `WaitDma`, Shardy `CustomCall`), `Cow::Owned`
    // move vs. shared non-move (`can_move_owned == false`), and `sub_computations` predicates.
    let sh_f32_8 = make_shape(ElementType::F32, &[8]);
    let mut b_dma_out = make_bundle(TpuOpCode::OutboundDma, &[0], 1);
    b_dma_out.attrs.output_shape = Some(sh_f32_8.clone());
    let mut b_sdy_g2l = make_bundle(TpuOpCode::CustomCall, &[1], 2);
    b_sdy_g2l.attrs.custom_call_target = String::from("xla.sdy.GlobalToLocalShape");
    b_sdy_g2l.attrs.output_shape = Some(sh_f32_8.clone());
    let mut b_add_owned = make_bundle(TpuOpCode::AddF32, &[2, 0], 3);
    b_add_owned.attrs.input_shapes = vec![sh_f32_8.clone(), sh_f32_8.clone()];
    b_add_owned.attrs.output_shape = Some(sh_f32_8.clone());
    // `slot 3` (`Cow::Owned`) is still live after `b_wait_shared` because `b_add_tail` reads it!
    let mut b_wait_shared = make_bundle(TpuOpCode::WaitDma, &[3], 4);
    b_wait_shared.attrs.output_shape = Some(sh_f32_8.clone());
    let mut b_add_tail = make_bundle(TpuOpCode::AddF32, &[3, 4], 5);
    b_add_tail.attrs.input_shapes = vec![sh_f32_8.clone(), sh_f32_8.clone()];
    b_add_tail.attrs.output_shape = Some(sh_f32_8.clone());
    // `slot 5` (`Cow::Owned`) has its last use at `b_sdy_l2g`, so `can_move_owned == true`!
    let mut b_sdy_l2g = make_bundle(TpuOpCode::CustomCall, &[5], 6);
    b_sdy_l2g.attrs.custom_call_target = String::from("xla.sdy.LocalToGlobalShape");
    // Leave `output_shape = None` on `b_sdy_l2g` to cover `is_none_or` `None` branch, plus a
    // 2-operand `Identity` and size-mismatched `Reshape` to cover passthrough fallthroughs.
    let mut b_id_2op = make_bundle(TpuOpCode::Identity, &[6, 0], 7);
    b_id_2op.attrs.output_shape = Some(sh_f32_8.clone());
    let mut b_mismatch_sh = make_bundle(TpuOpCode::Reshape, &[7], 8);
    b_mismatch_sh.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
    let prog_dma = make_program(
        vec![
            b_dma_out,
            b_sdy_g2l,
            b_add_owned,
            b_wait_shared,
            b_add_tail,
            b_sdy_l2g,
            b_id_2op,
            b_mismatch_sh,
        ],
        vec![7, 8],
        vec![sh_f32_8.clone(), make_shape(ElementType::F32, &[4])],
    );
    assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &prog_dma
    ));
    let prog_fa_pref = make_program(
        vec![make_bundle(TpuOpCode::FlashAttentionFused, &[0], 1)],
        vec![1],
        vec![make_shape(ElementType::F32, &[4])],
    );
    assert!(TpuCoreVmState::prefers_borrowed_slice_execution(
        &prog_fa_pref,
        16
    ));
    let mut b_pad_big = make_bundle(TpuOpCode::Pad, &[0, 1], 2);
    b_pad_big.attrs.reduce_dims = vec![0];
    b_pad_big.attrs.output_shape = Some(make_shape(ElementType::F32, &[32]));
    let prog_pad_big = make_program(
        vec![b_pad_big],
        vec![2],
        vec![make_shape(ElementType::F32, &[32])],
    );
    assert!(!TpuCoreVmState::prefers_borrowed_slice_execution(
        &prog_pad_big,
        65_536
    ));
    let in_32 = [1.0_f32; 8].map(f32::to_le_bytes).concat();
    let dma_outs = vm.execute_compiled_program_borrowed_slices(&prog_dma, &[&in_32], 2)?;
    assert_eq!(dma_outs.first().map(Vec::len), Some(32));

    let mut b_red_sub = make_bundle(TpuOpCode::AllReduceSumF32, &[0], 1);
    b_red_sub.attrs.output_shape = Some(make_shape(ElementType::F32, &[4]));
    b_red_sub.attrs.sub_computations = vec![Vec::new()];
    let prog_red_sub = make_program(
        vec![b_red_sub.clone()],
        vec![1],
        vec![make_shape(ElementType::F32, &[4])],
    );
    assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &prog_red_sub
    ));
    b_red_sub.opcode = TpuOpCode::AddF32;
    let prog_bad_sub = make_program(vec![b_red_sub], vec![1], vec![sh_f32_8]);
    assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
        &prog_bad_sub
    ));
    vm.step_v0_tile(
        &crate::compiler::VectorAluSlot::default(),
        Some(TpuOpCode::ReduceSumF32),
    );

    // Exercise `TypedRegisterSlot::first_i64_scalar` across all variants and byte integer widths
    assert_eq!(
        TypedRegisterSlot::I32(vec![-7]).first_i64_scalar(ElementType::S32),
        -7
    );
    assert_eq!(
        TypedRegisterSlot::I64(vec![42]).first_i64_scalar(ElementType::S64),
        42
    );
    assert_eq!(
        TypedRegisterSlot::U32(vec![99]).first_i64_scalar(ElementType::U32),
        99
    );
    assert_eq!(
        TypedRegisterSlot::F32(vec![3.0]).first_i64_scalar(ElementType::F32),
        3
    );
    assert_eq!(
        TypedRegisterSlot::F64(vec![5.0]).first_i64_scalar(ElementType::F64),
        5
    );
    assert_eq!(
        TypedRegisterSlot::Bytes(vec![1]).first_i64_scalar(ElementType::Pred),
        1
    );
    assert_eq!(
        TypedRegisterSlot::Bytes(vec![0xFE]).first_i64_scalar(ElementType::S8),
        -2
    );
    assert_eq!(
        TypedRegisterSlot::Bytes((-3_i16).to_le_bytes().to_vec())
            .first_i64_scalar(ElementType::S16),
        -3
    );
    assert_eq!(
        TypedRegisterSlot::Bytes(9_u16.to_le_bytes().to_vec()).first_i64_scalar(ElementType::U16),
        9
    );
    assert_eq!(
        TypedRegisterSlot::Bytes(11_u32.to_le_bytes().to_vec()).first_i64_scalar(ElementType::U32),
        11
    );
    assert_eq!(
        TypedRegisterSlot::Bytes((-13_i64).to_le_bytes().to_vec())
            .first_i64_scalar(ElementType::S64),
        -13
    );
    assert_eq!(
        TypedRegisterSlot::Bytes(17_i32.to_le_bytes().to_vec()).first_i64_scalar(ElementType::S32),
        17
    );

    // Exercise typed `Pow` and `Atan2` fast paths and ping-pong vs aliased `While` state moves
    let mut pool = ExecutionScratchPool::default();
    let sh_f32_2 = make_shape(ElementType::F32, &[2]);
    let mut typed_regs = vec![
        TypedRegisterSlot::F32(vec![2.0, 9.0]),
        TypedRegisterSlot::F32(vec![3.0, 0.5]),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
        TypedRegisterSlot::default(),
    ];
    let mut pow_b = make_bundle(TpuOpCode::Pow, &[0, 1], 2);
    pow_b.attrs.input_shapes = vec![sh_f32_2.clone(), sh_f32_2.clone()];
    pow_b.attrs.output_shape = Some(sh_f32_2.clone());
    assert!(vm.try_step_typed_bundle(&pow_b, ElementType::F32, &mut typed_regs, &mut pool));
    assert_eq!(
        typed_regs.get(2).map(TypedRegisterSlot::as_f32_slice),
        Some(&[8.0_f32, 3.0_f32][..])
    );
    let mut atan2_b = make_bundle(TpuOpCode::Atan2, &[0, 1], 3);
    atan2_b.attrs.input_shapes = vec![sh_f32_2.clone(), sh_f32_2.clone()];
    atan2_b.attrs.output_shape = Some(sh_f32_2);
    assert!(vm.try_step_typed_bundle(&atan2_b, ElementType::F32, &mut typed_regs, &mut pool));

    // Aliased `while_body_slots` overlapping `while_state_slots` (`can_ping_pong_move == false`)
    let sh_i32_1 = make_shape(ElementType::S32, &[1]);
    let sh_pred_1 = make_shape(ElementType::Pred, &[1]);
    let mut cond_lt = make_bundle(TpuOpCode::CompareLt, &[1, 2], 3);
    cond_lt.attrs.input_shapes = vec![sh_i32_1.clone(), sh_i32_1.clone()];
    cond_lt.attrs.output_shape = Some(sh_pred_1);
    let mut body_inc = make_bundle(TpuOpCode::AddS32, &[1, 4], 1);
    body_inc.attrs.input_shapes = vec![sh_i32_1.clone(), sh_i32_1.clone()];
    body_inc.attrs.output_shape = Some(sh_i32_1);
    let mut aliased_while = make_bundle(TpuOpCode::While, &[0], 1);
    aliased_while.attrs.while_state_slots = vec![1];
    aliased_while.attrs.while_body_slots = vec![1];
    aliased_while.attrs.while_cond_slot = Some(3);
    aliased_while.attrs.sub_computations = vec![vec![cond_lt], vec![body_inc]];
    let mut w_regs = vec![
        TypedRegisterSlot::I32(vec![0]),
        TypedRegisterSlot::I32(vec![0]),
        TypedRegisterSlot::I32(vec![3]),
        TypedRegisterSlot::Bytes(vec![0]),
        TypedRegisterSlot::I32(vec![1]),
    ];
    let mut last_res = Vec::new();
    vm.step_while_bundle_typed(
        &aliased_while,
        ElementType::S32,
        &mut w_regs,
        &mut pool,
        &mut last_res,
    );
    assert_eq!(
        w_regs.get(1).map(TypedRegisterSlot::as_i32_slice),
        Some(&[3_i32][..])
    );
    Ok(())
}
