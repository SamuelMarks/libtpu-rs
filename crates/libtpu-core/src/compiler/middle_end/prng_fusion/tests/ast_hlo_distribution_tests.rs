//! Unit tests for AST, `HloModuleProto`, and `randint`/`uniform`/`normal` bundle fusion.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_ast_hlo_and_randint_raw_uniform_normal_bundle_fusion() {
    use crate::compiler::ast::MlirAttribute;

    // 1. AST analysis: top-level ops, While + nested region, erfinv vs non-erfinv CHLO, RngBitGenerator,
    //    raw_bytes DenseElements with PHILOX4X32_M1, and saw_even_rot WITHOUT saw_odd_rot!
    let ast_src = r#"
module @ast_prng_edge {
  func.func public @main(%s: tensor<2xui32>, %x: tensor<4xf32>) -> tensor<4xf32> {
%re = stablehlo.constant dense<[13, 15, 26, 6]> : tensor<4xui32>
%c0 = stablehlo.constant dense<0> : tensor<i32>
%w:2 = stablehlo.while(%it = %c0, %acc = %x) : tensor<i32>, tensor<4xf32>
cond {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %ok = stablehlo.compare LT, %it, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.return %ok : tensor<i1>
} do {
  %t0 = chlo.tan %acc : tensor<4xf32> -> tensor<4xf32>
  %t1 = chlo.erfinv %t0 : tensor<4xf32> -> tensor<4xf32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %nit = stablehlo.add %it, %c1 : tensor<i32>
  stablehlo.return %nit, %t1 : tensor<i32>, tensor<4xf32>
}
%rng:2 = "stablehlo.rng_bit_generator"(%s) {rng_algorithm = 2 : i32} : (tensor<2xui32>) -> (tensor<2xui32>, tensor<4xui32>)
return %w#1 : tensor<4xf32>
  }
}
"#;
    let parsed_res = parse_mlir_ast_module(ast_src);
    assert!(parsed_res.is_ok());
    if let Ok(mut ast_mod) = parsed_res {
        // Attach a top-level operation whose DenseElements carries `raw_bytes: Some(PHILOX4X32_M1)`!
        if let Some(f0) = ast_mod.functions.first()
            && let Some(b0) = f0.body.blocks.first()
            && let Some(mut top_op) = b0.operations.first().cloned()
        {
            if let Some(MlirAttribute::DenseElements(de)) = top_op.attributes.get_mut("value") {
                de.raw_bytes = Some(PHILOX4X32_M1.to_le_bytes().to_vec());
            }
            ast_mod.top_level_operations.push(top_op);
        }
        let ast_flags = PrngBitwiseFusionPass::inspect_ast_module(&ast_mod);
        assert!(ast_flags.contains(PrngAstAnalysis::ROLLED_WHILE_LOOP));
        assert!(ast_flags.contains(PrngAstAnalysis::ERF_INV_EPILOGUE));
        assert!(ast_flags.contains(PrngAstAnalysis::PHILOX_CONSTANTS));
        assert!(!ast_flags.contains(PrngAstAnalysis::THREEFRY_ROTATIONS));
    }

    // 2. HloModuleProto: empty computations, name containing "threefry", and custom_call_target containing "threefry"
    let mut empty_hlo = HloModuleProto::default();
    assert_eq!(
        PrngBitwiseFusionPass
            .run_on_hlo_module(&mut empty_hlo)
            .total_fused(),
        0
    );
    let mut hlo_by_name = HloModuleProto {
        computations: vec![HloComputationProto {
            instructions: vec![HloInstructionProto {
                name: String::from("threefry_loop"),
                opcode: String::from("while"),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        PrngBitwiseFusionPass
            .run_on_hlo_module(&mut hlo_by_name)
            .threefry_rolled_loops_fused,
        1
    );
    let mut hlo_by_target = HloModuleProto {
        computations: vec![HloComputationProto {
            instructions: vec![
                HloInstructionProto {
                    name: String::from("cc"),
                    opcode: String::from("custom-call"),
                    custom_call_target: String::from("xla.threefry"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    name: String::from("w"),
                    opcode: String::from("while"),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert_eq!(
        PrngBitwiseFusionPass
            .run_on_hlo_module(&mut hlo_by_target)
            .threefry_rolled_loops_fused,
        1
    );

    // 3. `fuse_instruction_bundles`: < 2 bundles, no-PRNG bundles, 2-op Philox, RawBits (iota odd-shape + non-iota),
    //    Uniform (non-iota + runtime min/max + view alias), Normal (non-iota), and RandInt (const & runtime min/max)!
    let mut one_b = vec![mk_u32_const(1, 0)];
    assert_eq!(
        PrngBitwiseFusionPass
            .fuse_instruction_bundles(&mut one_b, &[0])
            .total_fused(),
        0
    );
    let mut no_prng = vec![mk_u32_const(1, 0), mk_u32_const(2, 1)];
    assert_eq!(
        PrngBitwiseFusionPass
            .fuse_instruction_bundles(&mut no_prng, &[1])
            .total_fused(),
        0
    );

    // Build a rich bundle program with:
    // (A) Odd-shape iota RawBits core (`Concatenate(Iota(3), Const(0))` -> `Slice[0:2]`, `Slice[2:4]` -> `Concatenate` -> tail `Slice[0:3]` + `Reshape` alias)
    // (B) Non-iota RawBits core
    // (C) Non-iota UniformF32 with runtime `minval` (slot 1) and const `maxval`, plus `Reshape` alias
    // (D) Non-iota UniformF32 with const `minval` and runtime `maxval` (slot 2)
    // (E) Non-iota NormalF32
    // (F) 2-operand `RngBitGenerator` (`SplitKeyWords` Philox with `output_shape: None`)
    let mut prog_bundles = Vec::new();
    let mut slot_gen = 10_usize;

    // Odd-shape iota counters: `iota3` + `0` -> `padded4` -> `c0_odd [0:2]`, `c1_odd [2:4]`
    let iota3 = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        iota3,
        Some(mk_test_shape(ElementType::U32, &[3])),
    ));
    let pad0 = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_u32_const(0, pad0));
    let padded4 = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Concatenate,
        vec![iota3, pad0],
        padded4,
        Some(mk_test_shape(ElementType::U32, &[4])),
    ));
    let c0_odd = alloc_slot(&mut slot_gen);
    let mut sl_c0 = mk_test_bundle(TpuOpCode::Slice, vec![padded4], c0_odd, None);
    sl_c0.attrs.slice_starts = vec![0];
    sl_c0.attrs.slice_limits = vec![2];
    prog_bundles.push(sl_c0);
    let c1_odd = alloc_slot(&mut slot_gen);
    let mut sl_c1 = mk_test_bundle(TpuOpCode::Slice, vec![padded4], c1_odd, None);
    sl_c1.attrs.slice_starts = vec![2];
    sl_c1.attrs.slice_limits = vec![4];
    prog_bundles.push(sl_c1);

    let cat_odd =
        push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, c0_odd, c1_odd, 4);
    // Add non-matching Slice siblings + matching odd tail Slice [0:3] + Reshape alias + Convert(odd)
    let bad_sl1 = alloc_slot(&mut slot_gen);
    let mut bsl1 = mk_test_bundle(TpuOpCode::Slice, vec![999], bad_sl1, None);
    bsl1.attrs.slice_starts = vec![0];
    bsl1.attrs.slice_limits = vec![3];
    prog_bundles.push(bsl1);
    let bad_sl2 = alloc_slot(&mut slot_gen);
    let mut bsl2 = mk_test_bundle(TpuOpCode::Slice, vec![cat_odd], bad_sl2, None);
    bsl2.attrs.slice_starts = vec![1];
    bsl2.attrs.slice_limits = vec![3];
    prog_bundles.push(bsl2);
    let bad_sl3 = alloc_slot(&mut slot_gen);
    let mut bsl3 = mk_test_bundle(TpuOpCode::Slice, vec![cat_odd], bad_sl3, None);
    bsl3.attrs.slice_starts = vec![0];
    bsl3.attrs.slice_limits = vec![2];
    prog_bundles.push(bsl3);

    let odd_tail = alloc_slot(&mut slot_gen);
    let mut tail_b = mk_test_bundle(
        TpuOpCode::Slice,
        vec![cat_odd],
        odd_tail,
        Some(mk_test_shape(ElementType::U32, &[3])),
    );
    tail_b.attrs.slice_starts = vec![0];
    tail_b.attrs.slice_limits = vec![3];
    prog_bundles.push(tail_b);
    let odd_rsh = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Reshape,
        vec![odd_tail],
        odd_rsh,
        Some(mk_test_shape(ElementType::U32, &[3, 1])),
    ));
    // Convert(odd_tail -> F32): `output_elems (3) != half_lanes * 2 (4)` so NOT KeySplit, falls through to RawBits!
    let odd_conv_f32 = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Convert,
        vec![odd_tail],
        odd_conv_f32,
        Some(mk_test_shape(ElementType::F32, &[3])),
    ));

    // (B) Non-iota RawBits core (explicit counters slots 2, 3) + Convert(F32) edge cases
    let raw_non_iota = push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, 2, 3, 4);
    let conv_empty = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Convert,
        Vec::new(),
        conv_empty,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));
    let conv_non_core = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Convert,
        vec![0],
        conv_non_core,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));
    let conv_non_iota = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Convert,
        vec![raw_non_iota],
        conv_non_iota,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));

    // Helper appending `[0, 1)` mantissa chain on `bits_slot` (with `F32_ONE_BITS` in `or0`!)
    let push_u01 =
        |bundles: &mut Vec<TpuInstructionBundle>, sg: &mut usize, bits_slot: usize| -> usize {
            let c9 = alloc_slot(sg);
            bundles.push(mk_u32_const(9, c9));
            let shr = alloc_slot(sg);
            bundles.push(mk_test_bundle(
                TpuOpCode::ShiftRightLogical,
                vec![bits_slot, c9],
                shr,
                None,
            ));
            let f1_bits = alloc_slot(sg);
            bundles.push(mk_u32_const(F32_ONE_BITS, f1_bits));
            let orb = alloc_slot(sg);
            // Put `f1_bits` FIRST (`or0`) to cover the `else if` arm in `find_uniform_epilogues`!
            bundles.push(mk_test_bundle(TpuOpCode::Or, vec![f1_bits, shr], orb, None));
            let bc = alloc_slot(sg);
            bundles.push(mk_test_bundle(
                TpuOpCode::BitcastConvert,
                vec![orb],
                bc,
                None,
            ));
            let u01 = alloc_slot(sg);
            bundles.push(mk_test_bundle(
                TpuOpCode::SubF32,
                vec![bc, f1_bits],
                u01,
                Some(mk_test_shape(ElementType::F32, &[4])),
            ));
            u01
        };

    // (C) Non-iota UniformF32 with runtime `minval` (slot 4) and const `maxval` (`2.0`) + clamp (`c0 == add_out`) + Reshape alias
    let core_u_rt_min = push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, 2, 3, 4);
    let u01_a = push_u01(&mut prog_bundles, &mut slot_gen, core_u_rt_min);
    let c_max2 = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_u32_const(2.0_f32.to_bits(), c_max2));
    let span_a = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::SubF32,
        vec![c_max2, 4],
        span_a,
        None,
    ));
    let mul_a = alloc_slot(&mut slot_gen);
    // Put `span_a` FIRST (`m0`) and `u01_a` SECOND (`m1`) to cover `else if u01_map.get(&m1)`!
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::MulF32,
        vec![span_a, u01_a],
        mul_a,
        None,
    ));
    let add_a = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::AddF32,
        vec![4, mul_a],
        add_a,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));
    let clamp_a = alloc_slot(&mut slot_gen);
    // Put `add_a` FIRST (`c0 == b.output_slot`) to cover the first disjunct in `matches_clamp`!
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::MaxF32,
        vec![add_a, 4],
        clamp_a,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));
    let clamp_a_rsh = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Reshape,
        vec![clamp_a],
        clamp_a_rsh,
        Some(mk_test_shape(ElementType::F32, &[2, 2])),
    ));

    // (D) Non-iota UniformF32 with const `minval` (`0.0`) and runtime `maxval` (slot 5)
    let core_u_rt_max = push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, 2, 3, 4);
    let u01_b = push_u01(&mut prog_bundles, &mut slot_gen, core_u_rt_max);
    let c_min0 = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_u32_const(0.0_f32.to_bits(), c_min0));
    let span_b = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::SubF32,
        vec![5, c_min0],
        span_b,
        None,
    ));
    let mul_b = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::MulF32,
        vec![u01_b, span_b],
        mul_b,
        None,
    ));
    let add_b = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::AddF32,
        vec![mul_b, c_min0],
        add_b,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));

    // (E) Non-iota NormalF32
    let core_norm_ni = push_rolled_threefry_core(&mut prog_bundles, &mut slot_gen, 0, 1, 2, 3, 4);
    let u01_n = push_u01(&mut prog_bundles, &mut slot_gen, core_norm_ni);
    let c_nmin = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_u32_const(NORMAL_UNIFORM_MIN_BITS, c_nmin));
    let c_nmax = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_u32_const(F32_ONE_BITS, c_nmax));
    let span_n = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::SubF32,
        vec![c_nmax, c_nmin],
        span_n,
        None,
    ));
    let mul_n = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::MulF32,
        vec![u01_n, span_n],
        mul_n,
        None,
    ));
    let add_n = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::AddF32,
        vec![mul_n, c_nmin],
        add_n,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));
    let ei_n = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(TpuOpCode::ErfInv, vec![add_n], ei_n, None));
    let c_sq2 = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_u32_const(std::f32::consts::SQRT_2.to_bits(), c_sq2));
    let norm_out = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::MulF32,
        vec![c_sq2, ei_n],
        norm_out,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));
    let conv_claimed = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::Convert,
        vec![core_norm_ni],
        conv_claimed,
        Some(mk_test_shape(ElementType::F32, &[4])),
    ));

    // (F) 2-op and 1-op Philox (`RngBitGenerator`)
    let philox_2op = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::RngBitGenerator,
        vec![0, 1],
        philox_2op,
        None,
    ));
    let philox_1op = alloc_slot(&mut slot_gen);
    prog_bundles.push(mk_test_bundle(
        TpuOpCode::RngBitGenerator,
        vec![0],
        philox_1op,
        Some(mk_test_shape(ElementType::U32, &[4])),
    ));

    let rep = PrngBitwiseFusionPass.fuse_instruction_bundles(
        &mut prog_bundles,
        &[
            odd_rsh,
            odd_conv_f32,
            raw_non_iota,
            conv_empty,
            conv_non_core,
            conv_non_iota,
            clamp_a_rsh,
            add_b,
            norm_out,
            conv_claimed,
            philox_2op,
            philox_1op,
        ],
    );
    assert!(rep.threefry_rolled_loops_fused >= 5);
    assert!(rep.uniform_epilogues_fused >= 2);
    assert_eq!(rep.normal_epilogues_fused, 1);
    assert_eq!(rep.philox_dags_fused, 2);

    // 4. End-to-end RandIntI32 fusion (both compile-time bounds AND runtime min/max bounds!)
    for (const_lo, const_hi) in [
        (Some(-5_i32), Some(15_i32)),
        (None, Some(15_i32)),
        (Some(0_i32), None),
    ] {
        let mut ri_bundles = Vec::new();
        let mut rslot = 10_usize;

        let c65536 = alloc_slot(&mut rslot);
        ri_bundles.push(mk_u32_const(65_536, c65536));

        // Iota(4) -> c0 [0:2], c1 [2:4] for 2-key split parent AND hi/lo streams
        let iot4 = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            iot4,
            Some(mk_test_shape(ElementType::U32, &[4])),
        ));
        let sc0 = alloc_slot(&mut rslot);
        let mut b_sc0 = mk_test_bundle(TpuOpCode::Slice, vec![iot4], sc0, None);
        b_sc0.attrs.slice_starts = vec![0];
        b_sc0.attrs.slice_limits = vec![2];
        ri_bundles.push(b_sc0);
        let sc1 = alloc_slot(&mut rslot);
        let mut b_sc1 = mk_test_bundle(TpuOpCode::Slice, vec![iot4], sc1, None);
        b_sc1.attrs.slice_starts = vec![2];
        b_sc1.attrs.slice_limits = vec![4];
        ri_bundles.push(b_sc1);

        let split_cat = push_rolled_threefry_core(&mut ri_bundles, &mut rslot, 0, 1, sc0, sc1, 4);
        let split_2x2 = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::Reshape,
            vec![split_cat],
            split_2x2,
            Some(mk_test_shape(ElementType::U32, &[2, 2])),
        ));

        // Slice hi_key [0:1] and lo_key [1:2] from split_2x2, then slice word0 [0:1] and word1 [1:2]
        let slice_subkey = |bundles: &mut Vec<TpuInstructionBundle>,
                            rs: &mut usize,
                            start: usize|
         -> (usize, usize) {
            let sk = alloc_slot(rs);
            let mut b_sk = mk_test_bundle(TpuOpCode::Slice, vec![split_2x2], sk, None);
            b_sk.attrs.slice_starts = vec![start, 0];
            b_sk.attrs.slice_limits = vec![start + 1, 2];
            bundles.push(b_sk);
            let sk_1d = alloc_slot(rs);
            bundles.push(mk_test_bundle(TpuOpCode::Reshape, vec![sk], sk_1d, None));
            let w0 = alloc_slot(rs);
            let mut b_w0 = mk_test_bundle(TpuOpCode::Slice, vec![sk_1d], w0, None);
            b_w0.attrs.slice_starts = vec![0];
            b_w0.attrs.slice_limits = vec![1];
            bundles.push(b_w0);
            let w1 = alloc_slot(rs);
            let mut b_w1 = mk_test_bundle(TpuOpCode::Slice, vec![sk_1d], w1, None);
            b_w1.attrs.slice_starts = vec![1];
            b_w1.attrs.slice_limits = vec![2];
            bundles.push(b_w1);
            (w0, w1)
        };
        let (hk0, hk1) = slice_subkey(&mut ri_bundles, &mut rslot, 0);
        let (lk0, lk1) = slice_subkey(&mut ri_bundles, &mut rslot, 1);

        let hi_bits = push_rolled_threefry_core(&mut ri_bundles, &mut rslot, hk0, hk1, sc0, sc1, 4);
        let lo_bits = push_rolled_threefry_core(&mut ri_bundles, &mut rslot, lk0, lk1, sc0, sc1, 4);

        #[allow(clippy::cast_sign_loss)]
        let lo_raw = const_lo.map_or(2, |v| {
            let s = alloc_slot(&mut rslot);
            ri_bundles.push(mk_u32_const(v as u32, s));
            s
        });
        #[allow(clippy::cast_sign_loss)]
        let hi_raw = const_hi.map_or(3, |v| {
            let s = alloc_slot(&mut rslot);
            ri_bundles.push(mk_u32_const(v as u32, s));
            s
        });

        // Wrap bounds in i32::MIN / i32::MAX clip (`MinF32` / `MaxF32`) in both operand orders!
        let bound_max_i32 = alloc_slot(&mut rslot);
        #[allow(clippy::cast_sign_loss)]
        ri_bundles.push(mk_u32_const(i32::MAX as u32, bound_max_i32));
        let bound_min_i32 = alloc_slot(&mut rslot);
        #[allow(clippy::cast_sign_loss)]
        ri_bundles.push(mk_u32_const(i32::MIN as u32, bound_min_i32));

        let lo_cl1 = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::MinF32,
            vec![bound_max_i32, lo_raw],
            lo_cl1,
            None,
        ));
        let lo_cl2 = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::MaxF32,
            vec![bound_min_i32, lo_cl1],
            lo_cl2,
            None,
        ));

        let hi_cl1 = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::MinF32,
            vec![hi_raw, bound_max_i32],
            hi_cl1,
            None,
        ));
        let hi_cl2 = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::MaxF32,
            vec![hi_cl1, bound_min_i32],
            hi_cl2,
            None,
        ));

        let diff = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::SubF32,
            vec![hi_cl2, lo_cl2],
            diff,
            None,
        ));
        let span_sel = alloc_slot(&mut rslot);
        // Diamond Select `(cond, diff, diff)` exercises `!visited.insert(peeled)` too!
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::Select,
            vec![c65536, c65536, diff],
            span_sel,
            None,
        ));

        let hi_rem = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::Rem,
            vec![hi_bits, span_sel],
            hi_rem,
            None,
        ));
        let lo_rem = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::Rem,
            vec![lo_bits, span_sel],
            lo_rem,
            None,
        ));
        let hi_mul = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::MulF32,
            vec![c65536, hi_rem],
            hi_mul,
            None,
        ));
        let comb_add = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::AddS32,
            vec![hi_mul, lo_rem],
            comb_add,
            None,
        ));
        let outer_rem = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::Rem,
            vec![comb_add, span_sel],
            outer_rem,
            None,
        ));
        let ri_out = alloc_slot(&mut rslot);
        ri_bundles.push(mk_test_bundle(
            TpuOpCode::AddS32,
            vec![outer_rem, lo_cl2],
            ri_out,
            Some(mk_test_shape(ElementType::S32, &[4])),
        ));

        let ri_rep = PrngBitwiseFusionPass.fuse_instruction_bundles(&mut ri_bundles, &[ri_out]);
        assert_eq!(ri_rep.randint_epilogues_fused, 1);
        let expected_len = if const_lo.is_some() && const_hi.is_some() {
            1
        } else {
            2
        };
        assert_eq!(ri_bundles.len(), expected_len);
    }
}
