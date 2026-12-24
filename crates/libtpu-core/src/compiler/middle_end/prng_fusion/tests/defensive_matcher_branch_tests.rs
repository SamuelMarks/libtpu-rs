//! Unit tests for internal PRNG matcher guards, planar consumers, and split branches.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_prng_internal_matchers_and_dce_all_defensive_branches() {
    // Direct unit tests for all defensive rejection arms across internal matchers & DCE.
    let u32_sh = mk_test_shape(ElementType::U32, &[4]);
    let s32_sh = mk_test_shape(ElementType::S32, &[4]);
    let f32_sh = mk_test_shape(ElementType::F32, &[4]);

    // 1. `const_u32_vec` (non-Constant & empty constant_bytes), `is_same_kind_convert`, `peel_views`, `peel_bitcast_and_views`
    let mut b_empty_c = mk_test_bundle(TpuOpCode::Constant, Vec::new(), 0, Some(u32_sh.clone()));
    b_empty_c.attrs.constant_bytes = Vec::new();
    let b_non_c = mk_test_bundle(TpuOpCode::NegF32, vec![99], 1, Some(f32_sh.clone()));
    let mut b_conv_same = mk_test_bundle(TpuOpCode::Convert, vec![0], 2, Some(u32_sh.clone()));
    b_conv_same.attrs.input_shapes = vec![u32_sh.clone()];
    let mut b_conv_int = mk_test_bundle(TpuOpCode::Convert, vec![0], 3, Some(u32_sh.clone()));
    b_conv_int.attrs.input_shapes = vec![s32_sh];
    let mut b_conv_f = mk_test_bundle(TpuOpCode::Convert, vec![0], 4, Some(f32_sh));
    b_conv_f.attrs.input_shapes = vec![u32_sh];
    let b_rsh_empty = mk_test_bundle(TpuOpCode::Reshape, Vec::new(), 5, None);
    let b_bc_empty = mk_test_bundle(TpuOpCode::BitcastConvert, Vec::new(), 6, None);
    let v_bundles = vec![
        b_empty_c,
        b_non_c,
        b_conv_same,
        b_conv_int,
        b_conv_f,
        b_rsh_empty,
        b_bc_empty,
    ];
    let v_def = build_slot_def_map(&v_bundles);
    assert_eq!(const_u32_vec(&v_bundles, &v_def, 0), None);
    assert_eq!(const_u32_vec(&v_bundles, &v_def, 1), None);
    assert_eq!(peel_views(&v_bundles, &v_def, 2), 0);
    assert_eq!(peel_views(&v_bundles, &v_def, 3), 0);
    assert_eq!(peel_views(&v_bundles, &v_def, 4), 4);
    assert_eq!(peel_views(&v_bundles, &v_def, 5), 5);
    assert_eq!(peel_bitcast_and_views(&v_bundles, &v_def, 6), 6);

    // 2. `while_cond_has_trip_count_five`
    let w_no_sub = mk_test_bundle(TpuOpCode::While, Vec::new(), 0, None);
    assert!(!while_cond_has_trip_count_five(&w_no_sub));
    let mut w_no_five = mk_test_bundle(TpuOpCode::While, Vec::new(), 0, None);
    w_no_five.attrs.sub_computations = vec![vec![mk_u32_const(4, 1)]];
    assert!(!while_cond_has_trip_count_five(&w_no_five));
    let mut w_no_lt = mk_test_bundle(TpuOpCode::While, Vec::new(), 0, None);
    w_no_lt.attrs.sub_computations = vec![vec![mk_u32_const(5, 1)]];
    assert!(!while_cond_has_trip_count_five(&w_no_lt));

    // 3. `is_threefry_parity_xor` & `extract_counter_addend` & `collect_ks2_key_pairs` & `match_unrolled_round20_outputs`
    let par_bundles = vec![
        mk_u32_const(THREEFRY2X32_PARITY, 1),                   // parity
        mk_u32_const(5, 2),                                     // round 5
        mk_u32_const(99, 3),                                    // non-parity
        mk_test_bundle(TpuOpCode::XorBytes, vec![10], 4, None), // 1-op xor
        mk_test_bundle(TpuOpCode::AddS32, vec![10, 1], 5, None), // non-xor outer
        mk_test_bundle(TpuOpCode::XorBytes, vec![10, 3], 6, None), // no parity
        mk_test_bundle(TpuOpCode::XorBytes, vec![1, 999], 7, None), // parity in op0, inner missing
        mk_test_bundle(TpuOpCode::XorBytes, vec![1, 4], 8, None), // inner 1-op
        mk_test_bundle(TpuOpCode::XorBytes, vec![1, 5], 9, None), // inner non-xor
        mk_test_bundle(TpuOpCode::XorBytes, vec![21, 20], 11, None), // reversed keys (k1 ^ k0)
        mk_test_bundle(TpuOpCode::XorBytes, vec![1, 11], 12, None), // parity ^ (k1 ^ k0)
        mk_test_bundle(TpuOpCode::AddS32, vec![30], 13, None),  // 1-op add
        mk_test_bundle(TpuOpCode::XorBytes, vec![30, 20], 14, None), // non-add
        mk_test_bundle(TpuOpCode::AddS32, vec![30, 31], 15, None), // neither key matches
        // Round-20 outputs: y0 = x + ks2(12), y1 = 5(2) + (x + k1(21))
        mk_test_bundle(TpuOpCode::AddS32, vec![40, 12], 16, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![41, 21], 17, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![2, 17], 18, None), // 5 in op0, cand_b (20 vs 21)
        mk_test_bundle(TpuOpCode::AddS32, vec![3, 17], 19, None), // no 5
        mk_test_bundle(TpuOpCode::AddS32, vec![2, 15], 22, None), // inner add matches neither cand_a nor cand_b
    ];
    let p_def = build_slot_def_map(&par_bundles);
    assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 999, 20, 21));
    assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 4, 20, 21));
    assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 5, 20, 21));
    assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 6, 20, 21));
    assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 7, 20, 21));
    assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 8, 20, 21));
    assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 9, 20, 21));
    assert!(is_threefry_parity_xor(&par_bundles, &p_def, 12, 20, 21));
    assert!(!is_threefry_parity_xor(&par_bundles, &p_def, 12, 20, 99));

    assert_eq!(extract_counter_addend(&par_bundles, &p_def, 13, 20), None);
    assert_eq!(extract_counter_addend(&par_bundles, &p_def, 14, 20), None);
    assert_eq!(extract_counter_addend(&par_bundles, &p_def, 15, 20), None);

    let ks2_pairs = collect_ks2_key_pairs(&par_bundles, &p_def);
    assert!(ks2_pairs.contains_key(&12));
    assert_eq!(
        match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 13, 18),
        None
    );
    assert_eq!(
        match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 4, 18),
        None
    );
    assert_eq!(
        match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 13),
        None
    );
    assert_eq!(
        match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 4),
        None
    );
    assert_eq!(
        match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 19),
        None
    );
    assert_eq!(
        match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 22),
        None
    );
    assert_eq!(
        match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_pairs, 16, 18),
        Some((21, 20))
    );
    // Also test cand_a matching first in `match_unrolled_round20_outputs`
    let mut ks2_swapped = BTreeMap::new();
    ks2_swapped.insert(12, (20, 21));
    assert_eq!(
        match_unrolled_round20_outputs(&par_bundles, &p_def, &ks2_swapped, 16, 18),
        Some((21, 20))
    );

    // 4. `match_prng_key_from_seed` & `resolve_key_source` & `recognize_iota_planar_counters`
    let mk_sl = |src: Vec<usize>, out: usize, st: usize, lim: usize| {
        let mut s = mk_test_bundle(TpuOpCode::Slice, src, out, None);
        s.attrs.slice_starts = vec![st];
        s.attrs.slice_limits = vec![lim];
        s
    };
    let key_bundles = vec![
        mk_u32_const(32, 1),
        mk_u32_const(16, 2),
        mk_u32_const(u32::MAX, 3),
        mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100, 1], 4, None), // valid hi
        mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100], 5, None),    // 1-op hi
        mk_test_bundle(TpuOpCode::AddS32, vec![100, 1], 6, None),            // non-shr hi
        mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100, 2], 7, None), // shift != 32
        mk_test_bundle(TpuOpCode::And, vec![3, 100], 8, None),               // mask in a0!
        mk_test_bundle(TpuOpCode::And, vec![2, 100], 9, None),               // bad mask
        mk_test_bundle(TpuOpCode::Concatenate, vec![4], 10, None),           // 1-op cat
        mk_test_bundle(TpuOpCode::AddS32, vec![4, 8], 11, None),             // non-cat
        mk_test_bundle(TpuOpCode::Concatenate, vec![5, 8], 12, None),
        mk_test_bundle(TpuOpCode::Concatenate, vec![6, 8], 13, None),
        mk_test_bundle(TpuOpCode::Concatenate, vec![7, 8], 14, None),
        mk_test_bundle(TpuOpCode::Concatenate, vec![4, 9], 15, None),
        mk_test_bundle(TpuOpCode::Concatenate, vec![4, 8], 16, None), // valid (mask in a0)
        mk_test_bundle(TpuOpCode::Concatenate, vec![4, 100], 17, None), // valid (direct lo_slot, no And!)
        // Slice variants for `resolve_key_source` & `recognize_iota_planar_counters`
        mk_sl(vec![16], 20, 0, 1),
        mk_sl(vec![16], 21, 1, 2),
        mk_sl(vec![17], 22, 0, 1),
        mk_sl(vec![16], 23, 0, 2),
        mk_sl(vec![16], 24, 0, 0),
        mk_sl(Vec::new(), 25, 0, 1),
        // Non-iota / bad Concatenate counter sources
        mk_test_bundle(TpuOpCode::Concatenate, vec![30], 31, None), // 1-op cat
        mk_test_bundle(TpuOpCode::Concatenate, vec![1, 2], 32, None), // first not iota
        mk_test_bundle(TpuOpCode::Iota, Vec::new(), 33, None),
        mk_test_bundle(TpuOpCode::Concatenate, vec![33, 2], 34, None), // pad != 0
        mk_sl(vec![31], 35, 0, 2),
        mk_sl(vec![31], 36, 2, 4),
        mk_sl(vec![32], 37, 0, 2),
        mk_sl(vec![32], 38, 2, 4),
        mk_sl(vec![34], 39, 0, 2),
        mk_sl(vec![34], 40, 2, 4),
        mk_sl(vec![1], 41, 0, 2),
        mk_sl(vec![1], 42, 2, 4),
    ];
    let k_def = build_slot_def_map(&key_bundles);
    assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 10), None);
    assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 11), None);
    assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 12), None);
    assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 13), None);
    assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 14), None);
    assert_eq!(match_prng_key_from_seed(&key_bundles, &k_def, 15), None);
    assert_eq!(
        match_prng_key_from_seed(&key_bundles, &k_def, 16),
        Some(100)
    );
    assert_eq!(
        match_prng_key_from_seed(&key_bundles, &k_def, 17),
        Some(100)
    );

    assert_eq!(
        resolve_key_source(&key_bundles, &k_def, 20, 4).0,
        PrngKeyInputMode::SplitKeyWords
    );
    assert_eq!(
        resolve_key_source(&key_bundles, &k_def, 4, 21).0,
        PrngKeyInputMode::SplitKeyWords
    );
    assert_eq!(
        resolve_key_source(&key_bundles, &k_def, 21, 21).0,
        PrngKeyInputMode::SplitKeyWords
    );
    assert_eq!(
        resolve_key_source(&key_bundles, &k_def, 23, 21).0,
        PrngKeyInputMode::SplitKeyWords
    );
    assert_eq!(
        resolve_key_source(&key_bundles, &k_def, 20, 23).0,
        PrngKeyInputMode::SplitKeyWords
    );
    assert_eq!(
        resolve_key_source(&key_bundles, &k_def, 20, 22).0,
        PrngKeyInputMode::SplitKeyWords
    );
    assert_eq!(
        resolve_key_source(&key_bundles, &k_def, 25, 21).0,
        PrngKeyInputMode::SplitKeyWords
    );

    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 4, 21),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 20, 4),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 20, 22),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 24, 21),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 21, 23),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 20, 20),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 20, 23),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 35, 36),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 37, 38),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 39, 40),
        None
    );
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &k_def, 41, 42),
        None
    );

    // 5. Rolled & unrolled core finder rejection branches
    let mut bad_w1 = mk_test_bundle(TpuOpCode::While, vec![0; 9], 50, None);
    bad_w1.attrs.while_state_slots = vec![0; 4]; // len != 9
    let mut bad_w2 = mk_test_bundle(TpuOpCode::While, vec![1, 0, 0, 0, 0, 0, 0, 2, 3], 51, None);
    bad_w2.attrs.while_state_slots = (51..60).collect();
    let mut rolled_rejs = vec![
        mk_u32_const(0, 0),
        mk_u32_const(1, 1),
        mk_u32_vec_const(&THREEFRY_ROT_EVEN, 2),
        mk_u32_vec_const(&THREEFRY_ROT_ODD, 3),
        mk_u32_const(THREEFRY2X32_PARITY, 4),
        mk_test_bundle(TpuOpCode::XorBytes, vec![10, 11], 5, None),
        mk_test_bundle(TpuOpCode::XorBytes, vec![5, 4], 6, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![12, 10], 7, None),
        bad_w1,
        bad_w2, // init_iter != 0
    ];
    // Add variants failing rot0, rot1, trip_count_five, parity_xor, c0_slot, c1_slot
    for (ops, has_cond5) in [
        (vec![0, 0, 7, 7, 11, 6, 10, 3, 3], true),  // rot0 != EVEN
        (vec![0, 0, 7, 7, 11, 6, 10, 2, 2], true),  // rot1 != ODD
        (vec![0, 0, 7, 7, 11, 6, 10, 2, 3], false), // !trip_count_five
        (vec![0, 0, 7, 7, 11, 1, 10, 2, 3], true),  // !parity_xor
        (vec![0, 0, 1, 7, 11, 6, 10, 2, 3], true),  // c0_slot None
        (vec![0, 0, 7, 1, 11, 6, 10, 2, 3], true),  // c1_slot None
    ] {
        let mut w = mk_test_bundle(TpuOpCode::While, ops, 70, None);
        w.attrs.while_state_slots = (70..79).collect();
        if has_cond5 {
            w.attrs.sub_computations = vec![vec![
                mk_u32_const(5, 80),
                mk_test_bundle(TpuOpCode::CompareLt, vec![0, 80], 81, None),
            ]];
        }
        rolled_rejs.push(w);
    }
    let r_def = build_slot_def_map(&rolled_rejs);
    let mut r_cores = BTreeMap::new();
    PrngBitwiseFusionPass::find_rolled_threefry_cores(&rolled_rejs, &r_def, &mut r_cores);
    assert!(r_cores.is_empty());

    // Unrolled core finder rejection branches (<20 rots, bad ShiftLefts, 1-op Concatenate, already in out_cores,
    // <20 prior_rots before early Concatenate, wrong rotation order, and missing counter addend)
    let mut un_rejs = vec![
        mk_u32_const(THREEFRY2X32_PARITY, 1),
        mk_u32_const(5, 2),
        mk_u32_const(7, 3), // non-Threefry shift
        mk_test_bundle(TpuOpCode::XorBytes, vec![10, 11], 4, None),
        mk_test_bundle(TpuOpCode::XorBytes, vec![4, 1], 5, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![50, 5], 6, None), // y0
        mk_test_bundle(TpuOpCode::AddS32, vec![51, 10], 7, None), // x1 + k0
        mk_test_bundle(TpuOpCode::AddS32, vec![7, 2], 8, None),  // y1
        mk_test_bundle(TpuOpCode::ShiftLeft, vec![50], 9, None), // 1-op ShiftLeft
        mk_test_bundle(TpuOpCode::ShiftLeft, vec![50, 99], 12, None), // non-const shift
        mk_test_bundle(TpuOpCode::ShiftLeft, vec![50, 3], 13, None), // shift 7 not in rotations
        // Early Concatenate before 20 rotations (`tail20` None) + 1-op Concatenate + non-matching Concatenate
        mk_test_bundle(TpuOpCode::Concatenate, vec![6], 14, None),
        mk_test_bundle(TpuOpCode::Concatenate, vec![1, 2], 15, None),
        mk_test_bundle(TpuOpCode::Concatenate, vec![6, 8], 16, None),
    ];
    // Push 20 valid shifts of `13` (wrong rotation pattern!) -> Concatenate -> then 20 canonical shifts -> Concatenate (no init_c0/c1!)
    let c13 = 200_usize;
    un_rejs.push(mk_u32_const(13, c13));
    for i in 0..20_usize {
        un_rejs.push(mk_test_bundle(
            TpuOpCode::ShiftLeft,
            vec![50, c13],
            201 + i,
            None,
        ));
    }
    un_rejs.push(mk_test_bundle(
        TpuOpCode::Concatenate,
        vec![6, 8],
        230,
        None,
    ));
    for (i, &rot) in (0..20_usize).filter_map(|r| THREEFRY2X32_ROTATIONS.get(r & 7).map(|v| (r, v)))
    {
        let cs = 300 + i * 2;
        un_rejs.push(mk_u32_const(rot, cs));
        un_rejs.push(mk_test_bundle(
            TpuOpCode::ShiftLeft,
            vec![50, cs],
            cs + 1,
            None,
        ));
    }
    un_rejs.push(mk_test_bundle(
        TpuOpCode::Concatenate,
        vec![6, 8],
        400,
        None,
    ));
    un_rejs.push(mk_test_bundle(
        TpuOpCode::Concatenate,
        vec![6, 8],
        401,
        None,
    ));
    let u_def = build_slot_def_map(&un_rejs);
    let mut u_cores = BTreeMap::new();
    let dummy_core = ThreefryCoreMatch {
        key_mode: PrngKeyInputMode::SplitKeyWords,
        key_operands: vec![10, 11],
        c0_slot: 12,
        c1_slot: 13,
        half_lanes: 2,
        output_elems: 4,
        iota_counters: true,
        planar_bundle_idx: 0,
        is_rolled: true,
        stream_mode: ThreefryStreamCombineMode::PlanarConcat,
        is_interleaved_split: false,
    };
    u_cores.insert(401, dummy_core.clone());
    PrngBitwiseFusionPass::find_unrolled_threefry_cores(&un_rejs, &u_def, &mut u_cores);
    assert_eq!(u_cores.len(), 1);

    // 6. Uniform / Normal / RandInt matcher rejection branches & DCE control-flow / side-effect preservation
    let mut ep_rejs = vec![
        mk_u32_const(F32_ONE_BITS, 1),
        mk_u32_const(9, 2),
        mk_u32_const(std::f32::consts::SQRT_2.to_bits(), 3),
        mk_u32_const(65_536, 4),
        // Uniform rejections: 1-op SubF32, missing bitcast_in, non-Or, 1-op Or, non-F32_ONE Or,
        // missing shr_slot, non-Shr, 1-op Shr, non-const shift, non-core bits_slot
        mk_test_bundle(TpuOpCode::SubF32, vec![10], 10, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![999, 1], 11, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![1, 1], 12, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![12, 1], 13, None),
        mk_test_bundle(TpuOpCode::Or, vec![1], 14, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![14, 1], 15, None),
        mk_test_bundle(TpuOpCode::Or, vec![2, 2], 16, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![16, 1], 17, None),
        mk_test_bundle(TpuOpCode::Or, vec![998, 1], 18, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![18, 1], 19, None),
        mk_test_bundle(TpuOpCode::Or, vec![12, 1], 20, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![20, 1], 21, None),
        mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100], 22, None),
        mk_test_bundle(TpuOpCode::Or, vec![22, 1], 23, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![23, 1], 24, None),
        mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![100, 997], 25, None),
        mk_test_bundle(TpuOpCode::Or, vec![25, 1], 26, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![26, 1], 27, None),
        mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![996, 2], 28, None),
        mk_test_bundle(TpuOpCode::Or, vec![28, 1], 29, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![29, 1], 30, None),
        // Valid u01 on slot 500 -> slot 33
        mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![500, 2], 31, None),
        mk_test_bundle(TpuOpCode::Or, vec![31, 1], 32, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![32, 1], 33, None),
        // Scaled uniform rejections: 1-op AddF32, non-Mul, 1-op Mul, non-u01 Mul, missing span, non-Sub, 1-op Sub, sub_min != min, non-matching MaxF32
        mk_test_bundle(TpuOpCode::AddF32, vec![33], 34, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![33], 35, None),
        mk_test_bundle(TpuOpCode::AddF32, vec![35, 1], 36, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![1, 2], 37, None),
        mk_test_bundle(TpuOpCode::AddF32, vec![37, 1], 38, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![33, 995], 39, None),
        mk_test_bundle(TpuOpCode::AddF32, vec![39, 1], 40, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![33, 12], 41, None),
        mk_test_bundle(TpuOpCode::AddF32, vec![41, 1], 42, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![33, 10], 43, None),
        mk_test_bundle(TpuOpCode::AddF32, vec![43, 1], 44, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![3, 2], 45, None), // sub_min = 2
        mk_test_bundle(TpuOpCode::MulF32, vec![33, 45], 46, None),
        mk_test_bundle(TpuOpCode::AddF32, vec![46, 1], 47, None), // min = 1 != 2
        mk_test_bundle(TpuOpCode::AddF32, vec![46, 2], 48, None), // valid scaled uniform!
        mk_test_bundle(TpuOpCode::MaxF32, vec![48], 49, None),    // 1-op MaxF32
        mk_test_bundle(TpuOpCode::MaxF32, vec![48, 1], 50, None), // c0 == out, c1 != min
        mk_test_bundle(TpuOpCode::MaxF32, vec![1, 48], 51, None), // c1 == out, c0 != min
        // Normal rejections: 1-op MulF32, missing erfinv_cand, non-ErfInv, empty ErfInv, non-uniform u_slot, wrong min/max bits
        mk_test_bundle(TpuOpCode::MulF32, vec![3], 52, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![994, 3], 53, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![12, 3], 54, None),
        mk_test_bundle(TpuOpCode::ErfInv, Vec::new(), 55, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![55, 3], 56, None),
        mk_test_bundle(TpuOpCode::ErfInv, vec![993], 57, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![57, 3], 58, None),
        mk_test_bundle(TpuOpCode::ErfInv, vec![33], 59, None), // u01 has min=0 != -0.99999994
        mk_test_bundle(TpuOpCode::MulF32, vec![59, 3], 60, None),
    ];
    // Add uniform with NORMAL_UNIFORM_MIN_BITS and max != 1.0 to test `const_maxval_bits == Some(F32_ONE_BITS)` F!
    ep_rejs.push(mk_u32_const(NORMAL_UNIFORM_MIN_BITS, 61));
    ep_rejs.push(mk_test_bundle(TpuOpCode::SubF32, vec![3, 61], 62, None));
    ep_rejs.push(mk_test_bundle(TpuOpCode::MulF32, vec![33, 62], 63, None));
    ep_rejs.push(mk_test_bundle(TpuOpCode::AddF32, vec![63, 61], 64, None));
    ep_rejs.push(mk_test_bundle(TpuOpCode::ErfInv, vec![64], 65, None));
    ep_rejs.push(mk_test_bundle(TpuOpCode::MulF32, vec![65, 3], 66, None));

    let mut ep_cores = BTreeMap::new();
    ep_cores.insert(500, dummy_core.clone());
    let ep_def = build_slot_def_map(&ep_rejs);
    let mut ep_unifs = PrngBitwiseFusionPass::find_uniform_epilogues(&ep_rejs, &ep_def, &ep_cores);
    let empty_rsh = vec![mk_test_bundle(TpuOpCode::Reshape, Vec::new(), 70, None)];
    propagate_view_aliases(&empty_rsh, &mut ep_cores);
    propagate_uniform_view_aliases(&empty_rsh, &mut ep_unifs);
    let ep_norms = PrngBitwiseFusionPass::find_normal_epilogues(&ep_rejs, &ep_def, &ep_unifs);
    assert!(ep_norms.is_empty());

    // RandInt helper rejection branches (`match_dual_stream_mod_reduction`, `match_two_way_split_parent`,
    // `peel_i32_clip`, `extract_randint_min_max_slots`, `find_randint_epilogues`, `rewrite_remaining_raw_and_split_cores`)
    let ri_rej_bundles = vec![
        mk_u32_const(65_536, 1),
        mk_test_bundle(TpuOpCode::Rem, vec![10], 2, None), // 1-op Rem
        mk_test_bundle(TpuOpCode::AddS32, vec![10, 11], 3, None), // non-Rem outer
        mk_test_bundle(TpuOpCode::AddS32, vec![10], 4, None), // 1-op Add
        mk_test_bundle(TpuOpCode::Rem, vec![4, 1], 5, None),
        mk_test_bundle(TpuOpCode::XorBytes, vec![10, 11], 6, None), // non-Add inner
        mk_test_bundle(TpuOpCode::Rem, vec![6, 1], 7, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![10], 8, None), // 1-op Mul
        mk_test_bundle(TpuOpCode::Rem, vec![500], 9, None),   // 1-op lo_rem
        mk_test_bundle(TpuOpCode::Rem, vec![999, 1], 10, None), // non-core lo_rem
        mk_test_bundle(TpuOpCode::Rem, vec![500, 1], 11, None), // valid core 500 rem
        mk_test_bundle(TpuOpCode::Rem, vec![501, 1], 12, None), // non-iota core 501 rem
        mk_test_bundle(TpuOpCode::Rem, vec![502, 1], 13, None), // diff len core 502 rem
        mk_test_bundle(TpuOpCode::MulF32, vec![1, 1], 14, None), // Mul without core rem
        mk_test_bundle(TpuOpCode::MulF32, vec![1, 12], 15, None), // Mul with non-iota hi
        mk_test_bundle(TpuOpCode::MulF32, vec![1, 13], 16, None), // Mul with diff len hi
        mk_test_bundle(TpuOpCode::MulF32, vec![1, 11], 17, None), // Mul with valid hi
        mk_test_bundle(TpuOpCode::Rem, Vec::new(), 46, None), // 0-op Rem
        mk_test_bundle(TpuOpCode::MulF32, vec![999, 10], 47, None), // missing hi_rem_cand & non-core hi
        mk_test_bundle(TpuOpCode::MulF32, vec![46, 1], 48, None),   // 0-op hi_rem_b
        mk_test_bundle(TpuOpCode::AddS32, vec![47, 11], 49, None),
        mk_test_bundle(TpuOpCode::Rem, vec![49, 1], 50, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![48, 11], 51, None),
        mk_test_bundle(TpuOpCode::Rem, vec![51, 1], 52, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![8, 9], 18, None),
        mk_test_bundle(TpuOpCode::Rem, vec![18, 1], 19, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![14, 3], 20, None), // lo_rem non-Rem
        mk_test_bundle(TpuOpCode::Rem, vec![20, 1], 21, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![14, 9], 22, None), // lo_rem 1-op
        mk_test_bundle(TpuOpCode::Rem, vec![22, 1], 23, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![14, 10], 24, None), // lo_rem non-core
        mk_test_bundle(TpuOpCode::Rem, vec![24, 1], 25, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![14, 11], 26, None), // hi not Rem
        mk_test_bundle(TpuOpCode::Rem, vec![26, 1], 27, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![15, 11], 28, None), // hi non-iota
        mk_test_bundle(TpuOpCode::Rem, vec![28, 1], 29, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![17, 12], 30, None), // lo non-iota
        mk_test_bundle(TpuOpCode::Rem, vec![30, 1], 31, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![16, 11], 32, None), // output_elems mismatch
        mk_test_bundle(TpuOpCode::Rem, vec![32, 1], 33, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![17, 11], 34, None), // valid mod reduction!
        mk_test_bundle(TpuOpCode::Rem, vec![34, 1], 35, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![35, 1], 36, None), // fails split parent in find_randint!
        // `peel_i32_clip` & `extract_randint_min_max_slots` rejections
        mk_test_bundle(TpuOpCode::MinF32, vec![1, 1], 37, None),
        mk_test_bundle(TpuOpCode::MaxF32, vec![1, 1], 38, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![1], 39, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![1, 4], 40, None), // lo_cand != min_raw
        mk_test_bundle(TpuOpCode::Select, vec![999, 39, 40], 41, None),
        // Split parent slice rejections
        mk_sl(vec![600], 42, 0, 1),
        mk_sl(vec![600], 43, 1, 2),
        mk_sl(vec![601], 44, 1, 2), // different parent
        mk_sl(vec![600], 45, 2, 3), // wrong start
    ];
    let randint_def_map = build_slot_def_map(&ri_rej_bundles);
    let mut randint_cores = BTreeMap::new();
    let mut c_non_iota = dummy_core.clone();
    c_non_iota.iota_counters = false;
    let mut c_len8 = dummy_core.clone();
    c_len8.output_elems = 8;
    randint_cores.insert(500, dummy_core.clone());
    randint_cores.insert(501, c_non_iota.clone());
    randint_cores.insert(502, c_len8);
    for bad_rem in [2, 3, 5, 7, 19, 21, 23, 25, 27, 29, 31, 33, 50, 52] {
        assert!(
            match_dual_stream_mod_reduction(
                &ri_rej_bundles,
                &randint_def_map,
                &randint_cores,
                bad_rem
            )
            .is_none()
        );
    }
    assert!(
        match_dual_stream_mod_reduction(&ri_rej_bundles, &randint_def_map, &randint_cores, 35)
            .is_some()
    );
    assert!(
        PrngBitwiseFusionPass::find_randint_epilogues(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores
        )
        .is_empty()
    );
    assert_eq!(peel_i32_clip(&ri_rej_bundles, &randint_def_map, 37), 37);
    assert_eq!(peel_i32_clip(&ri_rej_bundles, &randint_def_map, 38), 38);
    assert_eq!(
        extract_randint_min_max_slots(&ri_rej_bundles, &randint_def_map, 1, 41),
        None
    );

    // `match_two_way_split_parent` rejections
    let mk_packed = |k_slot: usize| ThreefryCoreMatch {
        key_mode: PrngKeyInputMode::PackedKey2xU32,
        key_operands: vec![k_slot],
        ..dummy_core.clone()
    };
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &dummy_core,
            &mk_packed(43)
        )
        .is_none()
    );
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &mk_packed(42),
            &dummy_core
        )
        .is_none()
    );
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &mk_packed(1),
            &mk_packed(43)
        )
        .is_none()
    );
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &mk_packed(42),
            &mk_packed(1)
        )
        .is_none()
    );
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &mk_packed(43),
            &mk_packed(43)
        )
        .is_none()
    );
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &mk_packed(42),
            &mk_packed(45)
        )
        .is_none()
    );
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &mk_packed(42),
            &mk_packed(44)
        )
        .is_none()
    );
    randint_cores.insert(600, c_non_iota);
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &mk_packed(42),
            &mk_packed(43)
        )
        .is_none()
    );
    let mut c_hl3 = dummy_core.clone();
    c_hl3.half_lanes = 3;
    randint_cores.insert(600, c_hl3);
    assert!(
        match_two_way_split_parent(
            &ri_rej_bundles,
            &randint_def_map,
            &randint_cores,
            &mk_packed(42),
            &mk_packed(43)
        )
        .is_none()
    );

    // 7. `eliminate_dead_bundles` & `collect_read_slots_recursive`:
    //    empty `output_slots`, side-effecting `Outfeed`, live `While` (`while_cond_slot`, `while_body_slots`, `sub_computations`),
    //    and live `Case` (`conditional_result_slots`, `branch_output_slots`).
    let mut dce_vec = vec![mk_u32_const(1, 0), mk_u32_const(2, 1)];
    eliminate_dead_bundles(&mut dce_vec, &[]);
    assert_eq!(dce_vec.len(), 2);

    let mut live_w = mk_test_bundle(TpuOpCode::While, vec![0], 10, None);
    live_w.attrs.while_state_slots = vec![10, 11];
    live_w.attrs.while_cond_slot = Some(1);
    live_w.attrs.while_body_slots = vec![2];
    live_w.attrs.sub_computations =
        vec![vec![mk_test_bundle(TpuOpCode::NegF32, vec![3], 12, None)]];

    let mut live_case = mk_test_bundle(TpuOpCode::Conditional, vec![0], 20, None);
    live_case.attrs.conditional_result_slots = vec![20, 21];
    live_case.attrs.branch_output_slots = vec![vec![4]];

    let side_eff = mk_test_bundle(TpuOpCode::Outfeed, vec![5], 30, None);
    let mut dce_cf = vec![
        mk_u32_const(10, 0),
        mk_u32_const(20, 1),
        mk_u32_const(30, 2),
        mk_u32_const(40, 3),
        mk_u32_const(50, 4),
        mk_u32_const(60, 5),
        mk_u32_const(99, 6), // dead!
        live_w,
        live_case,
        side_eff,
    ];
    eliminate_dead_bundles(&mut dce_cf, &[11, 21]);
    assert_eq!(dce_cf.len(), 9);
    assert!(!dce_cf.iter().any(|b| b.output_slot == 6));

    // 8. Final 100% line & branch closure across AST inspection, rolled While rejections,
    //    is_same_kind_convert, key/counter/round20/randint helpers, and visited diamond Select
    let make_ast_op = |op_kind: AstOpKind, mnemonic: &str| AstOperation {
        results: Vec::new(),
        dialect: DialectKind::Chlo,
        mnemonic: String::from(mnemonic),
        op_kind,
        operands: Vec::new(),
        attributes: BTreeMap::new(),
        regions: Vec::new(),
        successors: Vec::new(),
        signature: AstFunctionType {
            inputs: Vec::new(),
            results: Vec::new(),
        },
        location: None,
        span: TokenSpan::default(),
    };
    let ast_mod = AstModule {
        top_level_operations: vec![
            make_ast_op(AstOpKind::HardwareOp(TpuOpCode::ErfInv), "erf_inv"),
            make_ast_op(AstOpKind::HardwareOp(TpuOpCode::ErfInv), "erfinv"),
            make_ast_op(AstOpKind::ChloDecomposable(String::from("erfc")), "erfc"),
        ],
        ..AstModule::default()
    };
    let ast_rep = PrngBitwiseFusionPass::inspect_ast_module(&ast_mod);
    assert!(ast_rep.contains(PrngAstAnalysis::ERF_INV_EPILOGUE));

    // `is_same_kind_convert` with `output_shape: None`, `S32 -> F32`, and `F32 -> S32`
    let conv_no_out = mk_test_bundle(TpuOpCode::Convert, vec![0], 1, None);
    assert!(is_same_kind_convert(&conv_no_out));
    let mut conv_int_to_f32 = mk_test_bundle(
        TpuOpCode::Convert,
        vec![0],
        1,
        Some(mk_test_shape(ElementType::F32, &[4])),
    );
    conv_int_to_f32.attrs.input_shapes = vec![mk_test_shape(ElementType::S32, &[4])];
    assert!(!is_same_kind_convert(&conv_int_to_f32));
    let mut conv_f32_to_int = mk_test_bundle(
        TpuOpCode::Convert,
        vec![0],
        1,
        Some(mk_test_shape(ElementType::S32, &[4])),
    );
    conv_f32_to_int.attrs.input_shapes = vec![mk_test_shape(ElementType::F32, &[4])];
    assert!(!is_same_kind_convert(&conv_f32_to_int));

    // `resolve_key_source`, `match_prng_key_from_seed`, `recognize_iota_planar_counters`
    let mut key_bundles = vec![
        mk_u32_const(32, 1),
        mk_test_bundle(TpuOpCode::Iota, Vec::new(), 2, None),
        mk_sl(vec![100], 10, 0, 1),
        mk_sl(vec![100], 11, 1, 3), // slice_limits != [2]
        mk_sl(vec![101], 12, 1, 2), // src0 != src1
        mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![200, 1], 20, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![200, 1], 21, None), // lo_b != And
        mk_test_bundle(TpuOpCode::Concatenate, vec![20, 21], 22, None),
        mk_test_bundle(TpuOpCode::And, vec![200], 23, None), // 1-op And
        mk_test_bundle(TpuOpCode::Concatenate, vec![20, 23], 24, None),
        mk_sl(vec![2], 30, 0, 2),
        mk_sl(vec![2], 31, 2, 5), // slice_limits != [m * 2]
    ];
    let key_def = build_slot_def_map(&key_bundles);
    assert_eq!(
        resolve_key_source(&key_bundles, &key_def, 10, 11).0,
        PrngKeyInputMode::SplitKeyWords
    );
    assert_eq!(
        resolve_key_source(&key_bundles, &key_def, 10, 12).0,
        PrngKeyInputMode::SplitKeyWords
    );
    assert_eq!(match_prng_key_from_seed(&key_bundles, &key_def, 22), None);
    assert_eq!(match_prng_key_from_seed(&key_bundles, &key_def, 24), None);
    assert_eq!(
        recognize_iota_planar_counters(&key_bundles, &key_def, 30, 31),
        None
    );

    // `match_unrolled_round20_outputs`: non-Add y0 and non-Add y1
    key_bundles.push(mk_test_bundle(TpuOpCode::SubF32, vec![1, 2], 40, None));
    key_bundles.push(mk_test_bundle(TpuOpCode::AddS32, vec![1, 50], 41, None));
    key_bundles.push(mk_test_bundle(TpuOpCode::SubF32, vec![1, 2], 42, None));
    let key_def2 = build_slot_def_map(&key_bundles);
    let mut ks2_map = BTreeMap::new();
    ks2_map.insert(50, (100, 101));
    assert_eq!(
        match_unrolled_round20_outputs(&key_bundles, &key_def2, &ks2_map, 40, 42),
        None
    );
    assert_eq!(
        match_unrolled_round20_outputs(&key_bundles, &key_def2, &ks2_map, 41, 42),
        None
    );

    // `match_dual_stream_mod_reduction`: undef mul_cand / lo_rem_cand (`L1581-1582`, `L1590-1591`)
    let mod_undef = vec![
        mk_u32_const(65_536, 1),
        mk_test_bundle(TpuOpCode::MulF32, vec![1, 1], 2, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![999, 2], 3, None),
        mk_test_bundle(TpuOpCode::Rem, vec![3, 1], 4, None),
    ];
    let mod_def = build_slot_def_map(&mod_undef);
    assert!(match_dual_stream_mod_reduction(&mod_undef, &mod_def, &randint_cores, 4).is_none());

    // `peel_i32_clip` 1-op MinF32 / 1-op MaxF32 & `extract_randint_min_max_slots` diamond Select + `find_randint_epilogues` None min/max
    let clip_and_diamond = vec![
        mk_test_bundle(TpuOpCode::MinF32, vec![900], 10, None),
        mk_test_bundle(TpuOpCode::MaxF32, vec![900], 11, None),
        mk_test_bundle(TpuOpCode::SubF32, vec![901, 902], 12, None),
        mk_test_bundle(TpuOpCode::Select, vec![903, 12, 12], 13, None),
    ];
    let cd_def = build_slot_def_map(&clip_and_diamond);
    assert_eq!(peel_i32_clip(&clip_and_diamond, &cd_def, 10), 10);
    assert_eq!(peel_i32_clip(&clip_and_diamond, &cd_def, 11), 11);
    assert_eq!(
        extract_randint_min_max_slots(&clip_and_diamond, &cd_def, 900, 13),
        None
    );

    // Full `find_randint_epilogues` hitting `extract_randint_min_max_slots -> None` (`L830-833`)
    let mut ri_bad_minmax = vec![
        mk_u32_const(65_536, 1),
        mk_sl(vec![700], 2, 0, 1),
        mk_sl(vec![700], 3, 1, 2),
        mk_test_bundle(TpuOpCode::Rem, vec![701, 950], 4, None),
        mk_test_bundle(TpuOpCode::Rem, vec![702, 950], 5, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![4, 1], 6, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![6, 5], 7, None),
        mk_test_bundle(TpuOpCode::Rem, vec![7, 950], 8, None),
        mk_test_bundle(TpuOpCode::AddS32, vec![8, 960], 9, None),
    ];
    let ri_bm_def = build_slot_def_map(&ri_bad_minmax);
    let mut ri_bm_cores = BTreeMap::new();
    let mut split_p = dummy_core.clone();
    split_p.half_lanes = 2;
    split_p.iota_counters = true;
    let mut hi_c = dummy_core.clone();
    hi_c.key_mode = PrngKeyInputMode::PackedKey2xU32;
    hi_c.key_operands = vec![2];
    let mut lo_c = dummy_core.clone();
    lo_c.key_mode = PrngKeyInputMode::PackedKey2xU32;
    lo_c.key_operands = vec![3];
    ri_bm_cores.insert(700, split_p);
    ri_bm_cores.insert(701, hi_c);
    ri_bm_cores.insert(702, lo_c);
    assert!(
        PrngBitwiseFusionPass::find_randint_epilogues(&ri_bad_minmax, &ri_bm_def, &ri_bm_cores)
            .is_empty()
    );
    let _ = &mut ri_bad_minmax;

    // Rolled `While` rejections: rot0, rot1, trip_count!=5 (with non-Constant in cond), bad parity_xor (`L1174`), bad c0 (`L445`), bad c1 (`L449`)
    let mk_u32_vec_const = |vals: &[u32], out: usize| {
        let mut b = mk_test_bundle(TpuOpCode::Constant, Vec::new(), out, None);
        b.attrs.constant_bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        b
    };
    let mut valid_cond = mk_test_bundle(TpuOpCode::While, Vec::new(), 99, None);
    valid_cond.attrs.while_state_slots = vec![0; 9];
    valid_cond.attrs.sub_computations = vec![vec![
        mk_test_bundle(TpuOpCode::CompareLt, vec![0, 1], 2, None),
        mk_u32_const(5, 1),
    ]];
    let mut bad_cond = valid_cond.clone();
    bad_cond.attrs.sub_computations = vec![vec![mk_test_bundle(
        TpuOpCode::CompareLt,
        vec![0, 1],
        2,
        None,
    )]];

    let base_rolled = vec![
        mk_u32_const(0, 1),                                            // init_iter = 0
        mk_u32_const(THREEFRY2X32_PARITY, 2),                          // parity const
        mk_u32_vec_const(&THREEFRY_ROT_EVEN, 3),                       // rot0
        mk_u32_vec_const(&THREEFRY_ROT_ODD, 4),                        // rot1
        mk_u32_vec_const(&[1, 2, 3, 4], 5),                            // wrong rot
        mk_test_bundle(TpuOpCode::XorBytes, vec![100, 101], 6, None),  // k0 ^ k1
        mk_test_bundle(TpuOpCode::XorBytes, vec![6, 2], 7, None),      // ks2 valid
        mk_test_bundle(TpuOpCode::XorBytes, vec![100, 102], 8, None),  // k0 ^ wrong_k
        mk_test_bundle(TpuOpCode::XorBytes, vec![8, 2], 9, None),      // ks2 wrong k1 (`L1174`)
        mk_test_bundle(TpuOpCode::AddS32, vec![200, 100], 10, None),   // init_x0 valid
        mk_test_bundle(TpuOpCode::AddS32, vec![201, 101], 11, None),   // init_x1 valid
        mk_test_bundle(TpuOpCode::SubF32, vec![200, 100], 12, None),   // bad init_x
        mk_test_bundle(TpuOpCode::XorBytes, vec![101, 102], 13, None), // k1 ^ wrong_k
        mk_test_bundle(TpuOpCode::XorBytes, vec![13, 2], 14, None),    // ks2 wrong k0 (`L1174`)
    ];
    for (r0, r1, ks2, x0, x1, use_bad_cond) in [
        (5, 4, 7, 10, 11, false),  // bad rot0 (`L436`)
        (3, 5, 7, 10, 11, false),  // bad rot1 (`L437`)
        (3, 4, 7, 10, 11, true),   // bad trip_count (`L438`, `L1120`)
        (3, 4, 9, 10, 11, false),  // bad parity_xor k1 (`L439`, `L1174:19`)
        (3, 4, 14, 10, 11, false), // bad parity_xor k0 (`L439`, `L1174:47`)
        (3, 4, 7, 12, 11, false),  // bad c0 (`L443-445`)
        (3, 4, 7, 10, 12, false),  // bad c1 (`L447-449`)
    ] {
        let mut seq = base_rolled.clone();
        let mut w = if use_bad_cond {
            bad_cond.clone()
        } else {
            valid_cond.clone()
        };
        w.operand_slots = vec![1, 90, x0, x1, 101, ks2, 100, r0, r1];
        seq.push(w);
        let r_def = build_slot_def_map(&seq);
        let mut r_cores = BTreeMap::new();
        PrngBitwiseFusionPass::find_rolled_threefry_cores(&seq, &r_def, &mut r_cores);
        assert!(r_cores.is_empty());
    }
}

/// Exercises non-`Concatenate`, mismatched-operand, non-`Slice`, and truncated-CSR consumer lookup guards.
#[test]
fn test_planar_consumer_and_uniform_clamp_csr_guard_branches() {
    let mk_slice = |ops: Vec<usize>, out: usize, start: usize, limit: usize| {
        let mut b = mk_test_bundle(TpuOpCode::Slice, ops, out, None);
        b.attrs.slice_starts = vec![start];
        b.attrs.slice_limits = vec![limit];
        b
    };
    let bundles = vec![
        mk_test_bundle(TpuOpCode::Iota, Vec::new(), 1, None),
        mk_u32_const(0, 2),
        mk_test_bundle(TpuOpCode::Concatenate, vec![1, 2], 3, None),
        mk_slice(vec![3], 4, 0, 2),
        mk_slice(vec![3], 5, 2, 4),
        mk_test_bundle(TpuOpCode::AddS32, vec![6, 7], 8, None),
        mk_test_bundle(TpuOpCode::Concatenate, vec![6, 99], 9, None),
        mk_test_bundle(
            TpuOpCode::Concatenate,
            vec![6, 7],
            10,
            Some(mk_test_shape(ElementType::U32, &[4])),
        ),
        mk_test_bundle(TpuOpCode::AddS32, vec![10, 1], 11, None),
        mk_slice(vec![10, 1], 12, 0, 3),
        mk_slice(vec![10], 13, 0, 3),
    ];
    let def_map = build_slot_def_map(&bundles);
    let mut cores = BTreeMap::new();
    register_planar_consumers(&bundles, &def_map, 20, 21, 4, 5, 6, 7, false, &mut cores);
    assert!(cores.contains_key(&10));
    assert!(cores.contains_key(&13));

    let mut truncated_cores = BTreeMap::new();
    register_planar_consumers(
        bundles.get(..10).unwrap_or(&[]),
        &def_map,
        20,
        21,
        4,
        5,
        6,
        7,
        false,
        &mut truncated_cores,
    );
    assert!(truncated_cores.contains_key(&10));
    assert!(!truncated_cores.contains_key(&13));

    let mut empty_cores = BTreeMap::new();
    register_planar_consumers(&[], &def_map, 20, 21, 4, 5, 6, 7, false, &mut empty_cores);
    assert!(empty_cores.is_empty());

    let base_core = ThreefryCoreMatch {
        key_mode: PrngKeyInputMode::SplitKeyWords,
        key_operands: vec![20, 21],
        c0_slot: 4,
        c1_slot: 5,
        half_lanes: 2,
        output_elems: 4,
        iota_counters: false,
        planar_bundle_idx: 0,
        is_rolled: false,
        stream_mode: ThreefryStreamCombineMode::PlanarConcat,
        is_interleaved_split: false,
    };
    let mut u01_map = BTreeMap::new();
    u01_map.insert(30, (base_core, 9_u32));
    let u_bundles = vec![
        mk_test_bundle(TpuOpCode::SubF32, vec![21, 20], 10, None),
        mk_test_bundle(TpuOpCode::MulF32, vec![30, 10], 11, None),
        mk_test_bundle(TpuOpCode::AddF32, vec![11, 20], 12, None),
        mk_test_bundle(TpuOpCode::MaxF32, vec![12, 20], 13, None),
    ];
    let u_def = build_slot_def_map(&u_bundles);
    let mut uniforms = BTreeMap::new();
    PrngBitwiseFusionPass::extend_scaled_uniform_matches(
        u_bundles.get(..3).unwrap_or(&[]),
        &u_def,
        &u01_map,
        &mut uniforms,
    );
    assert!(uniforms.contains_key(&12));
    assert!(!uniforms.contains_key(&13));
}

/// Exercises all branches of `const_u32_scalar` (`S64`/`U64`), `extract_erfinv_input_slot`, `peel_mul_one_iota`, `recognize_iota_partitionable_counters`,
///
/// `XorBytes` / `dim=1` `Concatenate` consumers, and `match_two_way_split_parent` `stream_mode` checks.
#[test]
#[allow(clippy::too_many_lines)]
fn test_partitionable_xor_counters_inlined_erfinv_and_split_branches() {
    let mut c64_one = mk_test_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        1,
        Some(mk_test_shape(ElementType::U64, &[2])),
    );
    c64_one.attrs.constant_bytes = [1_u64.to_le_bytes(), 1_u64.to_le_bytes()].concat();
    let mut c64_32 = mk_test_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        2,
        Some(mk_test_shape(ElementType::S64, &[])),
    );
    c64_32.attrs.constant_bytes = 32_i64.to_le_bytes().to_vec();
    let mut c64_mixed = mk_test_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        3,
        Some(mk_test_shape(ElementType::U64, &[2])),
    );
    c64_mixed.attrs.constant_bytes = [1_u64.to_le_bytes(), 2_u64.to_le_bytes()].concat();
    let mut c64_big = mk_test_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        4,
        Some(mk_test_shape(ElementType::U64, &[])),
    );
    c64_big.attrs.constant_bytes = u64::MAX.to_le_bytes().to_vec();
    let mut c64_short = mk_test_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        5,
        Some(mk_test_shape(ElementType::U64, &[])),
    );
    c64_short.attrs.constant_bytes = vec![1, 2, 3];

    let iota_a = mk_test_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        6,
        Some(mk_test_shape(ElementType::U64, &[4])),
    );
    let iota_b = mk_test_bundle(TpuOpCode::Iota, Vec::new(), 7, None);
    let mul_1_left = mk_test_bundle(TpuOpCode::MulF32, vec![1, 6], 8, None);
    let mul_1_right = mk_test_bundle(TpuOpCode::MulF32, vec![6, 1], 9, None);
    let mul_non1 = mk_test_bundle(TpuOpCode::MulF32, vec![2, 6], 10, None);
    let shr_ok = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![8, 2], 11, None);
    let shr_bad_sh = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![8, 1], 12, None);
    let shr_1op = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![8], 13, None);
    let shr_other_iota = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![7, 2], 14, None);
    let shr_non_iota = mk_test_bundle(TpuOpCode::ShiftRightLogical, vec![10, 2], 15, None);

    let nan_c = mk_u32_const(0x7FC0_0000, 20);
    let inf_c = mk_u32_const(0x7F80_0000, 21);
    let one_f = mk_u32_const(F32_ONE_BITS, 22);
    let mul_inf_rhs = mk_test_bundle(TpuOpCode::MulF32, vec![50, 21], 23, None);
    let mul_inf_lhs = mk_test_bundle(TpuOpCode::MulF32, vec![21, 50], 24, None);
    let mul_no_inf = mk_test_bundle(TpuOpCode::MulF32, vec![50, 22], 25, None);
    let mul_1op = mk_test_bundle(TpuOpCode::MulF32, vec![50], 26, None);
    let sel_inner_rhs = mk_test_bundle(TpuOpCode::Select, vec![51, 23, 52], 27, None);
    let sel_inner_lhs = mk_test_bundle(TpuOpCode::Select, vec![51, 24, 52], 28, None);
    let sel_inner_noinf = mk_test_bundle(TpuOpCode::Select, vec![51, 25, 52], 29, None);
    let sel_inner_1opmul = mk_test_bundle(TpuOpCode::Select, vec![51, 26, 52], 30, None);
    let sel_inner_nonmul = mk_test_bundle(TpuOpCode::Select, vec![51, 6, 52], 31, None);
    let sel_inner_missing = mk_test_bundle(TpuOpCode::Select, vec![51, 99, 52], 32, None);
    let sel_inner_2op = mk_test_bundle(TpuOpCode::Select, vec![51, 23], 33, None);
    let sel_outer_rhs = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 27], 34, None);
    let sel_outer_lhs = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 28], 35, None);
    let sel_outer_noinf = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 29], 36, None);
    let sel_outer_1opmul = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 30], 37, None);
    let sel_outer_nonmul = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 31], 38, None);
    let sel_outer_missmul = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 32], 39, None);
    let sel_outer_2op_in = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 33], 40, None);
    let sel_outer_nonsel_in = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 6], 41, None);
    let sel_outer_miss_in = mk_test_bundle(TpuOpCode::Select, vec![51, 20, 99], 42, None);
    let sel_outer_not_nan = mk_test_bundle(TpuOpCode::Select, vec![51, 22, 27], 43, None);
    let sel_outer_2op = mk_test_bundle(TpuOpCode::Select, vec![51, 20], 44, None);
    let erfinv_empty = mk_test_bundle(TpuOpCode::ErfInv, Vec::new(), 45, None);
    let erfinv_ok = mk_test_bundle(TpuOpCode::ErfInv, vec![50], 46, None);

    // Consumers of `(y0=60, y1=61)`: `XorBytes([60,61])`, `XorBytes([61,60])` (via `y0` direct),
    // `BroadcastInDim(60)->62`, `BroadcastInDim(61)->63`, `Concatenate([62,63], dim=1)->64`,
    // `Concatenate([62,50], dim=1)->65` (mismatch y1), `Concatenate([62], dim=1)->66` (1-op)
    let bcast_y0 = mk_test_bundle(TpuOpCode::BroadcastInDim, vec![60], 62, None);
    let bcast_y1 = mk_test_bundle(TpuOpCode::BroadcastInDim, vec![61], 63, None);
    let mut cat_split = mk_test_bundle(
        TpuOpCode::Concatenate,
        vec![62, 63],
        64,
        Some(mk_test_shape(ElementType::U32, &[4, 2])),
    );
    cat_split.attrs.concat_dim = 1;
    let mut cat_split_no_shape = mk_test_bundle(TpuOpCode::Concatenate, vec![62, 63], 65, None);
    cat_split_no_shape.attrs.concat_dim = 1;
    let mut cat_split_bady1 = mk_test_bundle(TpuOpCode::Concatenate, vec![62, 50], 66, None);
    cat_split_bady1.attrs.concat_dim = 1;
    let mut cat_split_1op = mk_test_bundle(TpuOpCode::Concatenate, vec![62], 67, None);
    cat_split_1op.attrs.concat_dim = 1;
    let xor_01 = mk_test_bundle(
        TpuOpCode::XorBytes,
        vec![60, 61],
        68,
        Some(mk_test_shape(ElementType::U32, &[4])),
    );
    let xor_10 = mk_test_bundle(TpuOpCode::XorBytes, vec![61, 60], 69, None);
    let xor_bad = mk_test_bundle(TpuOpCode::XorBytes, vec![60, 50], 70, None);

    let mut bundles = vec![
        c64_one,
        c64_32,
        c64_mixed,
        c64_big,
        c64_short,
        iota_a,
        iota_b,
        mul_1_left,
        mul_1_right,
        mul_non1,
        shr_ok,
        shr_bad_sh,
        shr_1op,
        shr_other_iota,
        shr_non_iota,
        nan_c,
        inf_c,
        one_f,
        mul_inf_rhs,
        mul_inf_lhs,
        mul_no_inf,
        mul_1op,
        sel_inner_rhs,
        sel_inner_lhs,
        sel_inner_noinf,
        sel_inner_1opmul,
        sel_inner_nonmul,
        sel_inner_missing,
        sel_inner_2op,
        sel_outer_rhs,
        sel_outer_lhs,
        sel_outer_noinf,
        sel_outer_1opmul,
        sel_outer_nonmul,
        sel_outer_missmul,
        sel_outer_2op_in,
        sel_outer_nonsel_in,
        sel_outer_miss_in,
        sel_outer_not_nan,
        sel_outer_2op,
        erfinv_empty,
        erfinv_ok,
        bcast_y0,
        bcast_y1,
        cat_split,
        cat_split_no_shape,
        cat_split_bady1,
        cat_split_1op,
        xor_01,
        xor_10,
        xor_bad,
    ];
    let def_map = build_slot_def_map(&bundles);

    assert_eq!(const_u32_scalar(&bundles, &def_map, 1), Some(1));
    assert_eq!(const_u32_scalar(&bundles, &def_map, 2), Some(32));
    assert_eq!(const_u32_scalar(&bundles, &def_map, 3), None);
    assert_eq!(const_u32_scalar(&bundles, &def_map, 4), None);
    assert_eq!(const_u32_scalar(&bundles, &def_map, 5), None);
    assert_eq!(const_u32_scalar(&bundles, &def_map, 6), None);
    assert_eq!(const_u32_scalar(&bundles, &def_map, 999), None);

    assert_eq!(peel_mul_one_iota(&bundles, &def_map, 8), Some((6, 4)));
    assert_eq!(peel_mul_one_iota(&bundles, &def_map, 9), Some((6, 4)));
    assert_eq!(peel_mul_one_iota(&bundles, &def_map, 7), Some((7, 1)));
    assert_eq!(peel_mul_one_iota(&bundles, &def_map, 10), None);
    assert_eq!(peel_mul_one_iota(&bundles, &def_map, 999), None);

    assert_eq!(
        recognize_iota_partitionable_counters(&bundles, &def_map, 11, 9),
        Some(4)
    );
    assert_eq!(
        recognize_iota_partitionable_counters(&bundles, &def_map, 12, 9),
        None
    );
    assert_eq!(
        recognize_iota_partitionable_counters(&bundles, &def_map, 13, 9),
        None
    );
    assert_eq!(
        recognize_iota_partitionable_counters(&bundles, &def_map, 14, 9),
        None
    );
    assert_eq!(
        recognize_iota_partitionable_counters(&bundles, &def_map, 15, 9),
        None
    );
    assert_eq!(
        recognize_iota_partitionable_counters(&bundles, &def_map, 6, 9),
        None
    );
    assert_eq!(
        recognize_iota_partitionable_counters(&bundles, &def_map, 999, 9),
        None
    );
    assert_eq!(
        recognize_iota_partitionable_counters(&bundles, &def_map, 11, 10),
        None
    );

    for (slot, expected) in [
        (34, Some(50)),
        (35, Some(50)),
        (36, None),
        (37, None),
        (38, None),
        (39, None),
        (40, None),
        (41, None),
        (42, None),
        (43, None),
        (44, None),
        (45, None),
        (46, Some(50)),
        (6, None),
    ] {
        let b = def_bundle(&bundles, &def_map, slot);
        assert!(b.is_some());
        if let Some(eb) = b {
            assert_eq!(extract_erfinv_input_slot(&bundles, &def_map, eb), expected);
        }
    }

    let mut cores_iota = BTreeMap::new();
    register_planar_consumers(
        &bundles,
        &def_map,
        80,
        81,
        11,
        9,
        60,
        61,
        false,
        &mut cores_iota,
    );
    assert!(cores_iota.contains_key(&64));
    assert!(cores_iota.contains_key(&65));
    assert!(cores_iota.contains_key(&68));
    assert!(cores_iota.contains_key(&69));
    assert!(!cores_iota.contains_key(&66));
    assert!(!cores_iota.contains_key(&67));
    assert!(!cores_iota.contains_key(&70));

    let mut cores_explicit = BTreeMap::new();
    register_planar_consumers(
        &bundles,
        &def_map,
        80,
        81,
        90,
        91,
        60,
        61,
        false,
        &mut cores_explicit,
    );
    assert!(cores_explicit.contains_key(&64));
    assert!(cores_explicit.contains_key(&68));

    let mut claimed = BTreeSet::new();
    let mut rep = PrngFusionReport::default();
    PrngBitwiseFusionPass::rewrite_remaining_raw_and_split_cores(
        &mut bundles,
        &cores_iota,
        &mut claimed,
        &mut rep,
    );
    assert!(rep.key_splits_fused >= 1);
    let mut claimed_exp = BTreeSet::new();
    PrngBitwiseFusionPass::rewrite_remaining_raw_and_split_cores(
        &mut bundles,
        &cores_explicit,
        &mut claimed_exp,
        &mut rep,
    );

    // `match_two_way_split_parent` stream_mode mismatch checks
    let mut sl0 = mk_test_bundle(TpuOpCode::Slice, vec![100], 101, None);
    sl0.attrs.slice_starts = vec![0, 0];
    let mut sl1 = mk_test_bundle(TpuOpCode::Slice, vec![100], 102, None);
    sl1.attrs.slice_starts = vec![1, 0];
    let sm_bundles = vec![sl0, sl1];
    let sm_def = build_slot_def_map(&sm_bundles);
    let parent_core = ThreefryCoreMatch {
        key_mode: PrngKeyInputMode::ScalarSeed,
        key_operands: vec![99],
        c0_slot: 0,
        c1_slot: 0,
        half_lanes: 2,
        output_elems: 4,
        iota_counters: true,
        planar_bundle_idx: 0,
        is_rolled: false,
        stream_mode: ThreefryStreamCombineMode::PartitionableXor,
        is_interleaved_split: true,
    };
    let mut sm_cores = BTreeMap::new();
    sm_cores.insert(100, parent_core.clone());
    let hi_px = ThreefryCoreMatch {
        key_mode: PrngKeyInputMode::PackedKey2xU32,
        key_operands: vec![101],
        ..parent_core
    };
    let lo_px = ThreefryCoreMatch {
        key_mode: PrngKeyInputMode::PackedKey2xU32,
        key_operands: vec![102],
        ..parent_core
    };
    let mut hi_planar = hi_px.clone();
    hi_planar.stream_mode = ThreefryStreamCombineMode::PlanarConcat;
    let mut lo_planar = lo_px.clone();
    lo_planar.stream_mode = ThreefryStreamCombineMode::PlanarConcat;
    assert!(match_two_way_split_parent(&sm_bundles, &sm_def, &sm_cores, &hi_px, &lo_px).is_some());
    assert!(
        match_two_way_split_parent(&sm_bundles, &sm_def, &sm_cores, &hi_planar, &lo_px).is_none()
    );
    assert!(
        match_two_way_split_parent(&sm_bundles, &sm_def, &sm_cores, &hi_px, &lo_planar).is_none()
    );

    // Cover remaining defensive guard branches in `const_u32_scalar`,
    // `extract_erfinv_input_slot`, `peel_mul_one_iota`,
    // `recognize_iota_partitionable_counters`, and `register_planar_consumers`.
    let mut nan_const = mk_test_bundle(TpuOpCode::Constant, Vec::new(), 1, None);
    nan_const.attrs.constant_bytes = f32::NAN.to_le_bytes().to_vec();
    let empty_const = mk_test_bundle(TpuOpCode::Constant, Vec::new(), 0, None);
    let non_sel_inner = mk_test_bundle(TpuOpCode::Clamp, vec![0, 0, 0], 2, None);
    let outer_bad_inner = mk_test_bundle(TpuOpCode::Select, vec![0, 1, 2], 3, None);
    let non_mul = mk_test_bundle(TpuOpCode::AddF32, vec![0, 0], 4, None);
    let sel_bad_mul = mk_test_bundle(TpuOpCode::Select, vec![0, 4, 0], 5, None);
    let outer_bad_mul = mk_test_bundle(TpuOpCode::Select, vec![0, 1, 5], 6, None);
    let unary_mul = mk_test_bundle(TpuOpCode::MulF32, vec![0], 7, None);
    let iota_b = mk_test_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        8,
        Some(mk_test_shape(ElementType::U64, &[4])),
    );
    let non_shr_b = mk_test_bundle(TpuOpCode::AddS32, vec![8, 0], 9, None);
    let y0_b = mk_test_bundle(TpuOpCode::Identity, vec![8], 10, None);
    let y1_b = mk_test_bundle(TpuOpCode::Identity, vec![8], 11, None);
    let mut rev_cat_dim1 = mk_test_bundle(
        TpuOpCode::Concatenate,
        vec![11, 10],
        12,
        Some(mk_test_shape(ElementType::U32, &[4, 2])),
    );
    rev_cat_dim1.attrs.concat_dim = 1;
    let guard_bs = vec![
        empty_const,
        nan_const,
        non_sel_inner,
        outer_bad_inner.clone(),
        non_mul,
        sel_bad_mul,
        outer_bad_mul.clone(),
        unary_mul,
        iota_b,
        non_shr_b,
        y0_b,
        y1_b,
        rev_cat_dim1,
    ];
    let guard_def = build_slot_def_map(&guard_bs);
    assert_eq!(const_u32_scalar(&guard_bs, &guard_def, 0), None);
    assert_eq!(
        extract_erfinv_input_slot(&guard_bs, &guard_def, &outer_bad_inner),
        None
    );
    assert_eq!(
        extract_erfinv_input_slot(&guard_bs, &guard_def, &outer_bad_mul),
        None
    );
    assert_eq!(peel_mul_one_iota(&guard_bs, &guard_def, 7), None);
    assert_eq!(
        recognize_iota_partitionable_counters(&guard_bs, &guard_def, 9, 8),
        None
    );
    let mut rev_cores = BTreeMap::new();
    register_planar_consumers(
        &guard_bs,
        &guard_def,
        0,
        0,
        8,
        8,
        10,
        11,
        false,
        &mut rev_cores,
    );
    assert!(rev_cores.is_empty());
}
