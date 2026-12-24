//! Unit tests for DAG stride resolution, `OutputDotEpilogue`, and bypassed bundle pruning.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_dag_fusion_edge_cases_strides_dot_epilogue_and_pruning() {
    let f23 = mk_shape(ElementType::F32, &[2, 3]);
    let f2 = mk_shape(ElementType::F32, &[2]);
    let f3 = mk_shape(ElementType::F32, &[3]);
    let f1 = mk_shape(ElementType::F32, &[1]);
    let s23 = mk_shape(ElementType::S32, &[2, 3]);
    let p23 = mk_shape(ElementType::Pred, &[2, 3]);

    // 0. < 2 bundles returns 0
    let mut single = vec![mk_bundle(
        TpuOpCode::NegF32,
        vec![0],
        1,
        vec![f23.clone()],
        Some(f23.clone()),
    )];
    assert_eq!(fuse_elementwise_dags_in_bundles(&mut single, &[1]), 0);

    // 1. Direct helper coverage: `extract_uniform_f32_const_bits`, `operands_shapes_known_and_compatible`,
    //    `can_absorb_producer_bundle`, `resolve_wrapper_stride`, `collect_all_read_slots`, `prune_transitive_bypassed_bundles`.
    let known = BTreeMap::new();
    let mut c_s32 = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        1,
        Vec::new(),
        Some(s23.clone()),
    );
    c_s32.attrs.constant_bytes = vec![0; 4];
    assert_eq!(extract_uniform_f32_const_bits(&c_s32, &known), None);
    let mut c_3b = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        1,
        Vec::new(),
        Some(f1.clone()),
    );
    c_3b.attrs.constant_bytes = vec![1, 2, 3];
    assert_eq!(extract_uniform_f32_const_bits(&c_3b, &known), None);
    let mut c_5b = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        1,
        Vec::new(),
        Some(f1.clone()),
    );
    c_5b.attrs.constant_bytes = vec![1, 2, 3, 4, 5];
    assert_eq!(extract_uniform_f32_const_bits(&c_5b, &known), None);
    let mut c_non_unif = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        1,
        Vec::new(),
        Some(f2.clone()),
    );
    c_non_unif.attrs.constant_bytes = [1.0_f32.to_le_bytes(), 2.0_f32.to_le_bytes()].concat();
    assert_eq!(extract_uniform_f32_const_bits(&c_non_unif, &known), None);

    // `operands_shapes_known_and_compatible` rejections
    assert!(!operands_shapes_known_and_compatible(
        &mk_bundle(
            TpuOpCode::AddF32,
            vec![1],
            2,
            vec![f23.clone()],
            Some(f23.clone())
        ),
        6
    ));
    assert!(!operands_shapes_known_and_compatible(
        &mk_bundle(
            TpuOpCode::AddF32,
            vec![1, 2],
            3,
            vec![f23.clone()],
            Some(f23.clone())
        ),
        6
    ));
    assert!(!operands_shapes_known_and_compatible(
        &mk_bundle(
            TpuOpCode::AddF32,
            vec![1, 2],
            3,
            vec![f2.clone(), f23.clone()],
            Some(f23.clone())
        ),
        6
    ));
    assert!(!operands_shapes_known_and_compatible(
        &mk_bundle(
            TpuOpCode::Select,
            vec![1, 2, 3],
            4,
            vec![f23.clone(), f23.clone(), f23.clone()],
            Some(f23.clone())
        ),
        6
    ));
    assert!(!operands_shapes_known_and_compatible(
        &mk_bundle(
            TpuOpCode::AddF32,
            vec![1, 2],
            3,
            vec![s23.clone(), f23.clone()],
            Some(f23.clone())
        ),
        6
    ));

    // `can_absorb_producer_bundle` rejections
    let mut p_red = mk_bundle(
        TpuOpCode::AddF32,
        vec![1, 2],
        3,
        vec![f23.clone(), f23.clone()],
        Some(f23.clone()),
    );
    p_red.attrs.reduce_dims = vec![0];
    assert!(!can_absorb_producer_bundle(&p_red, &f23, 6));
    let mut p_sub = mk_bundle(
        TpuOpCode::AddF32,
        vec![1, 2],
        3,
        vec![f23.clone(), f23.clone()],
        Some(f23.clone()),
    );
    p_sub.attrs.sub_computations = vec![Vec::new()];
    assert!(!can_absorb_producer_bundle(&p_sub, &f23, 6));
    let mut p_ext = mk_bundle(
        TpuOpCode::AddF32,
        vec![1, 2],
        3,
        vec![f23.clone(), f23.clone()],
        Some(f23.clone()),
    );
    p_ext.attrs.extra_output_shapes = vec![f23.clone()];
    assert!(!can_absorb_producer_bundle(&p_ext, &f23, 6));
    assert!(!can_absorb_producer_bundle(
        &mk_bundle(TpuOpCode::AddF32, vec![1, 2], 3, Vec::new(), None),
        &f23,
        6
    ));
    assert!(!can_absorb_producer_bundle(
        &mk_bundle(
            TpuOpCode::Reshape,
            Vec::new(),
            3,
            vec![f23.clone()],
            Some(f23.clone())
        ),
        &f23,
        6
    ));
    assert!(!can_absorb_producer_bundle(
        &mk_bundle(
            TpuOpCode::AddF32,
            vec![1, 2],
            3,
            vec![f23.clone(), f23.clone()],
            Some(s23.clone())
        ),
        &f23,
        6
    ));
    assert!(!can_absorb_producer_bundle(
        &mk_bundle(
            TpuOpCode::CompareEq,
            vec![1, 2],
            3,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone())
        ),
        &f23,
        6
    ));
    assert!(!can_absorb_producer_bundle(
        &mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            3,
            Vec::new(),
            Some(f23.clone())
        ),
        &f23,
        6
    ));

    // `resolve_wrapper_stride` all branches
    let mk_bcast = |in_s: Vec<Shape>, dims: Vec<usize>| {
        let mut b = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![1],
            2,
            in_s,
            Some(f23.clone()),
        );
        b.attrs.broadcast_dims = dims;
        b
    };
    assert_eq!(
        resolve_wrapper_stride(&mk_bcast(Vec::new(), vec![0]), &f23, 6),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(&mk_bcast(vec![s23.clone()], vec![0, 1]), &f23, 6),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(
            &mk_bcast(vec![mk_shape(ElementType::F32, &[0])], vec![0]),
            &f23,
            6
        ),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(
            &mk_bundle(
                TpuOpCode::Reshape,
                vec![1],
                2,
                vec![f2.clone()],
                Some(f23.clone())
            ),
            &f23,
            6
        ),
        None
    );
    assert!(resolve_wrapper_stride(&mk_bcast(vec![f1.clone()], Vec::new()), &f23, 6).is_some());
    assert!(resolve_wrapper_stride(&mk_bcast(vec![f23.clone()], vec![0, 1]), &f23, 6).is_some());
    assert_eq!(
        resolve_wrapper_stride(&mk_bcast(vec![f23.clone()], vec![1, 0]), &f23, 6),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(
            &mk_bcast(vec![f2.clone()], vec![0]),
            &mk_shape(ElementType::F32, &[2, 2, 2]),
            8
        ),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(&mk_bcast(vec![f2.clone()], vec![0]), &f23, 0),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(&mk_bcast(vec![f2.clone()], vec![0]), &f23, 99),
        None
    );
    // Row & col broadcasts (1D and 2D `[R, 1]` / `[1, C]`, plus mismatches)
    assert!(resolve_wrapper_stride(&mk_bcast(vec![f2.clone()], vec![0]), &f23, 6).is_some());
    assert_eq!(
        resolve_wrapper_stride(&mk_bcast(vec![f3], vec![0]), &f23, 6),
        None
    );
    assert!(
        resolve_wrapper_stride(
            &mk_bcast(vec![mk_shape(ElementType::F32, &[2, 1])], vec![0, 1]),
            &f23,
            6
        )
        .is_some()
    );
    assert_eq!(
        resolve_wrapper_stride(
            &mk_bcast(vec![mk_shape(ElementType::F32, &[2, 1])], vec![1, 0]),
            &f23,
            6
        ),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(
            &mk_bcast(vec![mk_shape(ElementType::F32, &[4, 1])], vec![0, 1]),
            &f23,
            6
        ),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(
            &mk_bcast(vec![mk_shape(ElementType::F32, &[2, 2])], vec![0, 1]),
            &f23,
            6
        ),
        None
    );
    assert!(
        resolve_wrapper_stride(
            &mk_bcast(vec![mk_shape(ElementType::F32, &[1, 3])], vec![0, 1]),
            &f23,
            6
        )
        .is_some()
    );
    assert_eq!(
        resolve_wrapper_stride(
            &mk_bcast(vec![mk_shape(ElementType::F32, &[1, 2])], vec![0, 1]),
            &f23,
            6
        ),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(&mk_bcast(vec![f2.clone()], vec![1]), &f23, 6),
        None
    );
    assert_eq!(
        resolve_wrapper_stride(
            &mk_bcast(vec![mk_shape(ElementType::F32, &[1, 3])], vec![1, 0]),
            &f23,
            6
        ),
        None
    );

    // 2. End-to-end bundle sequence exercising:
    //    - root rejections (`reduce_dims`, `sub_computations`, `output_shape: None`, `S32`, `root_elems == 0`)
    //    - `InputReduction` (`ReduceSumF32` -> chained wrappers `Identity -> Reshape` -> `AddF32(scalar [1])` -> internal `Reshape` -> `NegF32`)
    //    - `prod_idx >= m_idx` out-of-order rejection & multi-user rejection
    //    - `DotGeneralF32` epilogue rejections (`dot_idx >= root_idx`, already has `fused_dag`, 3 operands, bad shape, 2 consumers, `others_ready == false`)
    //    - `DotGeneralF32` epilogue success where extra input IS defined by an earlier bundle (`def_i < dot_idx`)!
    let mut seq = Vec::new();
    // Rejected roots
    let mut r_red = mk_bundle(
        TpuOpCode::NegF32,
        vec![0],
        500,
        vec![f23.clone()],
        Some(f23.clone()),
    );
    r_red.attrs.reduce_dims = vec![0];
    seq.push(r_red);
    let mut r_sub = mk_bundle(
        TpuOpCode::NegF32,
        vec![0],
        501,
        vec![f23.clone()],
        Some(f23.clone()),
    );
    r_sub.attrs.sub_computations = vec![Vec::new()];
    seq.push(r_sub);
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![0],
        502,
        vec![f23.clone()],
        None,
    ));
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![0],
        503,
        vec![s23.clone()],
        Some(s23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![0],
        504,
        vec![mk_shape(ElementType::F32, &[0])],
        Some(mk_shape(ElementType::F32, &[0])),
    ));

    // InputReduction + chained external wrappers + direct scalar [1] input + internal wrapper + out-of-order operand
    seq.push(mk_bundle(
        TpuOpCode::ReduceSumF32,
        vec![1],
        10,
        vec![mk_shape(ElementType::F32, &[2, 3, 4])],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::Identity,
        vec![10],
        11,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::Reshape,
        vec![11],
        12,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    // Direct runtime scalar `[1]` (not in `const_f32_bits`) + out-of-order slot `15` (defined AFTER slot 13!)
    seq.push(mk_bundle(
        TpuOpCode::AddF32,
        vec![12, 2],
        13,
        vec![f23.clone(), f1],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::Reshape,
        vec![13],
        14,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::AddF32,
        vec![14, 16],
        15,
        vec![f23.clone(), f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![1],
        16,
        vec![f23.clone()],
        Some(f23.clone()),
    ));

    // Dot epilogue cases:
    // Case A: extra bias bundle defined BEFORE dot -> `def_i < dot_idx` is TRUE!
    seq.push(mk_bundle(
        TpuOpCode::Abs,
        vec![1],
        20,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![3, 4],
        21,
        vec![mk_shape(ElementType::F32, &[2, 2]), f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::AddF32,
        vec![21, 20],
        22,
        vec![f23.clone(), f23.clone()],
        Some(f23.clone()),
    ));

    // Case B: extra bias bundle defined AFTER dot -> `def_i < dot_idx` is FALSE!
    seq.push(mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![3, 4],
        30,
        vec![mk_shape(ElementType::F32, &[2, 2]), f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::Abs,
        vec![1],
        31,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::AddF32,
        vec![30, 31],
        32,
        vec![f23.clone(), f23.clone()],
        Some(f23.clone()),
    ));

    // Case C: dot with 2 consumers (`!sole_consumer`), dot with 3 operands, dot with `fused_dag` already set,
    // dot with bad output_shape, and dot placed AFTER consumer (`dot_idx >= root_idx`)
    seq.push(mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![3, 4],
        40,
        vec![mk_shape(ElementType::F32, &[2, 2]), f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![40],
        41,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::ExpF32,
        vec![40],
        42,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    let mut dot_3op = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![3, 4, 5],
        43,
        vec![f23.clone(), f23.clone(), f23.clone()],
        Some(f23.clone()),
    );
    seq.push(dot_3op.clone());
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![43],
        44,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    dot_3op.operand_slots = vec![3, 4];
    dot_3op.output_slot = 45;
    dot_3op.attrs.fused_dag = Some(FusedElementwiseDag {
        kind: FusionKind::OutputDotEpilogue,
        region_id: FusionRegionId(99),
        output_elems: 6,
        num_local_regs: 1,
        output_reg: 0,
        external_strides: Vec::new(),
        ops: Vec::new(),
    });
    seq.push(dot_3op);
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![45],
        46,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![3, 4],
        47,
        vec![f23.clone(), f23.clone()],
        Some(s23),
    ));
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![47],
        48,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![3, 4],
        49,
        vec![f23.clone(), f23.clone()],
        Some(f2),
    ));
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![49],
        50,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![3, 4],
        53,
        vec![f23.clone(), f23.clone()],
        None,
    ));
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![53],
        54,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    // Consumer BEFORE dot (`dot_idx >= root_idx`)
    seq.push(mk_bundle(
        TpuOpCode::NegF32,
        vec![52],
        51,
        vec![f23.clone()],
        Some(f23.clone()),
    ));
    seq.push(mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![3, 4],
        52,
        vec![f23.clone(), f23.clone()],
        Some(f23.clone()),
    ));

    let fused = fuse_elementwise_dags_in_bundles(
        &mut seq,
        &[15, 16, 22, 32, 41, 42, 44, 46, 48, 50, 51, 52, 54],
    );
    assert!(fused >= 2);
    assert!(seq.iter().any(|b| {
        b.output_slot == 15
            && b.attrs.fused_dag.as_ref().map(|d| d.kind) == Some(FusionKind::InputReduction)
    }));
    assert!(seq.iter().any(|b| {
        b.output_slot == 22
            && b.opcode == TpuOpCode::DotGeneralF32
            && b.attrs.fused_dag.as_ref().map(|d| d.kind) == Some(FusionKind::OutputDotEpilogue)
    }));

    // 3. `MAX_DAG_MICRO_OPS` cap (62 chained unary ops) & `CompareEq` absorbed into `Select`
    let mut long_chain = Vec::new();
    long_chain.push(mk_bundle(
        TpuOpCode::CompareEq,
        vec![0, 1],
        100,
        vec![f23.clone(), f23.clone()],
        Some(p23.clone()),
    ));
    long_chain.push(mk_bundle(
        TpuOpCode::Select,
        vec![100, 0, 1],
        101,
        vec![p23, f23.clone(), f23.clone()],
        Some(f23.clone()),
    ));
    for step in 0..62_usize {
        long_chain.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![101 + step],
            102 + step,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
    }
    let long_fused = fuse_elementwise_dags_in_bundles(&mut long_chain, &[163]);
    assert!(long_fused >= 2);

    // 4. `collect_all_read_slots` (control flow attrs) & `prune_transitive_bypassed_bundles` edge cases
    let mut cf_b = mk_bundle(TpuOpCode::While, vec![1], 2, Vec::new(), None);
    cf_b.attrs.while_cond_slot = Some(3);
    cf_b.attrs.while_body_slots = vec![4];
    cf_b.attrs.branch_output_slots = vec![vec![5]];
    cf_b.attrs.sub_computations = vec![vec![mk_bundle(
        TpuOpCode::NegF32,
        vec![6],
        7,
        Vec::new(),
        None,
    )]];
    let mut reads = BTreeSet::new();
    collect_all_read_slots(&cf_b, &mut reads);
    assert!(reads.contains(&3) && reads.contains(&4) && reads.contains(&5) && reads.contains(&6));

    let mut prune_vec = vec![cf_b];
    let mut seeds = BTreeSet::new();
    seeds.insert(2);
    seeds.insert(8);
    seeds.insert(9);
    // Empty output_slots & len <= 1 early return
    prune_transitive_bypassed_bundles(&mut prune_vec, &[], &seeds);
    prune_transitive_bypassed_bundles(&mut prune_vec, &[99], &seeds);
    assert_eq!(prune_vec.len(), 1);
    // Side-effecting bundle + extra_output_shapes bundle + droppable bundle draining down to 1
    let mut extra_b = mk_bundle(TpuOpCode::NegF32, vec![1], 8, Vec::new(), None);
    extra_b.attrs.extra_output_shapes = vec![f23.clone()];
    let drop_b = mk_bundle(TpuOpCode::NegF32, vec![1], 9, Vec::new(), Some(f23));
    let mut two_droppable = vec![
        mk_bundle(TpuOpCode::NegF32, vec![1], 8, Vec::new(), None),
        drop_b.clone(),
    ];
    prune_transitive_bypassed_bundles(&mut two_droppable, &[99], &seeds);
    assert_eq!(two_droppable.len(), 1);
    prune_vec.push(extra_b);
    prune_vec.push(drop_b);
    prune_transitive_bypassed_bundles(&mut prune_vec, &[99], &seeds);
    assert_eq!(prune_vec.len(), 2);

    // 5. `OutputDotEpilogue` 1-op epilogue, out-of-order `dot_idx >= root_idx`, and bundle-defined `other_s` before vs after `dot_idx`
    let f4 = mk_shape(ElementType::F32, &[2, 2]);
    let mut one_op_ep = vec![
        mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            10,
            vec![f4.clone()],
            Some(f4.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![1, 2],
            11,
            vec![f4.clone(), f4.clone()],
            Some(f4.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![11, 10],
            12,
            vec![f4.clone(), f4.clone()],
            Some(f4.clone()),
        ),
    ];
    assert_eq!(fuse_elementwise_dags_in_bundles(&mut one_op_ep, &[12]), 1);

    // True single-micro-op `OutputDotEpilogue` (`micro_ops.len() == 1 < 2 && dot_epilogue_target.is_some()`)
    let mut single_micro_op_ep = vec![
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![1, 2],
            11,
            vec![f4.clone(), f4.clone()],
            Some(f4.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![11, 0],
            12,
            vec![f4.clone(), f4.clone()],
            Some(f4.clone()),
        ),
    ];
    assert_eq!(
        fuse_elementwise_dags_in_bundles(&mut single_micro_op_ep, &[12]),
        1
    );

    // Bundle-defined `other_s` (`Slice` slot 21) placed AFTER `DotGeneralF32` (`def_i = 1 >= dot_idx = 0` -> `others_ready == false`)
    let mut late_other = vec![
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![1, 2],
            20,
            vec![f4.clone(), f4.clone()],
            Some(f4.clone()),
        ),
        mk_bundle(
            TpuOpCode::Slice,
            vec![0],
            21,
            vec![f4.clone()],
            Some(f4.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![20, 21],
            22,
            vec![f4.clone(), f4.clone()],
            Some(f4.clone()),
        ),
    ];
    assert_eq!(fuse_elementwise_dags_in_bundles(&mut late_other, &[22]), 0);

    // Out-of-order `dot_idx >= root_idx` (`AddF32` at index 0 reading slot 31 defined by `DotGeneralF32` at index 1)
    let mut out_of_order_dot = vec![
        mk_bundle(
            TpuOpCode::AddF32,
            vec![31, 0],
            32,
            vec![f4.clone(), f4.clone()],
            Some(f4.clone()),
        ),
        mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![1, 2],
            31,
            vec![f4.clone(), f4.clone()],
            Some(f4),
        ),
    ];
    assert_eq!(
        fuse_elementwise_dags_in_bundles(&mut out_of_order_dot, &[32]),
        0
    );
}

/// Verifies `ElementType::Bf16` uniform constant extraction and SwiGLU/Select DAG fusion.
#[test]
fn test_bf16_elementwise_dag_fusion_and_const_extraction() {
    let bf4 = mk_shape(ElementType::Bf16, &[4]);
    let bf1 = mk_shape(ElementType::Bf16, &[1]);
    let f4 = mk_shape(ElementType::F32, &[4]);
    let p4 = mk_shape(ElementType::Pred, &[4]);
    let known = BTreeMap::from([(9_usize, 1.0_f32.to_bits())]);

    // Cover all `extract_uniform_f32_const_bits` `ElementType::Bf16` branches:
    let mk_bf16_const = |bytes: Vec<u8>| TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Constant,
        operand_slots: Vec::new(),
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            constant_bytes: bytes,
            output_shape: Some(bf4.clone()),
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        extract_uniform_f32_const_bits(&mk_bf16_const(vec![0_u8]), &known),
        None
    );
    assert_eq!(
        extract_uniform_f32_const_bits(&mk_bf16_const(vec![0_u8, 0x3F, 1]), &known),
        None
    );
    assert_eq!(
        extract_uniform_f32_const_bits(&mk_bf16_const(vec![0x80, 0x3F, 0x00, 0x40]), &known),
        None
    );
    assert_eq!(
        extract_uniform_f32_const_bits(&mk_bf16_const(vec![0x80, 0x3F, 0x80, 0x3F]), &known),
        Some(1.0_f32.to_bits())
    );
    assert_eq!(
        extract_uniform_f32_const_bits(
            &mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![9],
                10,
                vec![bf1.clone()],
                Some(bf4.clone())
            ),
            &known
        ),
        Some(1.0_f32.to_bits())
    );
    assert_eq!(
        extract_uniform_f32_const_bits(
            &mk_bundle(
                TpuOpCode::NegF32,
                vec![0],
                11,
                vec![bf4.clone()],
                Some(bf4.clone())
            ),
            &known
        ),
        None
    );

    // Fuse `Bf16` SiLU + `CompareLt(Bf16) -> Pred -> Select` + `BroadcastInDim(Bf16)` + reject mismatched `F32` wrapper:
    let mut bf16_dag = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 10,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                constant_bytes: vec![0x80, 0x3F],
                output_shape: Some(bf1.clone()),
                ..InstructionAttrs::default()
            },
        },
        mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![10],
            11,
            vec![bf1.clone()],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![2],
            12,
            vec![bf1],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::Identity,
            vec![3],
            13,
            vec![f4.clone()],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            14,
            vec![bf4.clone()],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::ExpF32,
            vec![14],
            15,
            vec![bf4.clone()],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![15, 11],
            16,
            vec![bf4.clone(), bf4.clone()],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::DivF32,
            vec![0, 16],
            17,
            vec![bf4.clone(), bf4.clone()],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::MulF32,
            vec![17, 1],
            18,
            vec![bf4.clone(), bf4.clone()],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::AddF32,
            vec![18, 12],
            19,
            vec![bf4.clone(), bf4.clone()],
            Some(bf4.clone()),
        ),
        mk_bundle(
            TpuOpCode::CompareLt,
            vec![19, 13],
            20,
            vec![bf4.clone(), bf4.clone()],
            Some(p4.clone()),
        ),
        mk_bundle(
            TpuOpCode::Select,
            vec![20, 19, 1],
            21,
            vec![p4, bf4.clone(), bf4.clone()],
            Some(bf4),
        ),
    ];
    assert_eq!(fuse_elementwise_dags_in_bundles(&mut bf16_dag, &[21]), 1);
    assert!(
        bf16_dag
            .iter()
            .any(|b| b.opcode == TpuOpCode::FusedElementwise)
    );

    // Cover `resolve_wrapper_stride` with `Pred[1]` broadcast into `F32[4]` (`in_sh != root_sh` && `in_sh == Pred`):
    let p1 = mk_shape(ElementType::Pred, &[1]);
    let bcast_pred = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![0],
        10,
        vec![p1],
        Some(mk_shape(ElementType::Pred, &[4])),
    );
    assert!(resolve_wrapper_stride(&bcast_pred, &f4, 4).is_some());
}
