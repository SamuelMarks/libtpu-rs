//! Unit tests for Shardy (`sdy`) meshes, `MLIR24` 6-property funcs, and exhaustive attrs.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_v6_shardy_sdy_attrs_dot_general_v2_and_mlir24_func() {
    let strs = vec![String::from("x"), String::from("mesh")];
    let a_axis = decode_v6_attr("sdy", &[uv(1), uv(0), sv(4)].concat(), &strs);
    assert!(matches!(a_axis, Ok(RawV6Attr::SdyMeshAxis(_, 4))));
    let a_mesh = decode_v6_attr("sdy", &[uv(2), ulist(&[0])].concat(), &strs);
    assert!(matches!(a_mesh, Ok(RawV6Attr::SdyMesh(_))));
    let a_ref = decode_v6_attr("sdy", &[uv(4), uv(0)].concat(), &strs);
    assert!(matches!(a_ref, Ok(RawV6Attr::SdyAxisRef(_))));
    let a_dim = decode_v6_attr("sdy", &[uv(5), ulist(&[2])].concat(), &strs);
    assert!(matches!(a_dim, Ok(RawV6Attr::SdyDimSharding(_))));
    let a_ts = decode_v6_attr("sdy", &[uv(6), uv(1), ulist(&[3])].concat(), &strs);
    assert!(matches!(a_ts, Ok(RawV6Attr::SdyTensorSharding(1, _))));
    let a_pv = decode_v6_attr("sdy", &[uv(7), ulist(&[4])].concat(), &strs);
    assert!(matches!(a_pv, Ok(RawV6Attr::SdyShardingPerValue(_))));
    assert!(matches!(
        decode_v6_attr("sdy", &uv(99), &strs),
        Ok(RawV6Attr::Opaque)
    ));

    let sdy_tables = V6Tables {
        attrs: vec![
            RawV6Attr::SdyMeshAxis(String::from("x"), 4),    // 0
            RawV6Attr::SdyMeshAxis(String::from("y"), 2),    // 1
            RawV6Attr::SdyMesh(vec![0, 1, 20, 99]),          // 2
            RawV6Attr::Str(String::from("mesh")),            // 3
            RawV6Attr::SymRef(String::from("mesh")),         // 4
            RawV6Attr::SdyAxisRef(String::from("x")),        // 5
            RawV6Attr::SdyDimSharding(vec![5, 5, 99]),       // 6: {"x"} (+ dup axis ref)
            RawV6Attr::SdyDimSharding(Vec::new()),           // 7: {}
            RawV6Attr::SdyTensorSharding(4, vec![6, 7, 99]), // 8: [{"x"}, {}, ?]
            RawV6Attr::SdyTensorSharding(99, vec![7, 7]),    // 9: [{}, {}] unknown mesh
            RawV6Attr::SdyShardingPerValue(vec![8]),         // 10
            RawV6Attr::SdyShardingPerValue(vec![9]),         // 11
            RawV6Attr::DenseArray(1, 0_i64.to_le_bytes().to_vec()), // 12
            RawV6Attr::DenseArray(0, Vec::new()),            // 13
            RawV6Attr::Str(String::from("sdy.sharding")),    // 14
            RawV6Attr::Dict(vec![(14, 8)]),                  // 15
            RawV6Attr::Array(vec![15]),                      // 16
            RawV6Attr::TypeRef(2),                           // 17: fn type
            RawV6Attr::Str(String::from("main")),            // 18
            RawV6Attr::Str(String::from("public")),          // 19
            RawV6Attr::SdyMeshAxis(String::from("z"), 1),    // 20: size-1 mesh axis
            RawV6Attr::SdyAxisRef(String::from("y")),        // 21
            RawV6Attr::SdyDimSharding(vec![21]),             // 22: {"y"}
            RawV6Attr::SdyTensorSharding(4, vec![6, 22]),    // 23: [{"x"}, {"y"}]
            RawV6Attr::SdyTensorSharding(4, vec![7, 22]),    // 24: [{}, {"y"}]
        ],
        types: vec![
            RawV6Type::Float("f32"),
            RawV6Type::Tensor(vec![4, 4], 0),
            RawV6Type::Func(vec![1], vec![1]),
        ],
        props: vec![
            vec![99],                                     // 0: short prop
            vec![2, 99],                                  // 1: non-Str name
            vec![2, 3],                                   // 2: sdy.mesh @mesh
            vec![10, 0, 11],                              // 3: sdy.manual_computation props
            vec![0, 0, 13, 0, 12, 0, 0, 0, 13, 0, 12, 0], // 4: vhlo.dot_general_v2 (12 props)
        ],
    };
    assert_eq!(
        sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(99),
        "{replicated}"
    );
    assert_eq!(
        sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(8),
        "{devices=[16,1,1,2]<=[32] last_tile_dim_replicate}"
    );
    assert_eq!(
        sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(23),
        "{devices=[16,2]<=[32]}"
    );
    assert_eq!(
        sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(24),
        "{devices=[1,2,4]<=[4,2]T(1,0) last_tile_dim_replicate}"
    );
    assert_eq!(
        sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(9),
        "{replicated}"
    );
    assert_eq!(
        sdy_tables.sdy_per_value_op_shardings(0),
        Vec::<String>::new()
    );
    assert_eq!(
        sdy_tables.sdy_per_value_op_shardings(10),
        vec![String::from(
            "{devices=[16,1,1,2]<=[32] last_tile_dim_replicate}"
        )]
    );
    emit_sdy_manual_computation_test_ops(&sdy_tables);
}

/// Exercises `sdy.manual_computation`, `builtin.unrealized_conversion_cast`, and 12-property
/// `vhlo.dot_general_v2` emission in [`emit_v6_ops`].
///
/// # Arguments
///
/// * `sdy_tables` - Prepopulated [`V6Tables`] containing Shardy mesh/sharding attributes.
fn emit_sdy_manual_computation_test_ops(sdy_tables: &V6Tables) {
    let mc_ops = vec![
        V6OpNode {
            name: String::from("builtin.unrealized_conversion_cast"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(4),
            result_types: vec![1],
            operands: vec![1, 1],
            regions: Vec::new(),
        },
        V6OpNode {
            name: String::from("sdy.manual_computation"),
            dict_attr_idx: None,
            prop_idx: Some(3),
            result_types: vec![1],
            operands: vec![2],
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: vec![1],
                ops: vec![
                    V6OpNode {
                        name: String::from("stablehlo.negate"),
                        dict_attr_idx: None,
                        prop_idx: None,
                        result_types: vec![1],
                        operands: vec![0],
                        regions: Vec::new(),
                    },
                    V6OpNode {
                        name: String::from("builtin.unrealized_conversion_cast"),
                        dict_attr_idx: None,
                        prop_idx: None,
                        result_types: vec![1],
                        operands: vec![1],
                        regions: Vec::new(),
                    },
                    V6OpNode {
                        name: String::from("sdy.return"),
                        dict_attr_idx: None,
                        prop_idx: None,
                        result_types: Vec::new(),
                        operands: vec![2],
                        regions: Vec::new(),
                    },
                ],
            }],
        },
        V6OpNode {
            name: String::from("sdy.manual_computation"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![1],
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: false,
                arg_types: Vec::new(),
                ops: Vec::new(),
            }],
        },
        V6OpNode {
            name: String::from("sdy.manual_computation"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![1],
            operands: Vec::new(),
            regions: Vec::new(),
        },
    ];
    let mut ssa = vec![String::from("%arg0")];
    let mut tmp = 0_usize;
    let mut emitted = String::new();
    emit_v6_ops(&mc_ops, sdy_tables, &mut ssa, &mut tmp, 2, &mut emitted);
    assert!(emitted.contains("lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]"));
    assert!(emitted.contains("SPMDFullToShardShape"));
    assert!(emitted.contains("SPMDShardToFullShape"));
}

#[test]
fn test_v6_mlir24_six_prop_func_and_sdy_mesh_containers() {
    let mlir24_strings = [
        "builtin",
        "sdy",
        "func",
        "module",
        "mesh",
        "manual_computation",
        "return",
        "x",
        "main",
        "public",
        "sdy.sharding",
    ];
    let mlir24_dials: &[DialectTestSpec<'_>] = &[
        ("builtin", None, &["module"]),
        ("sdy", None, &["mesh", "manual_computation"]),
        ("func", None, &["func", "return"]),
    ];
    let mlir24_attrs: &[AttrTestSpec] = &[
        (1, true, [uv(1), uv(7), sv(4)].concat()), // 0: SdyMeshAxis("x", 4)
        (1, true, [uv(2), ulist(&[0])].concat()),  // 1: SdyMesh([0])
        (0, true, [uv(2), uv(4)].concat()),        // 2: Str("mesh")
        (0, true, [uv(4), uv(2)].concat()),        // 3: SymRef(@mesh)
        (1, true, [uv(4), uv(7)].concat()),        // 4: SdyAxisRef("x")
        (1, true, [uv(5), ulist(&[4])].concat()),  // 5: SdyDimSharding([4])
        (1, true, [uv(6), uv(3), ulist(&[5])].concat()), // 6: SdyTensorSharding(@mesh, [{"x"}])
        (0, true, [uv(2), uv(10)].concat()),       // 7: Str("sdy.sharding")
        (0, true, [uv(1), uv(2), uv(0), uv(6), uv(7), uv(6)].concat()), // 8: Dict {0: 6, sdy.sharding: 6}
        (0, true, [uv(0), uv(1), uv(8)].concat()),                      // 9: Array([8])
        (0, true, [uv(6), uv(2)].concat()),                             // 10: TypeVal(2)
        (0, true, [uv(2), uv(8)].concat()),                             // 11: Str("main")
        (0, true, [uv(2), uv(9)].concat()),                             // 12: Str("public")
    ];
    let mlir24_types: &[(usize, Vec<u8>)] = &[
        (0, [uv(1), uv(2)].concat()),                      // 0: f32
        (0, [uv(13), ulist(&[4]), uv(0)].concat()),        // 1: tensor<4xf32>
        (0, [uv(5), uv(1), uv(1), uv(1), uv(1)].concat()), // 2: (tensor<4xf32>) -> tensor<4xf32>
    ];
    let mlir24_props = vec![
        vec![1, 2],                                      // 0: sdy.mesh @mesh
        vec![(9 << 1) | 1, 10, 0, 0, 11, (12 << 1) | 1], // 1: 6-prop func.func
    ];
    let ret_ir = [uv(4), vec![0x00], uv(0)].concat();
    let fn_reg = [uv(1), uv(0), uv(1 << 1), ret_ir.clone()].concat();
    let fn_ir = [uv(3), vec![0x50], uv(0), uv(1), uv(1 << 1), fn_reg].concat();
    let mesh_ir = [uv(1), vec![0x40], uv(0), uv(0)].concat();
    let mod_reg = [uv(1), uv(0), uv(2 << 1), mesh_ir.clone(), fn_ir].concat();
    let root_ir = [uv(0), vec![0x10], uv(0), uv(1 << 1), mod_reg].concat();
    let mlir24_bc = build_container(
        6,
        "MLIR24.0.0git",
        &mlir24_strings,
        mlir24_dials,
        mlir24_attrs,
        mlir24_types,
        &mlir24_props,
        &root_ir,
        false,
    );
    let txt24 = decode_llvm_mlir_v6_to_text(&mlir24_bc);
    assert!(
        txt24
            .as_deref()
            .is_some_and(|s| s.contains("devices=[4]<=[4]"))
    );

    // Second container with `sdy.manual_computation` inside `func.func` (`has_manual_comp == true`)
    let mc_inner_reg = uv(0);
    let mc_op_ir = [uv(2), vec![0x10], uv(0), uv(1 << 1), mc_inner_reg].concat();
    let fn_mc_reg = [uv(1), uv(0), uv(2 << 1), mc_op_ir, ret_ir].concat();
    let fn_mc_ir = [uv(3), vec![0x50], uv(0), uv(1), uv(1 << 1), fn_mc_reg].concat();
    let mod_mc_reg = [uv(1), uv(0), uv(2 << 1), mesh_ir, fn_mc_ir].concat();
    let root_mc_ir = [uv(0), vec![0x10], uv(0), uv(1 << 1), mod_mc_reg].concat();
    let mlir24_mc_bc = build_container(
        6,
        "MLIR24.0.0git",
        &mlir24_strings,
        mlir24_dials,
        mlir24_attrs,
        mlir24_types,
        &mlir24_props,
        &root_mc_ir,
        false,
    );
    assert!(decode_llvm_mlir_v6_to_text(&mlir24_mc_bc).is_some());
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase8_llvm_v6_emit_and_attr_decoders_exhaustive() {
    // 1. VHLO GatherDims (tag 7) & ScatterDims (tag 12) decoders
    let mut g_bytes = Vec::new();
    for _ in 0..5 {
        g_bytes.extend_from_slice(&uv(1));
        g_bytes.extend_from_slice(&sv(0));
    }
    g_bytes.extend_from_slice(&sv(1));
    assert!(matches!(
        decode_stablehlo_attr(7, &g_bytes),
        RawV6Attr::GatherDims(..)
    ));
    assert!(matches!(
        decode_stablehlo_attr(12, &g_bytes),
        RawV6Attr::ScatterDims(..)
    ));

    // 2. skip_use_list_orders (0, 1, and >1 values)
    let mut empty_cur: &[u8] = &[];
    assert_eq!(skip_use_list_orders(&mut empty_cur, 0), Some(()));
    let single_ulo = [uv(1 << 1), uv(0)].concat();
    let mut s_cur = single_ulo.as_slice();
    assert_eq!(skip_use_list_orders(&mut s_cur, 1), Some(()));
    let multi_ulo = [uv(1), uv(0), uv(1 << 1), uv(0)].concat();
    let mut m_cur = multi_ulo.as_slice();
    assert_eq!(skip_use_list_orders(&mut m_cur, 2), Some(()));

    // 3. V6Tables dense float/int/index formatting & prop_i64 / prop_i64_vec shifted encoding
    let da_raw: Vec<u8> = [1_i64, 2].into_iter().flat_map(i64::to_le_bytes).collect();
    let tables = V6Tables {
        types: vec![
            RawV6Type::Float("f32"),                 // 0
            RawV6Type::Float("f64"),                 // 1
            RawV6Type::Int(8, 1),                    // 2
            RawV6Type::Int(8, 2),                    // 3
            RawV6Type::Int(16, 1),                   // 4
            RawV6Type::Int(16, 2),                   // 5
            RawV6Type::Int(32, 2),                   // 6
            RawV6Type::Int(64, 2),                   // 7
            RawV6Type::Index,                        // 8
            RawV6Type::Tensor(vec![3], 0),           // 9: tensor<3xf32>
            RawV6Type::Tensor(vec![3], 1),           // 10: tensor<3xf64>
            RawV6Type::Tensor(vec![2], 2),           // 11: i8
            RawV6Type::Tensor(vec![2], 3),           // 12: ui8
            RawV6Type::Tensor(vec![2], 4),           // 13: i16
            RawV6Type::Tensor(vec![2], 5),           // 14: ui16
            RawV6Type::Tensor(vec![2], 6),           // 15: ui32
            RawV6Type::Tensor(vec![2], 7),           // 16: ui64
            RawV6Type::Tensor(vec![2], 8),           // 17: index
            RawV6Type::Tuple(vec![9, 15]),           // 18: tuple
            RawV6Type::Func(vec![9, 9], vec![9]), // 19: (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
            RawV6Type::Func(Vec::new(), Vec::new()), // 20: () -> ()
            RawV6Type::Int(64, 1),                // 21: i64
            RawV6Type::Tensor(vec![2], 21),       // 22: tensor<2xi64>
            RawV6Type::Float("f16"),              // 23: f16
            RawV6Type::Tensor(vec![2], 23),       // 24: tensor<2xf16>
            RawV6Type::Tensor(vec![2], 18),       // 25: tensor<2xtuple> (non-numeric elem)
            RawV6Type::Tuple(vec![9]),            // 26: 1-elem tuple
            RawV6Type::Func(vec![9], vec![9]),    // 27: 1-arg -> 1-res
        ],
        attrs: vec![
            RawV6Attr::Opaque,                                                            // 0
            RawV6Attr::Int(2),                                                            // 1
            RawV6Attr::DenseElements(22, da_raw),                                         // 2
            RawV6Attr::ScatterDims(vec![0], vec![1], vec![0], vec![0], vec![0], 1),       // 3
            RawV6Attr::GatherDims(vec![1], vec![0], vec![0], vec![0], vec![0], 1),        // 4
            RawV6Attr::Str(String::from("mhlo.topk")),                                    // 5
            RawV6Attr::Str(String::from("chlo.erf")),                                     // 6
            RawV6Attr::Str(String::from("my_custom")),                                    // 7
            RawV6Attr::Str(String::from("mhlo.sharding")),                                // 8
            RawV6Attr::Str(String::from("{devices=[4]<=[4]}")),                           // 9
            RawV6Attr::Str(String::from("private")),                                      // 10
            RawV6Attr::Str(String::from("helper_fn")),                                    // 11
            RawV6Attr::TypeRef(19),                                                       // 12
            RawV6Attr::Dict(vec![(8, 9)]),                                                // 13
            RawV6Attr::Array(vec![13, 13]),                                               // 14
            RawV6Attr::TypeRef(20),                                                       // 15
            RawV6Attr::SdyAxisRef(String::from("x")),                                     // 16
            RawV6Attr::SdyDimSharding(vec![16]),                                          // 17
            RawV6Attr::SdyTensorSharding(11, vec![17]),                                   // 18
            RawV6Attr::Dict(vec![(8, 18)]),                                               // 19
            RawV6Attr::Array(vec![19]), // 20: array of sdy sharding dict
            RawV6Attr::SdyShardingPerValue(vec![18]), // 21: sdy manual sharding per-value
            RawV6Attr::Array(Vec::new()), // 22: sdy manual axes array
            RawV6Attr::Str(String::from("SPMDFullToShardShape")), // 23
            RawV6Attr::Str(String::from("mhlo.num_partitions")), // 24
            RawV6Attr::Str(String::from("mhlo.num_replicas")), // 25
            RawV6Attr::Dict(vec![(24, 1), (25, 1)]), // 26: mod dict
            RawV6Attr::SdyMeshAxis(String::from("x"), 4), // 27
            RawV6Attr::SdyMesh(vec![27]), // 28
            RawV6Attr::TypeRef(27),     // 29: 1-arg func type
            RawV6Attr::Str(String::from("{replicated}")), // 30
            RawV6Attr::Str(String::from("{devices=[2,2]<=[4] last_tile_dim_replicate}")), // 31
            RawV6Attr::Dict(vec![(8, 30)]), // 32: replicated dict
            RawV6Attr::Dict(vec![(8, 31)]), // 33: last_tile_dim dict
            RawV6Attr::Dict(vec![(8, 0)]), // 34: non-str sharding val
            RawV6Attr::Array(vec![32]), // 35
            RawV6Attr::Array(vec![33]), // 36
            RawV6Attr::Array(vec![0, 34]), // 37: opaque + non-str dict
            RawV6Attr::Str(String::new()), // 38: empty string
            RawV6Attr::SdyMesh(vec![0]), // 39: mesh with non-axis attr
            RawV6Attr::Dict(vec![(0, 9), (7, 9), (8, 38)]), // 40: non-str key + non-sharding key + empty sharding str
            RawV6Attr::Array(vec![19, 19]), // 41: duplicate SdyTensorSharding on 2 args
            RawV6Attr::Array(vec![40]),     // 42: array of dict 40
            RawV6Attr::Str(String::from("my_shifted_target")), // 43: high-index custom target
        ],
        props: vec![
            vec![1],                                                      // 0: scalar int
            vec![2, 2, 2, 2, 2],          // 1: 5 vecs (pad / reduce_window)
            vec![3],                      // 2: ScatterDims
            vec![1, 0, 2, 2, 2, 2, 0, 2], // 3: 8-prop VHLO scatter / gather_v2
            vec![4, 2],                   // 4: GatherDims + slice_sizes
            vec![2, 1, 0, 2, 2, 2],       // 5: 6-prop VHLO gather_v1
            Vec::new(),                   // 6: empty props
            vec![5],                      // 7: mhlo.topk
            vec![6],                      // 8: chlo.erf
            vec![0, 0, 7],                // 9: prop[2] custom target
            vec![(43_u64 << 1) | 1],      // 10: odd-shifted custom target >= attrs.len()
            vec![(14_u64 << 1) | 1, 12, 0, (14_u64 << 1) | 1, 11, 1, 10], // 11: private 7-prop func
            vec![0, 15, 0, 11],           // 12: void 4-prop func
            vec![14, 12, 20, 11, 10],     // 13: 5-prop direct Array + SdyTensorSharding res
            vec![21, 22, 21],             // 14: sdy.manual_computation props
            vec![(11_u64 << 1) | 1],      // 15: mod name prop
            vec![(11_u64 << 1) | 1, (28_u64 << 1) | 1], // 16: sdy.mesh props
            vec![35, 29, 36, 11, 0],      // 17: 1-arg replicated -> last_tile_dim, last_v == 0
            vec![1, 12, 37, 0, 1],        // 18: non-array arg_dict, opaque res_dict, non-str last_v
            vec![23],                     // 19: SPMDFullToShardShape
            vec![u64::MAX],               // 20: huge pv
            vec![(38_u64 << 1) | 1, (39_u64 << 1) | 1], // 21: empty-name non-axis sdy.mesh
            vec![41, 12, 42, 38, 10],     // 22: dup sdy arg sharding + dict 40 + empty fn name
            vec![36, 29, 35, 11, 0],      // 23: 1-arg -> replicated res sharding
            vec![0, 12, 0, 1, 10],        // 24: 5-prop with prev_v == 1 && last_str == "private"
        ],
    };

    assert_eq!(tables.prop_i64(1), Some(2));
    assert_eq!(tables.prop_i64((1_u64 << 1) | 1), Some(2));
    assert_eq!(tables.prop_i64(0), None);
    assert_eq!(tables.prop_i64_vec(2), vec![1, 2]);
    assert_eq!(tables.prop_i64_vec((2_u64 << 1) | 1), vec![1, 2]);
    assert_eq!(tables.prop_i64_vec(0), Vec::<i64>::new());

    let f32_special: Vec<u8> = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let f64_special: Vec<u8> = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    assert!(
        tables
            .fmt_dense_payload(9, &f32_special)
            .0
            .contains("0x7F800000")
    );
    assert!(
        tables
            .fmt_dense_payload(10, &f64_special)
            .0
            .contains("0xFF800000")
    );
    for ti in [11, 12, 13, 14, 15, 16, 17, 18, 24, 25] {
        let _ = tables.fmt_dense_payload(
            ti,
            &[
                0x7E, 0x7C, 0x00, 0x3C, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
            ],
        );
    }

    // 4. emit_v6_op across iota, concatenate, pad, reverse, reduce_window, scatter, gather, sort, top_k, custom_call
    let empty_reg = V6Region {
        is_isolated: false,
        arg_types: vec![0, 0],
        ops: vec![V6OpNode {
            name: String::from("stablehlo.return"),
            dict_attr_idx: None,
            prop_idx: None,
            operands: vec![0],
            result_types: Vec::new(),
            regions: Vec::new(),
        }],
    };
    let ops_to_test = [
        ("stablehlo.iota", Some(0), Vec::new(), vec![9], Vec::new()),
        (
            "stablehlo.concatenate",
            Some(0),
            vec![0, 1],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.broadcast_in_dim",
            Some(1),
            vec![0],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.broadcast_in_dim",
            Some(6),
            vec![0],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.reduce",
            Some(1),
            vec![0, 1],
            vec![9, 9],
            vec![empty_reg.clone()],
        ),
        (
            "sdy.manual_computation",
            Some(14),
            vec![0],
            vec![9],
            vec![empty_reg.clone()],
        ),
        ("stablehlo.pad", Some(1), vec![0, 1], vec![9], Vec::new()),
        ("stablehlo.reverse", Some(1), vec![0], vec![9], Vec::new()),
        (
            "stablehlo.reduce_window",
            Some(1),
            vec![0, 1],
            vec![9, 9],
            vec![empty_reg.clone()],
        ),
        (
            "stablehlo.reduce_window",
            Some(6),
            vec![0, 1],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.scatter",
            Some(2),
            vec![0, 1, 0],
            vec![9],
            vec![empty_reg.clone()],
        ),
        (
            "stablehlo.scatter",
            Some(3),
            vec![0, 1, 0],
            vec![9, 9],
            Vec::new(),
        ),
        (
            "stablehlo.scatter",
            Some(6),
            vec![0, 1, 0],
            vec![9],
            Vec::new(),
        ),
        ("stablehlo.gather", Some(4), vec![0, 1], vec![9], Vec::new()),
        ("stablehlo.gather", Some(3), vec![0, 1], vec![9], Vec::new()),
        ("stablehlo.gather", Some(5), vec![0, 1], vec![9], Vec::new()),
        ("stablehlo.gather", Some(6), vec![0, 1], vec![9], Vec::new()),
        (
            "stablehlo.sort",
            Some(0),
            vec![0, 1],
            vec![9, 15],
            vec![empty_reg.clone()],
        ),
        ("stablehlo.sort", Some(6), vec![0], vec![9], Vec::new()),
        ("chlo.top_k", Some(0), vec![0], vec![9, 15], Vec::new()),
        ("chlo.top_k", Some(6), vec![0], vec![9], Vec::new()),
        (
            "stablehlo.custom_call",
            Some(7),
            vec![0],
            vec![18],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(7),
            vec![0],
            vec![26],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(7),
            vec![0],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(7),
            vec![0],
            Vec::new(),
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(7),
            vec![0],
            vec![9, 15],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(7),
            vec![0],
            vec![999],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(8),
            vec![0],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(9),
            vec![0],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(10),
            vec![0],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(19),
            vec![0],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(20),
            vec![0],
            vec![9],
            Vec::new(),
        ),
        (
            "stablehlo.custom_call",
            Some(6),
            vec![0],
            vec![9],
            Vec::new(),
        ),
    ];
    let mut out_text = String::new();
    let ssa = vec![String::from("%arg0"), String::from("%arg1")];
    let mut next_tmp = 0_usize;
    for (nm, pidx, opnds, rtys, regs) in ops_to_test {
        let raw_op = V6OpNode {
            name: String::from(nm),
            dict_attr_idx: Some(13),
            prop_idx: pidx,
            operands: opnds,
            result_types: rtys,
            regions: regs,
        };
        emit_v6_op(
            &raw_op,
            "%t = ",
            &tables,
            &ssa,
            &mut next_tmp,
            4,
            &mut out_text,
        );
    }
    assert!(out_text.contains("stablehlo.pad") && out_text.contains("stablehlo.top_k"));

    // 5. render_v6_module_text with mod name, num_partitions/num_replicas, sdy.mesh, private/void/1-arg/opaque funcs
    let root_mod = V6OpNode {
        name: String::from("builtin.module"),
        dict_attr_idx: Some(26),
        prop_idx: Some(15),
        operands: Vec::new(),
        result_types: Vec::new(),
        regions: vec![V6Region {
            is_isolated: true,
            arg_types: Vec::new(),
            ops: vec![
                V6OpNode {
                    name: String::from("sdy.mesh"),
                    dict_attr_idx: None,
                    prop_idx: Some(16),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: Vec::new(),
                },
                V6OpNode {
                    name: String::from("sdy.mesh"),
                    dict_attr_idx: None,
                    prop_idx: Some(21),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: Vec::new(),
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(22),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg.clone()],
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(23),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg.clone()],
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(6),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg.clone()],
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(24),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg.clone()],
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(11),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg.clone()],
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(12),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg.clone()],
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(13),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg.clone()],
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(17),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg.clone()],
                },
                V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(18),
                    operands: Vec::new(),
                    result_types: Vec::new(),
                    regions: vec![empty_reg],
                },
            ],
        }],
    };
    let mod_str = render_v6_module_text(&tables, &root_mod);
    assert!(mod_str.contains("func.func private @helper_fn") && mod_str.contains("-> ()"));

    // 6. parse_ir_op mask & 0x20 (use-list-order) & parse_ir_region v2 block args + u_flag != 0
    let op_ulo = [uv(0), vec![0x22], uv(0), uv(1), uv(9), uv(1 << 1), uv(0)].concat();
    assert!(parse_ir_op(&op_ulo, 0, &[String::from("stablehlo.negate")], 6).is_some());
    let reg_v2 = [uv(1), uv(1), uv(1), uv(1), uv(9), uv(0)].concat();
    assert!(parse_ir_region(&reg_v2, 0, &[], 2, false).is_some());
    let reg_v6_ulo = [
        uv(1),
        uv(1),
        uv(1),
        uv(1),
        uv(9 << 1),
        vec![1],
        uv(1 << 1),
        uv(0),
    ]
    .concat();
    assert!(parse_ir_region(&reg_v6_ulo, 0, &[], 6, false).is_some());
}
