//! Unit tests for MLIR v6 varints, types, attributes, IR parser, and Mosaic lowering.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_llvm_v6_varints_types_attrs_and_table_helpers() {
    let mut empty_cur: &[u8] = &[];
    assert_eq!(read_svarint(&mut empty_cur), None);
    assert_eq!(read_svarint_list(&mut empty_cur), None);
    assert_eq!(read_uvarint_list(&mut empty_cur), None);
    assert_eq!(read_dict_pairs(&mut empty_cur), None);

    let mut short_signed_list: &[u8] = &uv(2);
    assert_eq!(read_svarint_list(&mut short_signed_list), None);
    let mut short_unsigned_list: &[u8] = &uv(2);
    assert_eq!(read_uvarint_list(&mut short_unsigned_list), None);
    let mut trunc_dict1: &[u8] = &uv(1);
    assert_eq!(read_dict_pairs(&mut trunc_dict1), None);
    let mut d_buf = uv(1);
    d_buf.extend(uv(0));
    let mut trunc_dict2: &[u8] = &d_buf;
    assert_eq!(read_dict_pairs(&mut trunc_dict2), None);

    assert!(matches!(
        decode_v6_type("builtin", &[]),
        RawV6Type::Float("f32")
    ));
    for tag in [
        0_u64, 1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 99,
    ] {
        let mut pl = uv(tag);
        pl.extend(uv(1));
        pl.extend(slist(&[2, -1]));
        pl.extend(uv(0));
        let _ = decode_v6_type("vhlo", &pl);
        let _ = decode_v6_type("stablehlo", &pl);
    }
    for tag in [0_u64, 1, 2, 3, 4, 6, 9, 10, 11, 13, 14, 15, 19, 99] {
        let mut pl = uv(tag);
        pl.extend(uv((16 << 2) | 2));
        pl.extend(slist(&[4]));
        pl.extend(uv(0));
        pl.extend(uv(0));
        let _ = decode_v6_type("builtin", &pl);
    }

    let strings = vec![String::from("alpha"), String::from("beta")];
    assert!(matches!(
        decode_v6_attr("builtin", &[], &strings),
        Ok(RawV6Attr::Opaque)
    ));
    for dir_code in 0..=6_u64 {
        let mut p1 = uv(3);
        p1.extend(uv(dir_code));
        let _ = decode_v6_attr("vhlo", &p1, &strings);
        let mut p2 = uv(2);
        p2.extend(uv(dir_code));
        let _ = decode_v6_attr("stablehlo", &p2, &strings);
    }
    for tag in [1_u64, 6, 9, 14, 15, 17, 99] {
        let mut pl = uv(tag);
        pl.extend(uv(1));
        pl.extend(uv(0));
        pl.extend(uv(1));
        pl.push(7);
        let _ = decode_v6_attr("vhlo", &pl, &strings);
    }
    for tag in [0_u64, 5, 99] {
        let mut pl = uv(tag);
        for _ in 0..4 {
            pl.extend(slist(&[0]));
        }
        let _ = decode_v6_attr("mhlo", &pl, &strings);
    }
    for tag in [0_u64, 1, 2, 3, 4, 6, 7, 8, 9, 17, 18, 99] {
        let mut pl = uv(tag);
        pl.extend(uv(0));
        pl.extend(uv(1));
        pl.extend(uv(1));
        pl.push(42);
        let _ = decode_v6_attr("builtin", &pl, &strings);
    }

    let tables = V6Tables {
        types: vec![
            RawV6Type::Int(32, 0),
            RawV6Type::Int(16, 2),
            RawV6Type::Index,
            RawV6Type::Token,
            RawV6Type::Float("f32"),
            RawV6Type::Float("f64"),
            RawV6Type::Int(1, 0),
            RawV6Type::Int(64, 0),
            RawV6Type::Complex(4),
            RawV6Type::Tensor(vec![], 4),
            RawV6Type::Tensor(vec![2, -1], 4),
            RawV6Type::Tuple(vec![0, 4]),
            RawV6Type::Func(vec![0], vec![4]),
            RawV6Type::Tensor(vec![2], 0),
            RawV6Type::Tensor(vec![2], 5),
            RawV6Type::Tensor(vec![2], 7),
            RawV6Type::Tensor(vec![0], 0),
            RawV6Type::Tensor(vec![1], 6),
            RawV6Type::Float("bf16"),
            RawV6Type::Tensor(vec![2], 18),
        ],
        attrs: vec![
            RawV6Attr::DenseArray(0, vec![]),
            RawV6Attr::DenseArray(2, [1_i64.to_le_bytes(), 2_i64.to_le_bytes()].concat()),
            RawV6Attr::DenseArray(2, [3_i32.to_le_bytes(), 4_i32.to_le_bytes()].concat()),
            RawV6Attr::DenseArray(2, vec![5, 6]),
            RawV6Attr::DenseElements(13, 9_i32.to_le_bytes().to_vec()),
            RawV6Attr::DenseElements(13, [1_i32.to_le_bytes(), 2_i32.to_le_bytes()].concat()),
            RawV6Attr::DenseElements(15, [7_i64.to_le_bytes(), 8_i64.to_le_bytes()].concat()),
            RawV6Attr::DenseElements(16, 1_i32.to_le_bytes().to_vec()),
            RawV6Attr::DenseElements(0, 5_i32.to_le_bytes().to_vec()),
            RawV6Attr::Int(11),
            RawV6Attr::Unit,
            RawV6Attr::Array(vec![9, 10]),
            RawV6Attr::Channel(42),
            RawV6Attr::Str(String::from("my_key")),
            RawV6Attr::Dict(vec![(10, 9), (13, 9)]),
            RawV6Attr::DenseElements(10, [f32::NAN.to_le_bytes(), 1.5_f32.to_le_bytes()].concat()),
            RawV6Attr::DenseElements(9, vec![]),
            RawV6Attr::DenseElements(14, [1.25_f64.to_le_bytes(), 2.5_f64.to_le_bytes()].concat()),
            RawV6Attr::DenseElements(5, vec![]),
            RawV6Attr::DenseElements(17, vec![1]),
            RawV6Attr::DenseElements(17, vec![0]),
            RawV6Attr::DenseElements(0, vec![]),
            RawV6Attr::DenseElements(7, vec![]),
            RawV6Attr::DenseElements(19, vec![1, 2]),
        ],
        props: vec![],
    };
    assert_eq!(tables.fmt_type(0, 9), "tensor<f32>");
    for ti in 0..=tables.types.len() {
        assert_ne!(tables.fmt_type(ti, 0), "");
    }
    for ai in 0..=12 {
        let _ = tables.attr_as_i64_vec(ai);
    }
    assert_eq!(tables.attr_as_i64(9), Some(11));
    assert_eq!(tables.attr_as_i64(12), Some(42));
    assert_eq!(tables.attr_as_i64(10), None);
    assert_eq!(tables.dict_get(10, "my_key"), None);
    assert_eq!(tables.dict_get(14, "my_key"), Some(9));
    assert_eq!(tables.dict_get(14, "missing"), None);
    assert_eq!(tables.fmt_dense_elements(10), None);
    for di in [4, 5, 6, 15, 16, 17, 18, 19, 20, 21, 22, 23] {
        assert!(tables.fmt_dense_elements(di).is_some());
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_llvm_v6_ir_parser_op_emitters_and_mosaic_lowering() {
    assert_eq!(
        decode_base64_bytes("QUJD\n+/09=="),
        Some(vec![65, 66, 67, 251, 253, 61])
    );
    assert_eq!(decode_base64_bytes("@@@"), None);

    let reg_ops = vec![String::from("func.return")];
    assert!(parse_ir_op(&[], 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&uv(0), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0]].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x01], uv(0)].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x40], uv(0)].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x02], uv(0)].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x02], uv(0), uv(1)].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x04], uv(0)].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x04], uv(0), uv(1)].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x08], uv(0)].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x08], uv(0), uv(1)].concat(), 0, &reg_ops, 6).is_none());
    assert!(parse_ir_op(&[uv(0), vec![0x10], uv(0)].concat(), 0, &reg_ops, 6).is_none());

    // Empty region (`nb == 0`)
    assert!(parse_ir_region(&[], 0, &reg_ops, 6, false).is_none());
    let empty_reg = parse_ir_region(&uv(0), 0, &reg_ops, 6, true);
    assert!(empty_reg.is_some());
    assert!(parse_ir_region(&uv(1), 0, &reg_ops, 6, false).is_none());
    assert!(parse_ir_region(&[uv(1), uv(0)].concat(), 0, &reg_ops, 6, false).is_none());
    assert!(parse_ir_region(&[uv(1), uv(0), uv(1)].concat(), 0, &reg_ops, 6, false).is_none());
    // Region with 2 blocks (`b_idx == 0` and `b_idx == 1`), `ver >= 3` & `ver < 3`
    let mut r_v6 = Vec::new();
    r_v6.extend(uv(2)); // 2 blocks
    r_v6.extend(uv(2)); // nv
    // block 0: 1 op, has_args=1
    r_v6.extend(uv((1 << 1) | 1));
    r_v6.extend(uv(2)); // 2 args
    r_v6.extend(uv(0)); // arg0 without loc
    r_v6.extend(uv(1)); // arg1 with loc
    r_v6.extend(uv(0)); // loc
    r_v6.push(0); // u_flag
    // op in block 0: mask with 0x01|0x02|0x04|0x08|0x40, unknown op_id=5
    r_v6.extend(uv(5));
    r_v6.push(0x01 | 0x02 | 0x04 | 0x08 | 0x40);
    r_v6.extend(uv(0)); // loc
    r_v6.extend(uv(0)); // dict
    r_v6.extend(uv(0)); // prop
    r_v6.extend(ulist(&[0])); // result_types
    r_v6.extend(ulist(&[0])); // operands
    r_v6.extend(ulist(&[0])); // successors
    // block 1: 1 op, has_args=1
    r_v6.extend(uv((1 << 1) | 1));
    r_v6.extend(uv(1));
    r_v6.extend(uv(0));
    r_v6.push(0);
    r_v6.extend(uv(0));
    r_v6.push(0);
    r_v6.extend(uv(0));
    assert!(parse_ir_region(&r_v6, 0, &reg_ops, 6, false).is_some());
    // Truncated u_flag in ver >= 3
    let trunc_u = [uv(1), uv(1), uv(1), uv(1), uv(0)].concat();
    assert!(parse_ir_region(&trunc_u, 0, &reg_ops, 6, false).is_none());
    let trunc_tl_loc = [uv(1), uv(1), uv(1), uv(1), uv(1)].concat();
    assert!(parse_ir_region(&trunc_tl_loc, 0, &reg_ops, 6, false).is_none());
    let trunc_op_in_blk = [uv(1), uv(0), uv(2)].concat();
    assert!(parse_ir_region(&trunc_op_in_blk, 0, &reg_ops, 6, false).is_none());

    // `ver < 3` region block args (2 blocks + truncated paths)
    let mut r_v2 = Vec::new();
    r_v2.extend(uv(2));
    r_v2.extend(uv(2));
    r_v2.extend(uv(1)); // 0 ops, has_args=1
    r_v2.extend(uv(1)); // 1 arg
    r_v2.extend(uv(0)); // ty
    r_v2.extend(uv(0)); // loc
    r_v2.extend(uv(1)); // block 1: 0 ops, has_args=1
    r_v2.extend(uv(1));
    r_v2.extend(uv(0));
    r_v2.extend(uv(0));
    assert!(parse_ir_region(&r_v2, 0, &reg_ops, 2, false).is_some());
    assert!(
        parse_ir_region(
            &[uv(1), uv(1), uv(1), uv(1)].concat(),
            0,
            &reg_ops,
            2,
            false
        )
        .is_none()
    );
    assert!(
        parse_ir_region(
            &[uv(1), uv(1), uv(1), uv(1), uv(0)].concat(),
            0,
            &reg_ops,
            2,
            false
        )
        .is_none()
    );

    // `parse_ir_op` with isolated sub-section `4` AND inline region
    let sub_reg = uv(0); // empty region
    let mut iso_op = Vec::new();
    iso_op.extend(uv(0));
    iso_op.push(0x10);
    iso_op.extend(uv(0));
    iso_op.extend(uv((1 << 1) | 1)); // 1 isolated region
    iso_op.push(4);
    iso_op.extend(uv(sub_reg.len() as u64));
    iso_op.extend_from_slice(&sub_reg);
    assert!(parse_ir_op(&iso_op, 0, &reg_ops, 6).is_some());
    // Truncated sub-section 4
    let trunc_iso = iso_op.get(..iso_op.len() - 1).unwrap_or_default();
    assert!(parse_ir_op(trunc_iso, 0, &reg_ops, 6).is_none());
    let bad_iso = [uv(0), vec![0x10], uv(0), uv(3), vec![4]].concat();
    assert!(parse_ir_op(&bad_iso, 0, &reg_ops, 6).is_none());
    let bad_iso_reg = [uv(0), vec![0x10], uv(0), uv(3), vec![4], uv(1), uv(1)].concat();
    assert!(parse_ir_op(&bad_iso_reg, 0, &reg_ops, 6).is_none());
    // Inline non-isolated region (`is_iso = false`)
    let inl_op = [uv(0), vec![0x10], uv(0), uv(2), uv(0)].concat();
    assert!(parse_ir_op(&inl_op, 0, &reg_ops, 4).is_some());
    let bad_inl_op = [uv(0), vec![0x10], uv(0), uv(2)].concat();
    assert!(parse_ir_op(&bad_inl_op, 0, &reg_ops, 4).is_none());

    // Exercise `emit_v6_op` & `emit_v6_ops` across all op mnemonics & branches
    let tables = V6Tables {
        types: vec![
            RawV6Type::Tensor(vec![4], 1),
            RawV6Type::Float("f32"),
            RawV6Type::Int(1, 0),
            RawV6Type::Tensor(vec![], 2),
            RawV6Type::Token,
        ],
        attrs: vec![
            RawV6Attr::DenseElements(0, [1.0_f32.to_le_bytes(); 4].concat()),
            RawV6Attr::DotDims(vec![], vec![], vec![1], vec![0]),
            RawV6Attr::DenseArray(1, 0_i64.to_le_bytes().to_vec()),
            RawV6Attr::CmpDir("LT"),
            RawV6Attr::Int(1),
            RawV6Attr::SymRef(String::from("sub_fn")),
            RawV6Attr::Str(String::from("dict_fn")),
            RawV6Attr::Str(String::from("callee")),
            RawV6Attr::Dict(vec![(7, 6)]),
            RawV6Attr::Str(String::from("mhlo.sharding")),
            RawV6Attr::Str(String::from("{replicated}")),
            RawV6Attr::Dict(vec![(9, 10)]),
            RawV6Attr::Str(String::from(
                "{\"custom_call_config\":{\"body\":\"invalid\"}}",
            )),
            RawV6Attr::Str(String::from("my_custom_op")),
            RawV6Attr::Dict(vec![(7, 12)]),
            RawV6Attr::Str(String::new()),
            RawV6Attr::Str(String::from("123")),
            RawV6Attr::Dict(vec![(7, 9)]),
        ],
        props: vec![
            vec![0],                                       // 0: dense attr 0
            vec![99],                                      // 1: missing attr
            vec![2, 2, 0, 2, 2],                           // 2: 5-prop dot_general
            vec![1],                                       // 3: DotDims attr 1
            vec![2, 2, 2],                                 // 4: slice
            vec![0, 3],                                    // 5: compare LT
            vec![4],                                       // 6: get_tuple_element Int(1)
            vec![5],                                       // 7: func.call SymRef
            vec![1, 12, 13], // 8: custom_call prop(1)=body, prop(2)=target
            vec![0, (12 << 1) | 1, 15, 16, (13 << 1) | 1], // 9: custom_call shifted body + fallback target
            vec![4, 4, 4, 4, 4],                           // 10: collectives
            vec![4; 17],                                   // 11: 17-prop convolution
            vec![(2 << 1) | 1], // 12: <17-prop convolution with odd stride prop
        ],
    };
    let simple_ret = V6Region {
        is_isolated: false,
        arg_types: vec![0],
        ops: vec![V6OpNode {
            name: String::from("stablehlo.return"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![],
            operands: vec![0, 99],
            regions: vec![],
        }],
    };
    let iso_ret = V6Region {
        is_isolated: true,
        arg_types: vec![],
        ops: vec![V6OpNode {
            name: String::from("func.return"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![],
            operands: vec![],
            regions: vec![],
        }],
    };
    let op_nodes = vec![
        V6OpNode {
            name: String::from("func.return"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.constant"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: vec![0],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.constant"),
            dict_attr_idx: None,
            prop_idx: Some(1),
            result_types: vec![],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(2),
            result_types: vec![0],
            operands: vec![0, 0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(3),
            result_types: vec![0],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.dot_general"),
            dict_attr_idx: None,
            prop_idx: Some(1),
            result_types: vec![],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.broadcast_in_dim"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.transpose"),
            dict_attr_idx: None,
            prop_idx: Some(2),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.slice"),
            dict_attr_idx: None,
            prop_idx: Some(4),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.dynamic_slice"),
            dict_attr_idx: None,
            prop_idx: Some(2),
            result_types: vec![0],
            operands: vec![0, 0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.compare"),
            dict_attr_idx: None,
            prop_idx: Some(5),
            result_types: vec![3],
            operands: vec![0, 0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.compare"),
            dict_attr_idx: None,
            prop_idx: Some(1),
            result_types: vec![],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.get_tuple_element"),
            dict_attr_idx: None,
            prop_idx: Some(6),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.get_tuple_element"),
            dict_attr_idx: None,
            prop_idx: Some(1),
            result_types: vec![],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.reduce"),
            dict_attr_idx: None,
            prop_idx: Some(2),
            result_types: vec![0],
            operands: vec![0, 0],
            regions: vec![simple_ret.clone()],
        },
        V6OpNode {
            name: String::from("stablehlo.reduce"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.while"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0],
            operands: vec![0],
            regions: vec![simple_ret.clone(), iso_ret.clone()],
        },
        V6OpNode {
            name: String::from("stablehlo.while"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0, 0],
            operands: vec![0, 0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.case"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0],
            operands: vec![0],
            regions: vec![simple_ret.clone(), iso_ret],
        },
        V6OpNode {
            name: String::from("stablehlo.case"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0, 0],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("func.call"),
            dict_attr_idx: None,
            prop_idx: Some(7),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("func.call"),
            dict_attr_idx: Some(8),
            prop_idx: Some(1),
            result_types: vec![0, 0],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("func.call"),
            dict_attr_idx: Some(0),
            prop_idx: None,
            result_types: vec![0],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("func.call"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(11),
            prop_idx: Some(8),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(17),
            prop_idx: Some(9),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(14),
            prop_idx: None,
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: Some(0),
            prop_idx: None,
            result_types: vec![0],
            operands: vec![],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.send"),
            dict_attr_idx: None,
            prop_idx: Some(6),
            result_types: vec![4],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.recv"),
            dict_attr_idx: None,
            prop_idx: Some(6),
            result_types: vec![0, 4],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.all_reduce"),
            dict_attr_idx: None,
            prop_idx: Some(10),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![simple_ret.clone()],
        },
        V6OpNode {
            name: String::from("stablehlo.reduce_scatter"),
            dict_attr_idx: None,
            prop_idx: Some(10),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![simple_ret],
        },
        V6OpNode {
            name: String::from("stablehlo.all_reduce"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.all_gather"),
            dict_attr_idx: None,
            prop_idx: Some(10),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.all_to_all"),
            dict_attr_idx: None,
            prop_idx: Some(10),
            result_types: vec![0],
            operands: vec![0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.convolution"),
            dict_attr_idx: None,
            prop_idx: Some(11),
            result_types: vec![0],
            operands: vec![0, 0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.convolution"),
            dict_attr_idx: None,
            prop_idx: Some(12),
            result_types: vec![0],
            operands: vec![0, 0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.convolution"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0],
            operands: vec![0, 0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.add"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![0, 0],
            operands: vec![0, 0],
            regions: vec![],
        },
        V6OpNode {
            name: String::from("stablehlo.nop"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![],
            operands: vec![],
            regions: vec![],
        },
    ];
    let mut ssa = vec![String::from("%arg0")];
    let mut tmp = 0_usize;
    let mut emitted = String::new();
    emit_v6_ops(&op_nodes, &tables, &mut ssa, &mut tmp, 2, &mut emitted);
    assert!(emitted.contains("stablehlo.convolution"));
    assert!(emitted.contains("stablehlo.reduce_scatter"));

    // `try_emit_mosaic_custom_call` error & full kernel paths
    let mut m_out = String::new();
    assert_eq!(
        try_emit_mosaic_custom_call(
            "no_body",
            &[],
            "",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut m_out
        ),
        None
    );
    assert_eq!(
        try_emit_mosaic_custom_call(
            "\"body\":123",
            &[],
            "",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut m_out
        ),
        None
    );
    assert_eq!(
        try_emit_mosaic_custom_call(
            "\"body\":\"unterminated",
            &[],
            "",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut m_out
        ),
        None
    );
    assert_eq!(
        try_emit_mosaic_custom_call(
            "\"body\":\"@@@\"",
            &[],
            "",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut m_out
        ),
        None
    );
    assert_eq!(
        try_emit_mosaic_custom_call(
            "\"body\":\"QUJD\"",
            &[],
            "",
            "tensor<4xf32>",
            "",
            &mut tmp,
            &mut m_out
        ),
        None
    );
}

/// Dialect specification tuple `(dialect_name, optional_inline_version, registered_op_names)` for test containers.
pub(super) type DialectTestSpec<'a> = (&'a str, Option<&'a [u8]>, &'a [&'a str]);

/// Attribute specification tuple `(dialect_idx, has_custom_encoding, raw_payload_bytes)` for test containers.
pub(super) type AttrTestSpec = (usize, bool, Vec<u8>);

/// Builds a valid `ML\xefR` bytecode container from high-level string/dialect/attr/type/IR/prop components.
///
/// # Arguments
///
/// * `ver` - MLIR bytecode container version (`0..=6`).
/// * `producer` - Producer header string (`"MLIR20"`, `"StableHLO_v1"`, etc.).
/// * `strings` - Section `0` string table entries.
/// * `dialects` - Section `1` dialect and registered op entries.
/// * `attrs` - Section `2`/`3` attribute entries.
/// * `types` - Section `2`/`3` type entries.
/// * `props` - Section `8` operation property varint vectors.
/// * `root_ir` - Section `4` serialized root operation bitstream.
/// * `align_s0` - Whether to emit Section `0` with explicit 4-byte `0xCB` alignment padding.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
pub(super) fn build_container(
    ver: u64,
    producer: &str,
    strings: &[&str],
    dialects: &[DialectTestSpec<'_>],
    attrs: &[AttrTestSpec],
    types: &[(usize, Vec<u8>)],
    props: &[Vec<u64>],
    root_ir: &[u8],
    align_s0: bool,
) -> Vec<u8> {
    let mut out = MLIR_BYTECODE_MAGIC.to_vec();
    out.extend(uv(ver));
    out.extend_from_slice(producer.as_bytes());
    out.push(0);

    // Section 0: Strings (reverse lengths, then concatenated bytes)
    let mut s0 = uv(strings.len() as u64);
    for s in strings.iter().rev() {
        s0.extend(uv((s.len() + 1) as u64));
    }
    for s in strings {
        s0.extend_from_slice(s.as_bytes());
        s0.push(0);
    }
    if align_s0 {
        let mut hdr = vec![0x80_u8];
        hdr.extend(uv(s0.len() as u64));
        hdr.extend(uv(4));
        while (out.len() + hdr.len()) % 4 != 0 {
            hdr.push(MLIR_ALIGNMENT_BYTE);
        }
        out.extend(hdr);
        out.extend(s0);
    } else {
        out.extend(build_section(0, &s0, None));
    }

    // Section 1: Dialects + ops
    let str_idx =
        |needle: &str| -> u64 { strings.iter().position(|&x| x == needle).unwrap_or(0) as u64 };
    let mut s1 = uv(dialects.len() as u64);
    let mut total_ops = 0_u64;
    for &(dname, dver, dops) in dialects {
        total_ops += dops.len() as u64;
        let si = str_idx(dname);
        if ver >= 1 {
            if let Some(vb) = dver {
                s1.extend(uv((si << 1) | 1));
                s1.extend(uv(vb.len() as u64));
                s1.extend_from_slice(vb);
            } else {
                s1.extend(uv(si << 1));
            }
        } else {
            s1.extend(uv(si));
        }
    }
    if ver >= 1 {
        s1.extend(uv(total_ops));
    }
    for (did, &(_dname, _dver, dops)) in dialects.iter().enumerate() {
        if dops.is_empty() {
            continue;
        }
        s1.extend(uv(did as u64));
        s1.extend(uv(dops.len() as u64));
        for &opn in dops {
            let oi = str_idx(opn);
            if ver >= 2 {
                s1.extend(uv(oi << 1));
            } else {
                s1.extend(uv(oi));
            }
        }
    }
    out.extend(build_section(1, &s1, None));

    // Section 2 & 3: AttrType & AttrTypeOffset
    let mut s2 = Vec::new();
    let mut s3 = uv(attrs.len() as u64);
    s3.extend(uv(types.len() as u64));
    for &(did, is_cust, ref bytes) in attrs {
        s3.extend(uv(did as u64));
        s3.extend(uv(1));
        s3.extend(uv(((bytes.len() as u64) << 1) | u64::from(is_cust)));
        s2.extend_from_slice(bytes);
    }
    for &(did, ref bytes) in types {
        s3.extend(uv(did as u64));
        s3.extend(uv(1));
        s3.extend(uv(((bytes.len() as u64) << 1) | 1));
        s2.extend_from_slice(bytes);
    }
    out.extend(build_section(2, &s2, None));
    out.extend(build_section(3, &s3, None));

    // Section 8: Properties
    if !props.is_empty() {
        let mut s8 = uv(props.len() as u64);
        for pv in props {
            let mut pbuf = Vec::new();
            for &x in pv {
                pbuf.extend(uv(x));
            }
            s8.extend(uv(pbuf.len() as u64));
            s8.extend(pbuf);
        }
        out.extend(build_section(8, &s8, None));
    }

    // Section 4: kIR
    let mut s4 = uv(0);
    s4.extend_from_slice(root_ir);
    out.extend(build_section(4, &s4, None));
    out
}
