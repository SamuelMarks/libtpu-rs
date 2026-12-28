//! Phase 4 final branch-completion sweep across `vhlo`, `parser`, `chlo`, and `hlo_bridge`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_final_branch_completion_sweep() {
    use crate::compiler::{
        AstBlock, AstBlockArg, AstFunction, AstRegion, AstResultType, ConvDimensionNumbersAttr,
        DenseElementsAttr, GatherDimensionNumbersAttr, MlirLocation, ScatterDimensionNumbersAttr,
        Visibility,
    };
    use crate::proto::{
        HloComputationProto, HloInstructionProto, LiteralProto, PaddingConfig,
        PaddingConfigDimension, ReplicaGroup, ShapeProto,
    };

    // 8. Final branch-completion sweep across vhlo, parser, chlo, and hlo_bridge
    let mut vw2 = DialectBytecodeWriter::new();
    VhloCustomAttr::ArrayV1(Vec::new()).encode(&mut vw2);
    VhloCustomAttr::OutputOperandAliasV1 {
        output_tuple_indices: vec![0],
        operand_index: 0,
        operand_tuple_indices: vec![1],
    }
    .encode(&mut vw2);
    let vw2_bytes = vw2.into_bytes();
    let mut vr2 = DialectBytecodeReader::new(&vw2_bytes, 2);
    if let Ok(a_empty) = VhloCustomAttr::decode(&mut vr2) {
        let _ = a_empty.to_mlir_attribute(&[], &[]);
    }
    let _ = VhloCustomAttr::decode(&mut vr2);

    let mut mosaic_in_shlo = AstModule {
        top_level_operations: vec![AstOperation {
            results: Vec::new(),
            dialect: DialectKind::TpuMosaic,
            mnemonic: String::from("wait_dma"),
            op_kind: AstOpKind::MosaicDmaWait,
            operands: Vec::new(),
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: BTreeMap::new(),
            signature: AstFunctionType::default(),
            location: None,
            span: TokenSpan::default(),
        }],
        ..AstModule::default()
    };
    assert!(downgrade_stablehlo_to_vhlo(&mosaic_in_shlo, VhloVersion::CURRENT).is_ok());
    mosaic_in_shlo.top_level_operations.clear();

    // parser.rs: `{ ... }`, `{- }`, `#- x #-}`, undefined `#loc_undef`, missing `dense_resource<miss>`, and generic `"stablehlo.constant"() {value = dense_resource<...>}` inside func.func
    let parser_br_src = r#"
        module @res_mod {
          func.func @main() -> tensor<2xf32> {
            %w = "stablehlo.constant"() {value = dense_resource<w_gen>} : () -> tensor<2xf32> loc(#loc_undef)
            %m = "stablehlo.constant"() {value = dense_resource<w_missing>} : () -> tensor<2xf32> loc(#loc_def)
            %s = stablehlo.add %w, %m : tensor<2xf32>
            func.return %s : tensor<2xf32>
          }
        }
        #loc_def = loc("a.py":1:1)
        {
          %t = stablehlo.constant dense<1.0> : tensor<2xf32>
        }
        {- }
        {-#
          #- x
          w_gen: "0x080000000000803f00000040"
        #-}
    "#;
    assert!(parse_mlir_ast_module(parser_br_src).is_ok());

    // Truncated list-closure error propagation lines in dialects.rs, builtin.rs, and vhlo.rs
    let mut tr_mesh = DialectBytecodeWriter::new();
    tr_mesh.write_varint(SdyAttrCode::MeshAttr as u64);
    tr_mesh.write_varint(1);
    assert!(
        SdyCustomAttr::decode(&mut DialectBytecodeReader::new(&tr_mesh.into_bytes(), 2)).is_err()
    );

    let mut tr_sh = DialectBytecodeWriter::new();
    tr_sh.write_varint(SdyAttrCode::TensorShardingAttr as u64);
    tr_sh.write_varint(0);
    tr_sh.write_varint(1);
    assert!(
        SdyCustomAttr::decode(&mut DialectBytecodeReader::new(&tr_sh.into_bytes(), 2)).is_err()
    );

    let mut tr_bdict = DialectBytecodeWriter::new();
    tr_bdict.write_varint(BuiltinAttrCode::DictionaryAttr as u64);
    tr_bdict.write_varint(1);
    assert!(
        BuiltinCustomAttr::decode(&mut DialectBytecodeReader::new(&tr_bdict.into_bytes(), 2))
            .is_err()
    );

    let mut trunc_vhlo_dict = DialectBytecodeWriter::new();
    trunc_vhlo_dict.write_varint(VhloAttrCode::DictionaryV1 as u64);
    trunc_vhlo_dict.write_varint(1);
    assert!(
        VhloCustomAttr::decode(&mut DialectBytecodeReader::new(
            &trunc_vhlo_dict.into_bytes(),
            2
        ))
        .is_err()
    );

    // chlo.rs: Scalar(F32) erf (emit_splat_constant `_ => None`) and 0-D RankedTensor top_k (`rt.dims.is_empty()`)
    let mut chlo_0d = AstModule {
        top_level_operations: vec![
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%e0"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("erf"),
                op_kind: AstOpKind::ChloDecomposable(String::from("erf")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: BTreeMap::new(),
                signature: AstFunctionType {
                    inputs: vec![MlirType::Scalar(ElementType::F32)],
                    results: vec![MlirType::Scalar(ElementType::F32)],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%tk0"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("top_k"),
                op_kind: AstOpKind::ChloDecomposable(String::from("top_k")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: BTreeMap::new(),
                signature: AstFunctionType {
                    inputs: vec![MlirType::RankedTensor(RankedTensorType {
                        dims: Vec::new(),
                        element_type: ElementType::F32,
                        encoding: None,
                        layout: None,
                    })],
                    results: Vec::new(),
                },
                location: None,
                span: TokenSpan::default(),
            },
        ],
        ..AstModule::default()
    };
    decompose_chlo_module(&mut chlo_0d);

    // hlo_bridge.rs: verifier valid & non-ranked branches
    assert!(!are_dimensions_compatible(
        DimensionSize::Static(-1),
        DimensionSize::Bounded(8)
    ));
    let rt_1d = RankedTensorType {
        dims: vec![DimensionSize::Static(4)],
        element_type: ElementType::F32,
        encoding: None,
        layout: None,
    };
    let rt_2d = RankedTensorType {
        dims: vec![DimensionSize::Static(2), DimensionSize::Static(2)],
        element_type: ElementType::F32,
        encoding: None,
        layout: None,
    };
    assert!(!are_tensor_shapes_compatible(&rt_1d, &rt_2d));
    let t_1d = MlirType::RankedTensor(rt_1d);
    let t_2d = MlirType::RankedTensor(rt_2d);
    let t_pred_1d = MlirType::RankedTensor(RankedTensorType {
        dims: vec![DimensionSize::Static(4)],
        element_type: ElementType::Pred,
        encoding: None,
        layout: None,
    });

    let mk_v = |dialect: DialectKind,
                mnemonic: &str,
                op_kind: AstOpKind,
                n_opnds: usize,
                inputs: Vec<MlirType>,
                results: Vec<MlirType>,
                attrs: BTreeMap<String, MlirAttribute>| AstOperation {
        results: Vec::new(),
        dialect,
        mnemonic: String::from(mnemonic),
        op_kind,
        operands: (0..n_opnds)
            .map(|i| AstOperand {
                name: format!("%x{i}"),
                result_index: None,
                span: TokenSpan::default(),
            })
            .collect(),
        regions: Vec::new(),
        successors: Vec::new(),
        attributes: attrs,
        signature: AstFunctionType { inputs, results },
        location: None,
        span: TokenSpan::default(),
    };

    // MosaicDmaStart >= 2 operands
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::TpuMosaic,
            "enqueue_dma",
            AstOpKind::MosaicDmaStart,
            2,
            Vec::new(),
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );
    // DotGeneralF32: scalar inputs, missing attr, contracting len mismatch, valid
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "dot_general",
            AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
            2,
            vec![MlirType::Scalar(ElementType::F32)],
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "dot_general",
            AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
            2,
            vec![t_2d.clone(), t_2d.clone()],
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );
    let mut bad_c_len = BTreeMap::new();
    bad_c_len.insert(
        String::from("dot_dimension_numbers"),
        MlirAttribute::DotDimensionNumbers(DotDimensionNumbersAttr {
            lhs_batching_dimensions: Vec::new(),
            rhs_batching_dimensions: Vec::new(),
            lhs_contracting_dimensions: vec![0, 1],
            rhs_contracting_dimensions: vec![0],
        }),
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "dot_general",
            AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
            2,
            vec![t_2d.clone(), t_2d.clone()],
            Vec::new(),
            bad_c_len
        ))
        .is_err()
    );
    let mut ok_dot = BTreeMap::new();
    ok_dot.insert(
        String::from("dot_dimension_numbers"),
        MlirAttribute::DotDimensionNumbers(DotDimensionNumbersAttr {
            lhs_batching_dimensions: vec![0],
            rhs_batching_dimensions: vec![0],
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![1],
        }),
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "dot_general",
            AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
            2,
            vec![t_2d.clone(), t_2d.clone()],
            Vec::new(),
            ok_dot
        ))
        .is_ok()
    );
    let t_dyn_2d = MlirType::RankedTensor(RankedTensorType {
        dims: vec![DimensionSize::Dynamic, DimensionSize::Static(2)],
        element_type: ElementType::F32,
        encoding: None,
        layout: None,
    });
    let mut ok_dyn_dot = BTreeMap::new();
    ok_dyn_dot.insert(
        String::from("dot_dimension_numbers"),
        MlirAttribute::DotDimensionNumbers(DotDimensionNumbersAttr {
            lhs_batching_dimensions: vec![0],
            rhs_batching_dimensions: vec![0],
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![1],
        }),
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "dot_general",
            AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
            2,
            vec![t_dyn_2d.clone(), t_dyn_2d],
            vec![MlirType::RankedTensor(RankedTensorType {
                dims: vec![DimensionSize::Dynamic],
                element_type: ElementType::F32,
                encoding: None,
                layout: None,
            })],
            ok_dyn_dot
        ))
        .is_ok()
    );

    // reshape: valid static volumes & empty inputs
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "reshape",
            AstOpKind::HardwareOp(TpuOpCode::Reshape),
            1,
            vec![t_2d.clone()],
            vec![t_1d.clone()],
            BTreeMap::new()
        ))
        .is_ok()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "reshape",
            AstOpKind::HardwareOp(TpuOpCode::Reshape),
            1,
            Vec::new(),
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );

    // transpose: empty inputs, missing attr, empty perm, perm len mismatch, valid perm
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "transpose",
            AstOpKind::HardwareOp(TpuOpCode::Transpose),
            1,
            Vec::new(),
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "transpose",
            AstOpKind::HardwareOp(TpuOpCode::Transpose),
            1,
            vec![t_2d.clone()],
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );
    for (perm, ok) in [(vec![], true), (vec![0], false), (vec![1, 0], true)] {
        let mut pa = BTreeMap::new();
        pa.insert(
            String::from("permutation"),
            MlirAttribute::DenseI64Array(perm),
        );
        assert_eq!(
            verify_operation_static_and_dynamic_types(&mk_v(
                DialectKind::StableHlo,
                "transpose",
                AstOpKind::HardwareOp(TpuOpCode::Transpose),
                1,
                vec![t_2d.clone()],
                Vec::new(),
                pa
            ))
            .is_ok(),
            ok
        );
    }

    // slice valid
    let mut sl_ok = BTreeMap::new();
    sl_ok.insert(
        String::from("start_indices"),
        MlirAttribute::DenseI64Array(vec![0]),
    );
    sl_ok.insert(
        String::from("limit_indices"),
        MlirAttribute::DenseI64Array(vec![2]),
    );
    sl_ok.insert(
        String::from("strides"),
        MlirAttribute::DenseI64Array(vec![1]),
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "slice",
            AstOpKind::HardwareOp(TpuOpCode::Slice),
            1,
            Vec::new(),
            Vec::new(),
            sl_ok
        ))
        .is_ok()
    );

    // concatenate: missing dim, empty inputs, scalar second input, valid matching shapes
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "concatenate",
            AstOpKind::HardwareOp(TpuOpCode::Concatenate),
            2,
            vec![t_2d.clone()],
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );
    let mut cat0 = BTreeMap::new();
    cat0.insert(
        String::from("dimension"),
        MlirAttribute::Integer { value: 0, ty: None },
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "concatenate",
            AstOpKind::HardwareOp(TpuOpCode::Concatenate),
            0,
            Vec::new(),
            Vec::new(),
            cat0.clone()
        ))
        .is_ok()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "concatenate",
            AstOpKind::HardwareOp(TpuOpCode::Concatenate),
            2,
            vec![t_2d.clone(), MlirType::Scalar(ElementType::F32), t_2d],
            Vec::new(),
            cat0
        ))
        .is_ok()
    );

    // select: empty inputs & valid [Pred, F32, F32]
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "select",
            AstOpKind::HardwareOp(TpuOpCode::Select),
            3,
            Vec::new(),
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "select",
            AstOpKind::HardwareOp(TpuOpCode::Select),
            3,
            vec![t_pred_1d, t_1d.clone(), t_1d.clone()],
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );

    // get_tuple_element: non-tuple input & valid index 0
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "get_tuple_element",
            AstOpKind::GetTupleElement { index: 0 },
            1,
            vec![t_1d.clone()],
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_v(
            DialectKind::StableHlo,
            "get_tuple_element",
            AstOpKind::GetTupleElement { index: 0 },
            1,
            vec![MlirType::Tuple(vec![t_1d.clone()])],
            Vec::new(),
            BTreeMap::new()
        ))
        .is_ok()
    );

    // Empty tuple ShapeProto & non-Tuple element_type with non-empty tuple_shapes
    let empty_tup_sp = ShapeProto {
        element_type: i32::from(ElementType::Tuple),
        tuple_shapes: Vec::new(),
        ..ShapeProto::default()
    };
    assert_eq!(
        xla_shape_proto_to_mlir_type(&empty_tup_sp),
        MlirType::Tuple(Vec::new())
    );
    let implicit_tup_sp = ShapeProto {
        element_type: 0,
        tuple_shapes: vec![ShapeProto {
            element_type: i32::from(ElementType::F32),
            dimensions: vec![2],
            ..ShapeProto::default()
        }],
        ..ShapeProto::default()
    };
    assert!(matches!(
        xla_shape_proto_to_mlir_type(&implicit_tup_sp),
        MlirType::Tuple(_)
    ));

    // HloModuleProto edge cases: void return, empty region, missing callee, 0-result op, fallback operand#9, 1-elem & 2-elem raw_bytes constant, Token literal, [true, false] preds, empty gather_slice_sizes, iota dim, bad compare strings, empty computation
    let mut edge_fn_ops = Vec::new();
    let mut c2_raw = Vec::new();
    c2_raw.extend_from_slice(&1.0_f32.to_le_bytes());
    c2_raw.extend_from_slice(&2.0_f32.to_le_bytes());
    let mut c2_attrs = BTreeMap::new();
    c2_attrs.insert(
        String::from("value"),
        MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64: vec![1.0, 2.0],
            raw_bytes: Some(c2_raw),
            is_splat: false,
            tensor_type: Some(RankedTensorType {
                dims: vec![DimensionSize::Static(2)],
                element_type: ElementType::F32,
                encoding: None,
                layout: None,
            }),
        }),
    );
    edge_fn_ops.push(AstOperation {
        results: vec![AstOpResult {
            name: String::from("%c2"),
            count: 1,
        }],
        dialect: DialectKind::StableHlo,
        mnemonic: String::from("constant"),
        op_kind: AstOpKind::HardwareOp(TpuOpCode::Constant),
        operands: Vec::new(),
        regions: Vec::new(),
        successors: Vec::new(),
        attributes: c2_attrs,
        signature: AstFunctionType::default(),
        location: None,
        span: TokenSpan::default(),
    });
    // 1-elem constant
    let mut c1_attrs = BTreeMap::new();
    c1_attrs.insert(
        String::from("value"),
        MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64: vec![1.0],
            raw_bytes: None,
            is_splat: false,
            tensor_type: Some(RankedTensorType {
                dims: vec![DimensionSize::Static(1)],
                element_type: ElementType::F32,
                encoding: None,
                layout: None,
            }),
        }),
    );
    edge_fn_ops.push(AstOperation {
        results: vec![AstOpResult {
            name: String::from("%c1"),
            count: 1,
        }],
        dialect: DialectKind::StableHlo,
        mnemonic: String::from("constant"),
        op_kind: AstOpKind::HardwareOp(TpuOpCode::Constant),
        operands: Vec::new(),
        regions: Vec::new(),
        successors: Vec::new(),
        attributes: c1_attrs,
        signature: AstFunctionType::default(),
        location: None,
        span: TokenSpan::default(),
    });
    // Op with empty signature.results inferring type from %p0, operand with result_index Some(9) falling back to %p0, empty region, missing @callee, custom_call mnemonic, 0 results
    let mut call_miss = BTreeMap::new();
    call_miss.insert(
        String::from("callee"),
        MlirAttribute::SymbolRef(vec![String::from("missing_fn")]),
    );
    call_miss.insert(
        String::from("dot_dimension_numbers"),
        MlirAttribute::Bool(false),
    );
    call_miss.insert(
        String::from("dimension_numbers"),
        MlirAttribute::Bool(false),
    );
    edge_fn_ops.push(AstOperation {
        results: Vec::new(),
        dialect: DialectKind::StableHlo,
        mnemonic: String::from("custom_call"),
        op_kind: AstOpKind::HardwareOp(TpuOpCode::CustomCall),
        operands: vec![AstOperand {
            name: String::from("%p0"),
            result_index: Some(9),
            span: TokenSpan::default(),
        }],
        regions: vec![AstRegion {
            blocks: Vec::new(),
            span: TokenSpan::default(),
        }],
        successors: Vec::new(),
        attributes: call_miss,
        signature: AstFunctionType::default(),
        location: None,
        span: TokenSpan::default(),
    });
    // Void return
    edge_fn_ops.push(AstOperation {
        results: Vec::new(),
        dialect: DialectKind::Func,
        mnemonic: String::from("return"),
        op_kind: AstOpKind::Return,
        operands: Vec::new(),
        regions: Vec::new(),
        successors: Vec::new(),
        attributes: BTreeMap::new(),
        signature: AstFunctionType::default(),
        location: None,
        span: TokenSpan::default(),
    });

    let mut both_mod = AstModule {
        name: Some(String::from("both")),
        hlo_computations: vec![HloComputationAst {
            name: String::from("c"),
            is_entry: true,
            header_params: Vec::new(),
            header_return_type: None,
            instructions: Vec::new(),
            span: TokenSpan::default(),
        }],
        functions: vec![AstFunction {
            name: String::from("main"),
            visibility: Visibility::Public,
            arguments: vec![AstBlockArg {
                ssa_name: String::from("%p0"),
                ty: t_1d,
                attrs: BTreeMap::new(),
                location: None,
            }],
            results: Vec::new(),
            function_attrs: BTreeMap::new(),
            body: AstRegion {
                blocks: vec![AstBlock {
                    label: None,
                    arguments: Vec::new(),
                    operations: edge_fn_ops,
                    span: TokenSpan::default(),
                }],
                span: TokenSpan::default(),
            },
            span: TokenSpan::default(),
        }],
        ..AstModule::default()
    };
    if let Ok(mut bp) = stablehlo_to_hlo_module_proto(&both_mod) {
        bp.computations.push(HloComputationProto {
            id: 500,
            name: String::from("empty_c"),
            instructions: Vec::new(),
            root_id: 0,
            ..HloComputationProto::default()
        });
        bp.computations.push(HloComputationProto {
            id: 501,
            name: String::from("edge_decode"),
            instructions: vec![
                HloInstructionProto {
                    id: 601,
                    name: String::from("tok_c"),
                    opcode: String::from("constant"),
                    shape: Some(ShapeProto {
                        element_type: i32::from(ElementType::Token),
                        ..ShapeProto::default()
                    }),
                    literal: Some(LiteralProto {
                        shape: Some(ShapeProto {
                            element_type: i32::from(ElementType::Token),
                            ..ShapeProto::default()
                        }),
                        preds: vec![true, false],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 602,
                    name: String::from("io"),
                    opcode: String::from("iota"),
                    dimensions: vec![0],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 603,
                    name: String::from("ga_no_sl"),
                    opcode: String::from("gather"),
                    gather_dimension_numbers: Some(crate::proto::GatherDimensionNumbers::default()),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 604,
                    name: String::from("bad_cmp"),
                    opcode: String::from("compare"),
                    comparison_direction: String::from("INVALID"),
                    comparison_type: String::from("INVALID"),
                    called_computation_ids: vec![999_999],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 605,
                    name: String::from("call_empty"),
                    opcode: String::from("call"),
                    called_computation_ids: Vec::new(),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 606,
                    name: String::from("call_bad"),
                    opcode: String::from("call"),
                    called_computation_ids: vec![999_999],
                    ..HloInstructionProto::default()
                },
            ],
            root_id: 606,
            ..HloComputationProto::default()
        });
        assert!(hlo_module_proto_to_stablehlo(&bp).is_ok());
    }
    both_mod.functions.clear();
}
