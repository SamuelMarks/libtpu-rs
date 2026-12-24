//! Phase 4 branch coverage tests for dialects, builtin, bytecode alignment, and bridge ops.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_remaining_edge_cases_and_100pct_branches() {
    use crate::compiler::{
        AstBlock, AstBlockArg, AstFunction, AstRegion, AstResultType, ConvDimensionNumbersAttr,
        DenseElementsAttr, GatherDimensionNumbersAttr, MlirLocation, ScatterDimensionNumbersAttr,
        Visibility,
    };
    use crate::proto::{
        HloComputationProto, HloInstructionProto, LiteralProto, PaddingConfig,
        PaddingConfigDimension, ReplicaGroup, ShapeProto,
    };

    // 1. dialects.rs: unreduced_axis_indices, lookup_str fallback, and non-sharding in TensorShardingPerValue
    let mut dw = DialectBytecodeWriter::new();
    let ts_unred = SdyCustomAttr::TensorSharding {
        mesh_name_string_idx: 99,
        dim_shardings: Vec::new(),
        replicated_axis_indices: Vec::new(),
        unreduced_axis_indices: vec![98],
    };
    ts_unred.encode(&mut dw);
    let spv = SdyCustomAttr::TensorShardingPerValue(vec![0, 99]);
    spv.encode(&mut dw);
    let d_bytes = dw.into_bytes();
    let mut dr = DialectBytecodeReader::new(&d_bytes, 2);
    if let Ok(dec_ts) = SdyCustomAttr::decode(&mut dr) {
        let attr0 = dec_ts.to_mlir_attribute(&[], &[MlirAttribute::Bool(false)]);
        if let Ok(dec_spv) = SdyCustomAttr::decode(&mut dr) {
            let _ = dec_spv.to_mlir_attribute(&[], &[MlirAttribute::Bool(false), attr0]);
        }
    }

    // 2. builtin.rs: remaining fallback branches
    let b_types = vec![
        MlirType::Scalar(ElementType::Pred),
        MlirType::Scalar(ElementType::S32),
    ];
    let b_attrs = vec![
        MlirAttribute::Bool(false),
        MlirAttribute::Array(vec![
            MlirAttribute::Integer { value: 8, ty: None },
            MlirAttribute::Integer {
                value: -1,
                ty: None,
            },
        ]),
    ];
    let _ = BuiltinCustomType::MemRef {
        memory_space_attr_idx: Some(0),
        shape: vec![4],
        element_type_idx: 1,
        layout_attr_idx: None,
    }
    .to_mlir_type(&b_types, &b_attrs);
    let _ = BuiltinCustomType::RankedTensor {
        encoding_attr_idx: Some(999),
        shape: vec![4],
        element_type_idx: 1,
    }
    .to_mlir_type(&b_types, &b_attrs);
    let _ = BuiltinCustomType::RankedTensor {
        encoding_attr_idx: Some(1),
        shape: vec![4, -1],
        element_type_idx: 1,
    }
    .to_mlir_type(&b_types, &b_attrs);
    let _ = BuiltinCustomAttr::String {
        string_idx: 99,
        type_idx: None,
    }
    .to_mlir_attribute(&[], &b_types, &b_attrs, &[]);
    let _ = BuiltinCustomAttr::CallSiteLoc {
        callee_loc_idx: 99,
        caller_loc_idx: 98,
    }
    .to_mlir_attribute(&[], &b_types, &b_attrs, &[]);
    let _ = BuiltinCustomAttr::Dictionary(vec![(0, 999)]).to_mlir_attribute(
        &[],
        &b_types,
        &b_attrs,
        &[],
    );
    let _ = BuiltinCustomAttr::Integer {
        type_idx: 0,
        bit_width: 8,
        value: 1,
    }
    .to_mlir_attribute(&[], &b_types, &b_attrs, &[]);
    let _ = BuiltinCustomAttr::DenseResourceElements {
        shaped_type_idx: 0,
        resource_handle_idx: 99,
    }
    .to_mlir_attribute(&[], &b_types, &b_attrs, &[]);
    let _ = BuiltinCustomAttr::SparseElements {
        shaped_type_idx: 0,
        indices_attr_idx: 99,
        values_attr_idx: 98,
    }
    .to_mlir_attribute(&[], &b_types, &b_attrs, &[]);

    // 3. mlir_bytecode.rs: reconcile_binary_attr_type_entries & non-pow2 / <=1 section alignment
    let mut c1 = DialectBytecodeWriter::new();
    c1.write_bytes(MLIR_BYTECODE_MAGIC);
    c1.write_varint(6);
    c1.write_nul_string("p");
    // Section 3 without Section 2
    c1.write_section(3, None, &encode_prefix_varint(1));
    assert!(MlirBytecodeHeader::decode(&c1.into_bytes()).is_ok());

    let mut c2 = DialectBytecodeWriter::new();
    c2.write_bytes(MLIR_BYTECODE_MAGIC);
    c2.write_varint(6);
    c2.write_nul_string("p");
    // Section 2 with invalid binary tag [0x00] and Section 3 with offset [0, 1], plus manual align=1 and align=3 sections
    c2.write_section(2, None, &[0x00]);
    let mut sec3_zero = encode_prefix_varint(0);
    sec3_zero.extend_from_slice(&encode_prefix_varint(1));
    c2.write_section(3, None, &sec3_zero);
    // Manual section header with has_align=true and align=1, and has_align=true and align=3
    c2.write_byte(0x80);
    c2.write_varint(0);
    c2.write_varint(1);
    c2.write_byte(0x80);
    c2.write_varint(0);
    c2.write_varint(3);
    assert!(MlirBytecodeHeader::decode(&c2.into_bytes()).is_ok());

    // 4. vhlo.rs: downgrade & upgrade with nested regions, top-level ops, unknown _v1/_v2 ops, and Section-7 edge cases
    let _ = VhloCustomType::RankedTensorV1 {
        encoding_attr_idx: Some(99),
        shape: vec![4],
        element_type_idx: 0,
    }
    .to_mlir_type(&b_types, &[]);
    let _ = VhloCustomType::RankedTensorV1 {
        encoding_attr_idx: Some(0),
        shape: vec![4, -1],
        element_type_idx: 0,
    }
    .to_mlir_type(&b_types, &[MlirAttribute::DenseI64Array(vec![8, -1])]);
    let _ = VhloCustomAttr::DictionaryV1(vec![(99, 99)]).to_mlir_attribute(&b_types, &[]);

    let nested_shlo = r#"
        module @vhlo_nested {
          func.func @main(%x: tensor<2x2xf32>, %z: tensor<f32>) -> tensor<2xf32> {
            %r = "stablehlo.reduce"(%x, %z) ({
            ^bb0(%a: tensor<f32>, %b: tensor<f32>):
              %s = stablehlo.add %a, %b : tensor<f32>
              stablehlo.return %s : tensor<f32>
            }) {dimensions = array<i64: 1>} : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
            func.return %r : tensor<2xf32>
          }
        }
    "#;
    if let Ok(mut m) = parse_mlir_ast_module(nested_shlo) {
        m.top_level_operations.push(AstOperation {
            results: Vec::new(),
            dialect: DialectKind::StableHlo,
            mnemonic: String::from("abs"),
            op_kind: AstOpKind::HardwareOp(TpuOpCode::Abs),
            operands: Vec::new(),
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: BTreeMap::new(),
            signature: AstFunctionType::default(),
            location: None,
            span: TokenSpan::default(),
        });
        if let Ok(mut down) = downgrade_stablehlo_to_vhlo(&m, VhloVersion::CURRENT) {
            down.top_level_operations.push(AstOperation {
                results: Vec::new(),
                dialect: DialectKind::Vhlo,
                mnemonic: String::from("mystery_v1"),
                op_kind: AstOpKind::HardwareOp(TpuOpCode::Abs),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: BTreeMap::new(),
                signature: AstFunctionType::default(),
                location: None,
                span: TokenSpan::default(),
            });
            down.top_level_operations.push(AstOperation {
                results: Vec::new(),
                dialect: DialectKind::Vhlo,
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
            assert!(upgrade_vhlo_to_stablehlo(&mut down).is_ok());
        }
        // Portable artifact without Section 7, truncated Section 7, & unsupported Section 7 (0.5.0)
        let trunc_sec7 = MlirBytecodeHeader::encode_from_ast(&m, 6);
        assert!(deserialize_portable_vhlo_artifact(&trunc_sec7).is_err());
        let no_sec7 = MlirBytecodeEncoder::new("p").encode_to_bytes();
        assert!(deserialize_portable_vhlo_artifact(&no_sec7).is_ok());
        let bad_sec7 = MlirBytecodeHeader::encode_portable_vhlo_ast(&m, VhloVersion::new(0, 5, 0));
        assert!(deserialize_portable_vhlo_artifact(&bad_sec7).is_err());
    }

    // 5. parser.rs: cyclic #loc, block-arg #loc, missing dense_resource, short/large-align hex blobs, slice without stride, nested [[0]]
    let edge_mlir = r#"
        vhlo.func_v1 @bare_vhlo(%x: tensor<?x?xf32, #stablehlo.bounds<0, abc>>) -> tensor<2xf32> {
          %sl = stablehlo.slice %x [0:2, 0:1] : (tensor<4x2xf32>) -> tensor<2x1xf32>
          %ld = vector.load %x[[0]] : memref<4xf32>, vector<4xf32>
          %miss = stablehlo.constant dense_resource<missing_key> : tensor<2xf32>
          %r = "stablehlo.all_reduce"(%miss) ({
          ^bb0(%ba: tensor<f32> loc(#loc_cyc), %bb: tensor<f32>):
            %s = stablehlo.add %ba, %bb : tensor<f32>
            stablehlo.return %s : tensor<f32>
          }) : (tensor<2xf32>) -> tensor<2xf32>
          func.return %r : tensor<2xf32>
        }
        #loc_cyc = loc(#loc_cyc)
    "#;
    assert!(parse_mlir_ast_module(edge_mlir).is_ok());

    let res_only_mlir = r#"
        %0 = "stablehlo.all_reduce"() ({
        ^bb0(%a: f32):
          stablehlo.return %a : f32
        }) : () -> f32 loc("top.py":1:1)
        {-# dialect_resources: { builtin: { s: "0x1122", big_align: "0x0020000011223344" } } #-}
    "#;
    assert!(parse_mlir_ast_module(res_only_mlir).is_ok());
    assert!(
        parse_mlir_ast_module("{-# dialect_resources: { builtin: { unclosed: \"0x1122\" } ")
            .is_err()
            || parse_mlir_ast_module("{-# unclosed").is_ok()
    );

    // 6. chlo.rs: scalar broadcast fallback, mismatched explicit_bcast_dims, scalar select/conj/ragged_dot/constant variants
    let scalar_f32 = MlirType::Scalar(ElementType::F32);
    let r3_f32 = MlirType::RankedTensor(RankedTensorType {
        dims: vec![
            DimensionSize::Static(2),
            DimensionSize::Static(2),
            DimensionSize::Static(2),
        ],
        element_type: ElementType::F32,
        encoding: None,
        layout: None,
    });
    let mut chlo_edge = AstModule {
        top_level_operations: vec![
            AstOperation {
                results: Vec::new(),
                dialect: DialectKind::Chlo,
                mnemonic: String::from("broadcast_add"),
                op_kind: AstOpKind::ChloDecomposable(String::from("broadcast_add")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: {
                    let mut m = BTreeMap::new();
                    m.insert(
                        String::from("broadcast_dimensions"),
                        MlirAttribute::DenseI64Array(vec![0, 1, 2]),
                    );
                    m
                },
                signature: AstFunctionType {
                    inputs: vec![
                        MlirType::RankedTensor(RankedTensorType {
                            dims: vec![DimensionSize::Static(2)],
                            element_type: ElementType::F32,
                            encoding: None,
                            layout: None,
                        }),
                        scalar_f32.clone(),
                    ],
                    results: vec![r3_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%sc"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("broadcast_compare"),
                op_kind: AstOpKind::ChloDecomposable(String::from("broadcast_compare")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: BTreeMap::new(),
                signature: AstFunctionType {
                    inputs: vec![scalar_f32.clone()],
                    results: vec![scalar_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%ss"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("broadcast_select"),
                op_kind: AstOpKind::ChloDecomposable(String::from("broadcast_select")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: BTreeMap::new(),
                signature: AstFunctionType {
                    inputs: vec![scalar_f32.clone()],
                    results: vec![scalar_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%cj_s"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("conj"),
                op_kind: AstOpKind::ChloDecomposable(String::from("conj")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: BTreeMap::new(),
                signature: AstFunctionType {
                    inputs: vec![scalar_f32.clone()],
                    results: vec![scalar_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%tk_s"),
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
                    inputs: vec![scalar_f32.clone()],
                    results: Vec::new(),
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%rd1"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("ragged_dot"),
                op_kind: AstOpKind::ChloDecomposable(String::from("ragged_dot")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: {
                    let mut m = BTreeMap::new();
                    m.insert(
                        String::from("dot_dimension_numbers"),
                        MlirAttribute::DotDimensionNumbers(DotDimensionNumbersAttr {
                            lhs_batching_dimensions: Vec::new(),
                            rhs_batching_dimensions: Vec::new(),
                            lhs_contracting_dimensions: vec![1],
                            rhs_contracting_dimensions: vec![0],
                        }),
                    );
                    m
                },
                signature: AstFunctionType {
                    inputs: vec![scalar_f32.clone(), r3_f32.clone()],
                    results: vec![scalar_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%rd2"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("ragged_dot"),
                op_kind: AstOpKind::ChloDecomposable(String::from("ragged_dot")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: {
                    let mut m = BTreeMap::new();
                    m.insert(
                        String::from("dot_dimension_numbers"),
                        MlirAttribute::Bool(false),
                    );
                    m
                },
                signature: AstFunctionType {
                    inputs: vec![scalar_f32.clone(), r3_f32],
                    results: vec![scalar_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%cf"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("constant"),
                op_kind: AstOpKind::ChloDecomposable(String::from("constant")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: {
                    let mut m = BTreeMap::new();
                    m.insert(
                        String::from("value"),
                        MlirAttribute::Float {
                            value: 3.0,
                            ty: None,
                        },
                    );
                    m
                },
                signature: AstFunctionType {
                    inputs: Vec::new(),
                    results: vec![scalar_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%ci"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("constant_like"),
                op_kind: AstOpKind::ChloDecomposable(String::from("constant_like")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: {
                    let mut m = BTreeMap::new();
                    m.insert(
                        String::from("value"),
                        MlirAttribute::Integer { value: 5, ty: None },
                    );
                    m
                },
                signature: AstFunctionType {
                    inputs: Vec::new(),
                    results: vec![scalar_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
            AstOperation {
                results: vec![AstOpResult {
                    name: String::from("%cb"),
                    count: 1,
                }],
                dialect: DialectKind::Chlo,
                mnemonic: String::from("constant"),
                op_kind: AstOpKind::ChloDecomposable(String::from("constant")),
                operands: Vec::new(),
                regions: Vec::new(),
                successors: Vec::new(),
                attributes: {
                    let mut m = BTreeMap::new();
                    m.insert(String::from("value"), MlirAttribute::Bool(true));
                    m
                },
                signature: AstFunctionType {
                    inputs: Vec::new(),
                    results: vec![scalar_f32.clone()],
                },
                location: None,
                span: TokenSpan::default(),
            },
        ],
        ..AstModule::default()
    };
    decompose_chlo_module(&mut chlo_edge);

    // 7. hlo_parser.rs & hlo_bridge.rs: empty hlo_ast_to_proto, dynamic reshape, conv/gather/scatter/pad/gte/custom-call/multi-result bridge
    let empty_hp = hlo_ast_to_proto(&AstModule::default());
    assert_eq!(empty_hp.computations.len(), 0);

    let t2x2 = MlirType::RankedTensor(RankedTensorType {
        dims: vec![DimensionSize::Static(2), DimensionSize::Static(2)],
        element_type: ElementType::F32,
        encoding: None,
        layout: None,
    });
    let tdyn = MlirType::RankedTensor(RankedTensorType {
        dims: vec![DimensionSize::Dynamic, DimensionSize::Static(2)],
        element_type: ElementType::F32,
        encoding: None,
        layout: None,
    });
    // Verifier valid dynamic reshape & transpose empty perm & valid select & valid GTE
    let dyn_reshape = AstOperation {
        results: vec![AstOpResult {
            name: String::from("%dr"),
            count: 1,
        }],
        dialect: DialectKind::StableHlo,
        mnemonic: String::from("reshape"),
        op_kind: AstOpKind::HardwareOp(TpuOpCode::Reshape),
        operands: vec![AstOperand {
            name: String::from("%x"),
            result_index: None,
            span: TokenSpan::default(),
        }],
        regions: Vec::new(),
        successors: Vec::new(),
        attributes: BTreeMap::new(),
        signature: AstFunctionType {
            inputs: vec![tdyn],
            results: vec![t2x2.clone()],
        },
        location: None,
        span: TokenSpan::default(),
    };
    assert!(verify_operation_static_and_dynamic_types(&dyn_reshape).is_ok());

    // Build an AstModule exercising conv, gather, scatter, dot, pad, transpose, concatenate, gte, sdy.reshard, custom_call, multi-result, splat literal, comparison types
    let mut rich_ops = Vec::new();
    let push_op = |ops: &mut Vec<AstOperation>,
                   res: Vec<AstOpResult>,
                   dialect: DialectKind,
                   mnemonic: &str,
                   op_kind: AstOpKind,
                   operands: Vec<AstOperand>,
                   attrs: BTreeMap<String, MlirAttribute>,
                   sig: AstFunctionType| {
        ops.push(AstOperation {
            results: res,
            dialect,
            mnemonic: String::from(mnemonic),
            op_kind,
            operands,
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: attrs,
            signature: sig,
            location: Some(MlirLocation::Unknown),
            span: TokenSpan::default(),
        });
    };
    let arg_opnd = AstOperand {
        name: String::from("%p0"),
        result_index: None,
        span: TokenSpan::default(),
    };

    // Splat DenseElements without raw_bytes
    let mut splat_attrs = BTreeMap::new();
    splat_attrs.insert(
        String::from("value"),
        MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64: vec![3.5],
            raw_bytes: None,
            is_splat: true,
            tensor_type: Some(RankedTensorType {
                dims: vec![DimensionSize::Static(2), DimensionSize::Static(2)],
                element_type: ElementType::F32,
                encoding: None,
                layout: None,
            }),
        }),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%splat"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "constant",
        AstOpKind::HardwareOp(TpuOpCode::Constant),
        Vec::new(),
        splat_attrs,
        AstFunctionType {
            inputs: Vec::new(),
            results: vec![t2x2.clone()],
        },
    );

    // Non-DenseElements constant attribute (hits `_ => None`)
    let mut non_de_attrs = BTreeMap::new();
    non_de_attrs.insert(String::from("value"), MlirAttribute::Bool(true));
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%non_de"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "constant",
        AstOpKind::HardwareOp(TpuOpCode::Constant),
        Vec::new(),
        non_de_attrs,
        AstFunctionType {
            inputs: Vec::new(),
            results: vec![t2x2.clone()],
        },
    );

    // dot (2D shorthand) and dot_general with explicit DotDimensionNumbersAttr
    let mut dg_attrs = BTreeMap::new();
    dg_attrs.insert(
        String::from("dot_dimension_numbers"),
        MlirAttribute::DotDimensionNumbers(DotDimensionNumbersAttr {
            lhs_batching_dimensions: Vec::new(),
            rhs_batching_dimensions: Vec::new(),
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![0],
        }),
    );
    dg_attrs.insert(
        String::from("mhlo.sharding"),
        MlirAttribute::String(String::from("{replicated}")),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%dg"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "dot_general",
        AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
        vec![arg_opnd.clone(), arg_opnd.clone()],
        dg_attrs,
        AstFunctionType {
            inputs: vec![t2x2.clone(), t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%d2"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "dot",
        AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
        vec![arg_opnd.clone(), arg_opnd.clone()],
        BTreeMap::new(),
        AstFunctionType {
            inputs: vec![t2x2.clone(), t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    // convolution
    let mut conv_attrs = BTreeMap::new();
    conv_attrs.insert(
        String::from("dimension_numbers"),
        MlirAttribute::ConvDimensionNumbers(ConvDimensionNumbersAttr {
            input_batch_dimension: 0,
            input_feature_dimension: 1,
            input_spatial_dimensions: vec![2],
            kernel_input_feature_dimension: 0,
            kernel_output_feature_dimension: 1,
            kernel_spatial_dimensions: vec![2],
            output_batch_dimension: 0,
            output_feature_dimension: 1,
            output_spatial_dimensions: vec![2],
        }),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%cv"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "convolution",
        AstOpKind::HardwareOp(TpuOpCode::Convolution),
        vec![arg_opnd.clone(), arg_opnd.clone()],
        conv_attrs,
        AstFunctionType {
            inputs: vec![t2x2.clone(), t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    // gather & scatter
    let mut g_attrs = BTreeMap::new();
    g_attrs.insert(
        String::from("dimension_numbers"),
        MlirAttribute::GatherDimensionNumbers(GatherDimensionNumbersAttr {
            offset_dims: vec![1],
            collapsed_slice_dims: vec![0],
            operand_batching_dims: Vec::new(),
            start_indices_batching_dims: Vec::new(),
            start_index_map: vec![0],
            index_vector_dim: 1,
        }),
    );
    g_attrs.insert(
        String::from("slice_sizes"),
        MlirAttribute::DenseI64Array(vec![1, 2]),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%ga"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "gather",
        AstOpKind::HardwareOp(TpuOpCode::Gather),
        vec![arg_opnd.clone(), arg_opnd.clone()],
        g_attrs,
        AstFunctionType {
            inputs: vec![t2x2.clone(), t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    let mut sc_attrs = BTreeMap::new();
    sc_attrs.insert(
        String::from("scatter_dimension_numbers"),
        MlirAttribute::ScatterDimensionNumbers(ScatterDimensionNumbersAttr {
            update_window_dims: vec![1],
            inserted_window_dims: vec![0],
            input_batching_dims: Vec::new(),
            scatter_indices_batching_dims: Vec::new(),
            scatter_dims_to_operand_dims: vec![0],
            index_vector_dim: 1,
        }),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%sc_op"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "scatter",
        AstOpKind::HardwareOp(TpuOpCode::Scatter),
        vec![arg_opnd.clone(), arg_opnd.clone(), arg_opnd.clone()],
        sc_attrs,
        AstFunctionType {
            inputs: vec![t2x2.clone(), t2x2.clone(), t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    // pad, transpose, concatenate, broadcast_in_dim, compare (TOTALORDER, SIGNED, UNSIGNED + String dir)
    let mut pad_attrs = BTreeMap::new();
    pad_attrs.insert(
        String::from("edge_padding_low"),
        MlirAttribute::DenseI64Array(vec![1, 0]),
    );
    pad_attrs.insert(
        String::from("edge_padding_high"),
        MlirAttribute::DenseI64Array(vec![0, 1]),
    );
    pad_attrs.insert(
        String::from("interior_padding"),
        MlirAttribute::DenseI64Array(vec![0, 0]),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%pd"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "pad",
        AstOpKind::HardwareOp(TpuOpCode::Pad),
        vec![arg_opnd.clone(), arg_opnd.clone()],
        pad_attrs,
        AstFunctionType {
            inputs: vec![t2x2.clone(), scalar_f32],
            results: vec![t2x2.clone()],
        },
    );

    let mut tr_a = BTreeMap::new();
    tr_a.insert(
        String::from("permutation"),
        MlirAttribute::DenseI64Array(vec![1, 0]),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%tr"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "transpose",
        AstOpKind::HardwareOp(TpuOpCode::Transpose),
        vec![arg_opnd.clone()],
        tr_a,
        AstFunctionType {
            inputs: vec![t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    let mut cat_a = BTreeMap::new();
    cat_a.insert(
        String::from("dimension"),
        MlirAttribute::Integer { value: 0, ty: None },
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%cat"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "concatenate",
        AstOpKind::HardwareOp(TpuOpCode::Concatenate),
        vec![arg_opnd.clone(), arg_opnd.clone()],
        cat_a,
        AstFunctionType {
            inputs: vec![t2x2.clone(), t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    let mut bc_a = BTreeMap::new();
    bc_a.insert(
        String::from("broadcast_dimensions"),
        MlirAttribute::DenseI64Array(vec![0, 1]),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%bc"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "broadcast_in_dim",
        AstOpKind::HardwareOp(TpuOpCode::BroadcastInDim),
        vec![arg_opnd.clone()],
        bc_a,
        AstFunctionType {
            inputs: vec![t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    for ct in [
        ComparisonType::TotalOrder,
        ComparisonType::Signed,
        ComparisonType::Unsigned,
    ] {
        let mut cm_a = BTreeMap::new();
        cm_a.insert(
            String::from("comparison_direction"),
            MlirAttribute::String(String::from("LT")),
        );
        cm_a.insert(
            String::from("compare_type"),
            MlirAttribute::ComparisonType(ct),
        );
        push_op(
            &mut rich_ops,
            vec![AstOpResult {
                name: format!("%cm_{ct:?}"),
                count: 1,
            }],
            DialectKind::StableHlo,
            "compare",
            AstOpKind::HardwareOp(TpuOpCode::CompareLt),
            vec![arg_opnd.clone(), arg_opnd.clone()],
            cm_a,
            AstFunctionType {
                inputs: vec![t2x2.clone(), t2x2.clone()],
                results: vec![t2x2.clone()],
            },
        );
    }

    // sdy.reshard, Mosaic custom op -> custom-call, replica_groups Array, multi-result %mr:2 and (%r0, %r1), GTE, and sub-index operand %mr#1
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%rsh"),
            count: 1,
        }],
        DialectKind::Sdy,
        "reshard",
        AstOpKind::SdyShardingConstraint,
        vec![arg_opnd.clone()],
        BTreeMap::new(),
        AstFunctionType {
            inputs: vec![t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    let mut rg_a = BTreeMap::new();
    rg_a.insert(
        String::from("replica_groups"),
        MlirAttribute::Array(vec![MlirAttribute::DenseI64Array(vec![0, 1])]),
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%tpu_cc"),
            count: 1,
        }],
        DialectKind::TpuMosaic,
        "relayout",
        AstOpKind::HardwareOp(TpuOpCode::CustomCall),
        vec![arg_opnd.clone()],
        rg_a,
        AstFunctionType {
            inputs: vec![t2x2.clone()],
            results: vec![t2x2.clone()],
        },
    );

    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%mr"),
            count: 2,
        }],
        DialectKind::StableHlo,
        "sort",
        AstOpKind::HardwareOp(TpuOpCode::Sort),
        vec![arg_opnd.clone(), arg_opnd.clone()],
        BTreeMap::new(),
        AstFunctionType {
            inputs: vec![t2x2.clone(), t2x2.clone()],
            results: vec![t2x2.clone(), t2x2.clone()],
        },
    );
    push_op(
        &mut rich_ops,
        vec![
            AstOpResult {
                name: String::from("%u0"),
                count: 1,
            },
            AstOpResult {
                name: String::from("%u1"),
                count: 1,
            },
        ],
        DialectKind::StableHlo,
        "sort",
        AstOpKind::HardwareOp(TpuOpCode::Sort),
        vec![
            AstOperand {
                name: String::from("%mr"),
                result_index: Some(0),
                span: TokenSpan::default(),
            },
            AstOperand {
                name: String::from("%mr"),
                result_index: Some(1),
                span: TokenSpan::default(),
            },
        ],
        BTreeMap::new(),
        AstFunctionType {
            inputs: vec![t2x2.clone(), t2x2.clone()],
            results: vec![t2x2.clone(), t2x2.clone()],
        },
    );
    push_op(
        &mut rich_ops,
        vec![AstOpResult {
            name: String::from("%gte0"),
            count: 1,
        }],
        DialectKind::StableHlo,
        "get_tuple_element",
        AstOpKind::GetTupleElement { index: 0 },
        vec![arg_opnd.clone()],
        BTreeMap::new(),
        AstFunctionType {
            inputs: vec![MlirType::Tuple(vec![t2x2.clone()])],
            results: vec![t2x2.clone()],
        },
    );
    push_op(
        &mut rich_ops,
        Vec::new(),
        DialectKind::Func,
        "return",
        AstOpKind::Return,
        vec![
            AstOperand {
                name: String::from("%mr"),
                result_index: Some(1),
                span: TokenSpan::default(),
            },
            arg_opnd,
        ],
        BTreeMap::new(),
        AstFunctionType::default(),
    );

    let rich_mod = AstModule {
        name: None,
        functions: vec![
            // Private helper function with no return op and parameter-only root
            AstFunction {
                name: String::from("priv_fn"),
                visibility: Visibility::Private,
                arguments: vec![AstBlockArg {
                    ssa_name: String::from("%q0"),
                    ty: t2x2.clone(),
                    attrs: BTreeMap::new(),
                    location: None,
                }],
                results: vec![AstResultType {
                    ty: t2x2.clone(),
                    attrs: BTreeMap::new(),
                }],
                function_attrs: BTreeMap::new(),
                body: AstRegion {
                    blocks: vec![AstBlock {
                        label: None,
                        arguments: Vec::new(),
                        operations: Vec::new(),
                        span: TokenSpan::default(),
                    }],
                    span: TokenSpan::default(),
                },
                span: TokenSpan::default(),
            },
            AstFunction {
                name: String::from("entry_fn"),
                visibility: Visibility::Private,
                arguments: vec![AstBlockArg {
                    ssa_name: String::from("%p0"),
                    ty: t2x2.clone(),
                    attrs: BTreeMap::new(),
                    location: None,
                }],
                results: vec![AstResultType {
                    ty: t2x2,
                    attrs: BTreeMap::new(),
                }],
                function_attrs: BTreeMap::new(),
                body: AstRegion {
                    blocks: vec![AstBlock {
                        label: None,
                        arguments: Vec::new(),
                        operations: rich_ops,
                        span: TokenSpan::default(),
                    }],
                    span: TokenSpan::default(),
                },
                span: TokenSpan::default(),
            },
        ],
        ..AstModule::default()
    };

    let rich_proto = stablehlo_to_hlo_module_proto(&rich_mod);
    assert!(rich_proto.is_ok());
    if let Ok(mut hp) = rich_proto {
        // Also add an unnamed computation & empty-literal instruction to test remaining decode fallbacks
        hp.entry_computation_id = 999_999;
        hp.entry_computation_name = String::from("nonexistent");
        hp.computations.push(HloComputationProto {
            id: 777,
            name: String::new(),
            instructions: vec![HloInstructionProto {
                id: 888,
                name: String::new(),
                opcode: String::from("constant"),
                shape: Some(ShapeProto {
                    element_type: i32::from(ElementType::F32),
                    dimensions: vec![1],
                    ..ShapeProto::default()
                }),
                literal: Some(LiteralProto::default()),
                padding_config: Some(PaddingConfig {
                    dimensions: vec![PaddingConfigDimension {
                        edge_padding_low: 1,
                        edge_padding_high: 1,
                        interior_padding: 0,
                    }],
                }),
                replica_groups: vec![ReplicaGroup {
                    replica_ids: vec![0, 1],
                }],
                ..HloInstructionProto::default()
            }],
            root_id: 888,
            ..HloComputationProto::default()
        });
        assert!(hlo_module_proto_to_stablehlo(&hp).is_ok());
    }
}
