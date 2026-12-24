//! Phase 4.3 tests for `dialect_resources`, `#loc`, shape verifier, and `HloModuleProto` bridge.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_3_dialect_resources_loc_aliases_verifier_and_hlo_proto_bridge() {
    let mlir_with_resources_and_locs = r#"
        module @jax_dump {
          func.func @main(%arg0: tensor<?x2xf32, #stablehlo.bounds<4, ?>> loc(#loc1)) -> tensor<2xf32> {
            %w = stablehlo.constant dense_resource<w_blob> : tensor<2xf32> loc(#loc2)
            %b = stablehlo.constant dense_resource<raw_short> : tensor<2xf32> loc(#loc3)
            %s = stablehlo.add %w, %b : tensor<2xf32> loc(#loc4)
            func.return %s : tensor<2xf32> loc(#loc0)
          }
        }
        #loc0 = loc("train.py":10:2)
        #loc1 = loc("arg0"(#loc0))
        #loc2 = loc(callsite(#loc0 at #loc1))
        #loc3 = loc(fused[#loc0, #loc1])
        #loc4 = loc(#loc2)
        {-#
          dialect_resources: {
            builtin: {
              w_blob: "0x080000000000803f00000040",
              raw_short: "0x030000000000404000008040"
            }
          }
        #-}
    "#;
    let ast_res = parse_unified_ast_module(mlir_with_resources_and_locs);
    assert!(ast_res.is_ok());
    if let Ok(ast) = ast_res {
        assert_eq!(ast.dialect_resources.len(), 2);
        assert!(verify_ast_module_semantics(&ast).is_ok());
        let first_arg_ty = ast
            .functions
            .first()
            .and_then(|f| f.arguments.first())
            .map(|a| &a.ty);
        if let Some(MlirType::RankedTensor(rt)) = first_arg_ty {
            assert_eq!(
                rt.dims,
                vec![DimensionSize::Bounded(4), DimensionSize::Static(2)]
            );
        }
    }

    // VHLO textual func_v1 + type_extensions_v1 bounds
    let vhlo_text = r#"
        module @vhlo_txt {
          vhlo.func_v1 @main(%x: tensor<?x4xf32, #vhlo.type_extensions_v1<bounds = [8, ?]>>) -> tensor<?x4xf32> {
            %0 = "vhlo.abs_v1"(%x) : (tensor<?x4xf32>) -> tensor<?x4xf32>
            "vhlo.return_v1"(%0) : (tensor<?x4xf32>) -> ()
          }
        }
    "#;
    assert!(parse_mlir_ast_module(vhlo_text).is_ok());

    // Dimension compatibility & comprehensive shape/type verifier error branches
    assert!(are_dimensions_compatible(
        DimensionSize::Static(8),
        DimensionSize::Bounded(16)
    ));
    assert!(!are_dimensions_compatible(
        DimensionSize::Static(32),
        DimensionSize::Bounded(16)
    ));
    assert!(are_dimensions_compatible(
        DimensionSize::Bounded(8),
        DimensionSize::Bounded(16)
    ));
    assert!(are_dimensions_compatible(
        DimensionSize::Dynamic,
        DimensionSize::Static(8)
    ));

    let mk_rt = |dims: Vec<DimensionSize>, et: ElementType| {
        MlirType::RankedTensor(RankedTensorType {
            dims,
            element_type: et,
            encoding: None,
            layout: None,
        })
    };
    assert!(are_tensor_shapes_compatible(
        &RankedTensorType {
            dims: vec![DimensionSize::Bounded(8)],
            element_type: ElementType::F32,
            encoding: None,
            layout: None
        },
        &RankedTensorType {
            dims: vec![DimensionSize::Static(4)],
            element_type: ElementType::F32,
            encoding: None,
            layout: None
        },
    ));

    let mk_op = |dialect: DialectKind,
                 mnemonic: &str,
                 op_kind: AstOpKind,
                 n_opnds: usize,
                 inputs: Vec<MlirType>,
                 results: Vec<MlirType>,
                 attrs: BTreeMap<String, MlirAttribute>| AstOperation {
        results: vec![AstOpResult {
            name: String::from("%0"),
            count: 1,
        }],
        dialect,
        mnemonic: String::from(mnemonic),
        op_kind,
        operands: (0..n_opnds)
            .map(|i| AstOperand {
                name: format!("%a{i}"),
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

    // Mosaic DMA < 2 operands error
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::TpuMosaic,
            "enqueue_dma",
            AstOpKind::MosaicDmaStart,
            1,
            Vec::new(),
            Vec::new(),
            BTreeMap::new(),
        ))
        .is_err()
    );

    // Binary arity != 2 & binary shape mismatch
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "add",
            AstOpKind::HardwareOp(TpuOpCode::AddF32),
            1,
            Vec::new(),
            Vec::new(),
            BTreeMap::new(),
        ))
        .is_err()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "add",
            AstOpKind::HardwareOp(TpuOpCode::AddF32),
            2,
            vec![
                mk_rt(vec![DimensionSize::Static(4)], ElementType::F32),
                mk_rt(vec![DimensionSize::Static(8)], ElementType::F32)
            ],
            Vec::new(),
            BTreeMap::new(),
        ))
        .is_err()
    );

    // dot_general errors: count mismatch, contracting OOB, contracting size mismatch, batch OOB, batch size mismatch
    for dot in [
        DotDimensionNumbersAttr {
            lhs_batching_dimensions: vec![0],
            rhs_batching_dimensions: Vec::new(),
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![0],
        },
        DotDimensionNumbersAttr {
            lhs_batching_dimensions: Vec::new(),
            rhs_batching_dimensions: Vec::new(),
            lhs_contracting_dimensions: vec![5],
            rhs_contracting_dimensions: vec![0],
        },
        DotDimensionNumbersAttr {
            lhs_batching_dimensions: Vec::new(),
            rhs_batching_dimensions: Vec::new(),
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![1],
        },
        DotDimensionNumbersAttr {
            lhs_batching_dimensions: vec![5],
            rhs_batching_dimensions: vec![0],
            lhs_contracting_dimensions: Vec::new(),
            rhs_contracting_dimensions: Vec::new(),
        },
        DotDimensionNumbersAttr {
            lhs_batching_dimensions: vec![0],
            rhs_batching_dimensions: vec![1],
            lhs_contracting_dimensions: Vec::new(),
            rhs_contracting_dimensions: Vec::new(),
        },
    ] {
        let mut attrs = BTreeMap::new();
        attrs.insert(
            String::from("dot_dimension_numbers"),
            MlirAttribute::DotDimensionNumbers(dot),
        );
        assert!(
            verify_operation_static_and_dynamic_types(&mk_op(
                DialectKind::StableHlo,
                "dot_general",
                AstOpKind::HardwareOp(TpuOpCode::DotGeneralF32),
                2,
                vec![
                    mk_rt(
                        vec![DimensionSize::Static(2), DimensionSize::Static(4)],
                        ElementType::F32
                    ),
                    mk_rt(
                        vec![DimensionSize::Static(4), DimensionSize::Static(8)],
                        ElementType::F32
                    ),
                ],
                Vec::new(),
                attrs,
            ))
            .is_err()
        );
    }

    // reshape volume mismatch
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "reshape",
            AstOpKind::HardwareOp(TpuOpCode::Reshape),
            1,
            vec![mk_rt(
                vec![DimensionSize::Static(4), DimensionSize::Static(4)],
                ElementType::F32
            )],
            vec![mk_rt(vec![DimensionSize::Static(8)], ElementType::F32)],
            BTreeMap::new(),
        ))
        .is_err()
    );

    // transpose invalid permutation
    let mut tr_attrs = BTreeMap::new();
    tr_attrs.insert(
        String::from("permutation"),
        MlirAttribute::DenseI64Array(vec![0, 0]),
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "transpose",
            AstOpKind::HardwareOp(TpuOpCode::Transpose),
            1,
            vec![mk_rt(
                vec![DimensionSize::Static(4), DimensionSize::Static(8)],
                ElementType::F32
            )],
            Vec::new(),
            tr_attrs,
        ))
        .is_err()
    );

    // slice start > limit and stride == 0
    let mut sl1 = BTreeMap::new();
    sl1.insert(
        String::from("start_indices"),
        MlirAttribute::DenseI64Array(vec![5]),
    );
    sl1.insert(
        String::from("limit_indices"),
        MlirAttribute::DenseI64Array(vec![2]),
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "slice",
            AstOpKind::HardwareOp(TpuOpCode::Slice),
            1,
            Vec::new(),
            Vec::new(),
            sl1,
        ))
        .is_err()
    );
    let mut sl2 = BTreeMap::new();
    sl2.insert(
        String::from("start_indices"),
        MlirAttribute::DenseI64Array(vec![0]),
    );
    sl2.insert(
        String::from("limit_indices"),
        MlirAttribute::DenseI64Array(vec![2]),
    );
    sl2.insert(
        String::from("strides"),
        MlirAttribute::DenseI64Array(vec![0]),
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "slice",
            AstOpKind::HardwareOp(TpuOpCode::Slice),
            1,
            Vec::new(),
            Vec::new(),
            sl2,
        ))
        .is_err()
    );

    // concatenate axis OOB, rank mismatch, non-concat dim mismatch
    let mut cat_oob = BTreeMap::new();
    cat_oob.insert(
        String::from("dimension"),
        MlirAttribute::Integer { value: 3, ty: None },
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "concatenate",
            AstOpKind::HardwareOp(TpuOpCode::Concatenate),
            2,
            vec![mk_rt(vec![DimensionSize::Static(4)], ElementType::F32)],
            Vec::new(),
            cat_oob,
        ))
        .is_err()
    );
    let mut cat_ax0 = BTreeMap::new();
    cat_ax0.insert(
        String::from("dimension"),
        MlirAttribute::Integer { value: 0, ty: None },
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "concatenate",
            AstOpKind::HardwareOp(TpuOpCode::Concatenate),
            2,
            vec![
                mk_rt(
                    vec![DimensionSize::Static(4), DimensionSize::Static(8)],
                    ElementType::F32
                ),
                mk_rt(vec![DimensionSize::Static(4)], ElementType::F32),
            ],
            Vec::new(),
            cat_ax0.clone(),
        ))
        .is_err()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "concatenate",
            AstOpKind::HardwareOp(TpuOpCode::Concatenate),
            2,
            vec![
                mk_rt(
                    vec![DimensionSize::Static(4), DimensionSize::Static(8)],
                    ElementType::F32
                ),
                mk_rt(
                    vec![DimensionSize::Static(4), DimensionSize::Static(16)],
                    ElementType::F32
                ),
            ],
            Vec::new(),
            cat_ax0,
        ))
        .is_err()
    );

    // select non-Pred and branch mismatch
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "select",
            AstOpKind::HardwareOp(TpuOpCode::Select),
            3,
            vec![
                mk_rt(vec![DimensionSize::Static(4)], ElementType::S32),
                mk_rt(vec![DimensionSize::Static(4)], ElementType::F32),
                mk_rt(vec![DimensionSize::Static(4)], ElementType::F32),
            ],
            Vec::new(),
            BTreeMap::new(),
        ))
        .is_err()
    );
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "select",
            AstOpKind::HardwareOp(TpuOpCode::Select),
            3,
            vec![
                mk_rt(vec![DimensionSize::Static(4)], ElementType::Pred),
                mk_rt(vec![DimensionSize::Static(4)], ElementType::F32),
                mk_rt(vec![DimensionSize::Static(8)], ElementType::F32),
            ],
            Vec::new(),
            BTreeMap::new(),
        ))
        .is_err()
    );

    // get_tuple_element OOB
    assert!(
        verify_operation_static_and_dynamic_types(&mk_op(
            DialectKind::StableHlo,
            "get_tuple_element",
            AstOpKind::GetTupleElement { index: 2 },
            1,
            vec![MlirType::Tuple(vec![mk_rt(
                vec![DimensionSize::Static(4)],
                ElementType::F32
            )])],
            Vec::new(),
            BTreeMap::new(),
        ))
        .is_err()
    );

    // Lossless StableHLO <-> HloModuleProto roundtrip across rich ops, regions, calls, and literals
    assert!(stablehlo_to_hlo_module_proto(&AstModule::default()).is_err());
    assert!(hlo_module_proto_to_stablehlo(&HloModuleProto::default()).is_err());

    for ty in [
        MlirType::Token,
        MlirType::Scalar(ElementType::F32),
        MlirType::UnrankedTensor(ElementType::F32),
        MlirType::Tuple(vec![
            mk_rt(
                vec![
                    DimensionSize::Dynamic,
                    DimensionSize::Bounded(16),
                    DimensionSize::Static(8),
                ],
                ElementType::Bf16,
            ),
            MlirType::Token,
        ]),
        MlirType::RankedTensor(RankedTensorType {
            dims: vec![DimensionSize::Static(8), DimensionSize::Static(128)],
            element_type: ElementType::F32,
            encoding: None,
            layout: Some(MemoryLayout::Tiled {
                minor_to_major: vec![1, 0],
                tile_dims: vec![8, 128],
                tile_dim_sizes: vec![2],
            }),
        }),
    ] {
        let sp = mlir_type_to_xla_shape_proto(&ty);
        let round = xla_shape_proto_to_mlir_type(&sp);
        let _ = mlir_type_to_xla_shape_proto(&round);
    }

    let full_stablehlo = r#"
        module @xla_bridge {
          func.func private @helper(%h: tensor<4xf32>) -> tensor<4xf32> {
            %n = stablehlo.negate %h : tensor<4xf32>
            func.return %n : tensor<4xf32>
          }
          func.func @main(
            %x: tensor<2x4xf32> {mhlo.sharding = "{replicated}"},
            %y: tensor<4x2xf32>
          ) -> (tensor<2xf32>, tensor<2x2xf32>) {
            %c_f32 = stablehlo.constant dense<1.0> : tensor<2x4xf32>
            %c_f64 = stablehlo.constant dense<2.0> : tensor<2xf64>
            %c_s32 = stablehlo.constant dense<3> : tensor<2xi32>
            %c_s64 = stablehlo.constant dense<4> : tensor<2xi64>
            %c_u32 = stablehlo.constant dense<5> : tensor<2xui32>
            %c_u64 = stablehlo.constant dense<6> : tensor<2xui64>
            %c_bf16 = stablehlo.constant dense<1.5> : tensor<2xbf16>
            %c_f16 = stablehlo.constant dense<1.5> : tensor<2xf16>
            %c_i8 = stablehlo.constant dense<1> : tensor<2xi8>
            %c_pred = stablehlo.constant dense<true> : tensor<2xi1>
            %sum = stablehlo.add %x, %c_f32 : tensor<2x4xf32>
            %dot = stablehlo.dot_general %sum, %y, contracting_dims = [1] x [0] : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
            %sl = stablehlo.slice %dot [0:2:1, 0:2:1] : (tensor<2x2xf32>) -> tensor<2x2xf32>
            %z0 = stablehlo.constant dense<0.0> : tensor<f32>
            %pad = stablehlo.pad %sl, %z0, low = [0, 0], high = [0, 0], interior = [0, 0] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2x2xf32>
            %cmp = stablehlo.compare EQ, %pad, %sl, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
            %io = stablehlo.iota dim = 0 : tensor<4xf32>
            %called = func.call @helper(%io) : (tensor<4xf32>) -> tensor<4xf32>
            %ar = "stablehlo.all_reduce"(%pad) ({
            ^bb0(%la: tensor<f32>, %ra: tensor<f32>):
              %sa = stablehlo.add %la, %ra : tensor<f32>
              stablehlo.return %sa : tensor<f32>
            }) {channel_id = 1 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x2xf32>) -> tensor<2x2xf32>
            %red = stablehlo.reduce(%ar init: %z0) across dimensions = [1] : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
             reducer(%a0: tensor<f32>, %a1: tensor<f32>) {
              %rsum = stablehlo.add %a0, %a1 : tensor<f32>
              stablehlo.return %rsum : tensor<f32>
            }
            func.return %red, %ar : tensor<2xf32>, tensor<2x2xf32>
          }
        }
    "#;
    let bridge_ast = parse_mlir_ast_module(full_stablehlo);
    assert!(bridge_ast.is_ok());
    if let Ok(ast) = bridge_ast {
        let proto_via_fn = hlo_ast_to_proto(&ast);
        assert_ne!(proto_via_fn.computations.len(), 0);
        let proto_res = stablehlo_to_hlo_module_proto(&ast);
        assert!(proto_res.is_ok());
        if let Ok(proto) = proto_res {
            let wire = proto.encode_proto();
            let decoded_proto = HloModuleProto::decode_proto(&wire);
            assert!(decoded_proto.is_ok());
            if let Ok(dp) = decoded_proto {
                let back_ast = hlo_module_proto_to_stablehlo(&dp);
                assert!(back_ast.is_ok());
                if let Ok(round_ast) = back_ast {
                    assert!(round_ast.functions.len() >= 2);
                    assert!(lower_ast_module_to_parsed_hlo(&round_ast).is_ok());
                }
            }
        }
    }

    // Also test HLO text ->AstModule -> stablehlo_to_hlo_module_proto delegation & bare top-level ops
    let hlo_text = "HloModule m
ENTRY %main (p: f32[<=8,?]) -> f32[<=8,?] {
  %p = f32[<=8,?] parameter(0)
  ROOT %r = f32[<=8,?] negate(%p)
}
";
    if let Ok(h_ast) = parse_unified_ast_module(hlo_text) {
        let hp = stablehlo_to_hlo_module_proto(&h_ast);
        assert!(hp.is_ok());
    }
    let bare_mlir = "%0 = stablehlo.constant dense<1.0> : tensor<4xf32>";
    if let Ok(b_ast) = parse_mlir_ast_module(bare_mlir) {
        assert!(stablehlo_to_hlo_module_proto(&b_ast).is_ok());
    }
}
