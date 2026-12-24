//! Phase 4.2 tests for `vhlo` 140-op portable artifacts, `sdy`, `tpu` Mosaic, and `chlo`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_2_vhlo_types_attrs_140_ops_and_portable_artifacts() {
    assert_eq!(
        VhloVersion::parse_str("v1.9.3"),
        Ok(VhloVersion::new(1, 9, 3))
    );
    assert!(VhloVersion::parse_str("bad").is_err());
    assert!(VhloVersion::MIN_SUPPORTED.is_supported());
    assert!(!VhloVersion::new(0, 8, 0).is_supported());
    assert_eq!(VhloVersion::CURRENT.to_string(), "1.11.0");
    let ver_bytes = VhloVersion::V1_6_0.encode_dialect_version();
    assert_eq!(
        VhloVersion::decode_dialect_version(&ver_bytes),
        Ok(VhloVersion::V1_6_0)
    );
    assert!(VhloVersion::decode_dialect_version(&[1]).is_err());

    for tag in 0..=40 {
        let tc = VhloTypeCode::from_tag(tag);
        assert!(tc.is_ok());
        if let Ok(code) = tc {
            let _ = code.to_scalar_element_type();
        }
    }
    assert!(VhloTypeCode::from_tag(41).is_err());
    for raw_et in 0..=28 {
        if let Ok(et) = ElementType::from_raw(raw_et) {
            let _ = VhloTypeCode::from_scalar_element_type(et);
        }
    }

    let vhlo_types = vec![
        VhloCustomType::Scalar(VhloTypeCode::FloatF32V1),
        VhloCustomType::Scalar(VhloTypeCode::FloatF64V1),
        VhloCustomType::Scalar(VhloTypeCode::TokenV1),
        VhloCustomType::Scalar(VhloTypeCode::NoneV1),
        VhloCustomType::ComplexV1 {
            element_type_idx: 0,
        },
        VhloCustomType::ComplexV1 {
            element_type_idx: 1,
        },
        VhloCustomType::FunctionV1 {
            inputs: vec![0],
            outputs: vec![0],
        },
        VhloCustomType::RankedTensorV1 {
            encoding_attr_idx: None,
            shape: vec![4, 8],
            element_type_idx: 0,
        },
        VhloCustomType::RankedTensorV1 {
            encoding_attr_idx: Some(0),
            shape: vec![-1, 8],
            element_type_idx: 0,
        },
        VhloCustomType::UnrankedTensorV1 {
            element_type_idx: 0,
        },
        VhloCustomType::TupleV1 {
            elements: vec![0, 7],
        },
        VhloCustomType::UniformQuantized {
            flags: 1,
            storage_type_idx: 0,
            expressed_type_idx: 0,
            quantized_dimension: None,
            scale_bits: vec![0.5_f64.to_bits()],
            zero_points: vec![0],
            storage_min: -128,
            storage_max: 127,
        },
        VhloCustomType::UniformQuantized {
            flags: 1,
            storage_type_idx: 0,
            expressed_type_idx: 0,
            quantized_dimension: Some(1),
            scale_bits: vec![0.25_f64.to_bits(), 0.5_f64.to_bits()],
            zero_points: vec![0, 1],
            storage_min: -128,
            storage_max: 127,
        },
    ];
    let mut tw = DialectBytecodeWriter::new();
    for vt in &vhlo_types {
        vt.encode(&mut tw);
    }
    let vt_bytes = tw.into_bytes();
    let mut tr = DialectBytecodeReader::new(&vt_bytes, 2);
    let mut res_types = Vec::new();
    let bounds_attrs = vec![MlirAttribute::DenseI64Array(vec![16, -1])];
    for expected in &vhlo_types {
        let dec = VhloCustomType::decode(&mut tr);
        assert_eq!(dec.as_ref(), Ok(expected));
        res_types.push(expected.to_mlir_type(&res_types, &bounds_attrs));
    }
    assert!(tr.is_empty());

    assert!(VhloAttrCode::from_tag(0).is_err());
    assert!(VhloAttrCode::from_tag(21).is_err());
    for tag in 1..=20 {
        assert!(VhloAttrCode::from_tag(tag).is_ok());
    }

    let vhlo_attrs = vec![
        VhloCustomAttr::StringV1(b"key".to_vec()),
        VhloCustomAttr::BooleanV1(true),
        VhloCustomAttr::PrecisionV1(PrecisionLevel::Default),
        VhloCustomAttr::PrecisionV1(PrecisionLevel::High),
        VhloCustomAttr::PrecisionV1(PrecisionLevel::Highest),
        VhloCustomAttr::ArrayV1(vec![2, 3, 4]),
        VhloCustomAttr::ArrayV1(vec![0, 1]),
        VhloCustomAttr::ComparisonDirectionV1(ComparisonDirection::Eq),
        VhloCustomAttr::ComparisonDirectionV1(ComparisonDirection::Ne),
        VhloCustomAttr::ComparisonDirectionV1(ComparisonDirection::Ge),
        VhloCustomAttr::ComparisonDirectionV1(ComparisonDirection::Gt),
        VhloCustomAttr::ComparisonDirectionV1(ComparisonDirection::Le),
        VhloCustomAttr::ComparisonDirectionV1(ComparisonDirection::Lt),
        VhloCustomAttr::ComparisonTypeV1(ComparisonType::Float),
        VhloCustomAttr::ComparisonTypeV1(ComparisonType::TotalOrder),
        VhloCustomAttr::ComparisonTypeV1(ComparisonType::Signed),
        VhloCustomAttr::ComparisonTypeV1(ComparisonType::Unsigned),
        VhloCustomAttr::CustomCallApiVersionV1(4),
        VhloCustomAttr::DictionaryV1(vec![(0, 1)]),
        VhloCustomAttr::FftTypeV1(FftKind::Fft),
        VhloCustomAttr::FftTypeV1(FftKind::Ifft),
        VhloCustomAttr::FftTypeV1(FftKind::Rfft),
        VhloCustomAttr::FftTypeV1(FftKind::Irfft),
        VhloCustomAttr::FloatV1 {
            type_idx: 0,
            element_type: ElementType::F32,
            f64_bits: 2.5_f64.to_bits(),
        },
        VhloCustomAttr::IntegerV1 {
            type_idx: 0,
            bit_width: 1,
            value: 1,
        },
        VhloCustomAttr::IntegerV1 {
            type_idx: 0,
            bit_width: 32,
            value: -7,
        },
        VhloCustomAttr::OutputOperandAliasV1 {
            output_tuple_indices: vec![0],
            operand_index: 0,
            operand_tuple_indices: Vec::new(),
        },
        VhloCustomAttr::RngAlgorithmV1(RngAlgorithmKind::Default),
        VhloCustomAttr::RngAlgorithmV1(RngAlgorithmKind::ThreeFry),
        VhloCustomAttr::RngAlgorithmV1(RngAlgorithmKind::Philox),
        VhloCustomAttr::RngDistributionV1(1),
        VhloCustomAttr::TensorV1 {
            type_idx: 7,
            raw_bytes: 1.0_f32.to_le_bytes().to_vec(),
        },
        VhloCustomAttr::TensorV1 {
            type_idx: 99,
            raw_bytes: Vec::new(),
        },
        VhloCustomAttr::TransposeV1(TransposeMode::NoTranspose),
        VhloCustomAttr::TransposeV1(TransposeMode::Transpose),
        VhloCustomAttr::TransposeV1(TransposeMode::Adjoint),
        VhloCustomAttr::TypeV1(0),
        VhloCustomAttr::TypeExtensionsV1(vec![16, -1]),
        VhloCustomAttr::ResultAccuracyModeV1(1),
        VhloCustomAttr::ResultAccuracyV1 {
            atol_bits: 1e-5_f64.to_bits(),
            rtol_bits: 1e-5_f64.to_bits(),
            ulps: 2,
            mode: 2,
        },
    ];
    let mut vaw = DialectBytecodeWriter::new();
    for va in &vhlo_attrs {
        va.encode(&mut vaw);
    }
    let vhlo_attr_encoded = vaw.into_bytes();
    let mut var = DialectBytecodeReader::new(&vhlo_attr_encoded, 2);
    let mut res_vattrs = Vec::new();
    for expected in &vhlo_attrs {
        let dec = VhloCustomAttr::decode(&mut var);
        assert_eq!(dec.as_ref(), Ok(expected));
        res_vattrs.push(expected.to_mlir_attribute(&res_types, &res_vattrs));
    }
    assert!(var.is_empty());

    assert!(VHLO_OP_SPECS.len() >= 126);
    assert!(lookup_vhlo_op_by_name("vhlo.dot_general_v2").is_some());
    assert!(lookup_vhlo_op_by_name("vhlo.nonexistent_v9").is_none());
    assert!(select_vhlo_op_for_stablehlo("dot_general", VhloVersion::new(0, 8, 0)).is_err());
    assert!(select_vhlo_op_for_stablehlo("nonexistent", VhloVersion::CURRENT).is_err());
    assert_eq!(
        select_vhlo_op_for_stablehlo("dot_general", VhloVersion::MIN_SUPPORTED)
            .map(|s| s.vhlo_name),
        Ok("vhlo.dot_general_v1")
    );
    assert_eq!(
        select_vhlo_op_for_stablehlo("dot_general", VhloVersion::CURRENT).map(|s| s.vhlo_name),
        Ok("vhlo.dot_general_v2")
    );

    let shlo_src = r"
        module @portable {
          func.func @main(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
            %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
            %1 = stablehlo.exponential %0 : tensor<4x4xf32>
            func.return %1 : tensor<4x4xf32>
          }
        }
    ";
    let ast = parse_mlir_ast_module(shlo_src);
    assert!(ast.is_ok());
    if let Ok(mut module) = ast {
        assert!(downgrade_stablehlo_to_vhlo(&module, VhloVersion::new(0, 5, 0)).is_err());
        let artifact = serialize_portable_vhlo_artifact(&module, VhloVersion::V1_9_0);
        assert!(artifact.is_ok());
        if let Ok(bytes) = artifact {
            let restored = deserialize_portable_vhlo_artifact(&bytes);
            assert!(restored.is_ok());
            if let Ok((ver, up_mod)) = restored {
                assert_eq!(ver, VhloVersion::V1_9_0);
                assert_eq!(up_mod.functions.len(), 1);
            }
        }
        module.attributes.insert(
            String::from("vhlo.version"),
            MlirAttribute::String(String::from("0.5.0")),
        );
        assert!(upgrade_vhlo_to_stablehlo(&mut module).is_err());
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase4_2_sdy_and_mosaic_bytecode_and_chlo_decompositions() {
    for tag in 0..=5 {
        assert!(SdyAttrCode::from_tag(tag).is_ok());
        assert!(TpuMosaicBytecodeCode::from_tag(tag).is_ok());
    }
    assert!(SdyAttrCode::from_tag(6).is_err());
    assert!(TpuMosaicBytecodeCode::from_tag(6).is_err());

    let strings = vec![String::from("mesh"), String::from("x"), String::from("y")];
    let sdy_attrs = vec![
        SdyCustomAttr::Mesh {
            axes: vec![(1, 2), (2, 4)],
            device_ids: vec![0, 1, 2, 3, 4, 5, 6, 7],
        },
        SdyCustomAttr::DimensionSharding {
            axis_string_indices: vec![1],
            is_closed: true,
            priority: Some(0),
        },
        SdyCustomAttr::DimensionSharding {
            axis_string_indices: vec![2],
            is_closed: false,
            priority: None,
        },
        SdyCustomAttr::TensorSharding {
            mesh_name_string_idx: 0,
            dim_shardings: vec![(vec![1], true, Some(1)), (Vec::new(), false, None)],
            replicated_axis_indices: vec![2],
            unreduced_axis_indices: Vec::new(),
        },
        SdyCustomAttr::TensorShardingPerValue(vec![1, 3]),
        SdyCustomAttr::ManualAxes(vec![1]),
        SdyCustomAttr::MeshAxis {
            name_string_idx: 1,
            size: 4,
        },
    ];
    let mut sw = DialectBytecodeWriter::new();
    for sa in &sdy_attrs {
        sa.encode(&mut sw);
    }
    let s_bytes = sw.into_bytes();
    let mut sr = DialectBytecodeReader::new(&s_bytes, 2);
    let mut out_sdy = Vec::new();
    for expected in &sdy_attrs {
        let dec = SdyCustomAttr::decode(&mut sr);
        assert_eq!(dec.as_ref(), Ok(expected));
        out_sdy.push(expected.to_mlir_attribute(&strings, &out_sdy));
    }
    assert!(sr.is_empty());

    let mosaic_entries = vec![
        TpuMosaicCustomEntry::MemorySpace(TpuMemorySpace::Hbm),
        TpuMosaicCustomEntry::MemorySpace(TpuMemorySpace::Vmem),
        TpuMosaicCustomEntry::MemorySpace(TpuMemorySpace::Smem),
        TpuMosaicCustomEntry::MemorySpace(TpuMemorySpace::Cmem),
        TpuMosaicCustomEntry::MemorySpace(TpuMemorySpace::SemaphoreMem),
        TpuMosaicCustomEntry::TiledLayout {
            tiles: vec![vec![8, 128]],
            tile_strides: vec![1, 1],
        },
        TpuMosaicCustomEntry::DimensionSemantics(vec![
            String::from("parallel"),
            String::from("arbitrary"),
        ]),
        TpuMosaicCustomEntry::CoreType(String::from("tc")),
        TpuMosaicCustomEntry::Semaphore(TpuSemaphoreKind::Regular),
        TpuMosaicCustomEntry::Semaphore(TpuSemaphoreKind::Dma),
    ];
    let mut mw = DialectBytecodeWriter::new();
    for me in &mosaic_entries {
        me.encode(&mut mw);
    }
    let m_bytes = mw.into_bytes();
    let mut mr = DialectBytecodeReader::new(&m_bytes, 2);
    for expected in &mosaic_entries {
        let dec = TpuMosaicCustomEntry::decode(&mut mr);
        assert_eq!(dec.as_ref(), Ok(expected));
        let _ = expected.to_mlir_attribute();
        let _ = expected.to_mlir_type();
    }
    assert!(mr.is_empty());

    // Exhaustive CHLO -> StableHLO multi-op graph decomposition
    for bcast_op in [
        "broadcast_add",
        "broadcast_sub",
        "broadcast_mul",
        "broadcast_div",
        "broadcast_rem",
        "broadcast_pow",
        "broadcast_atan2",
        "broadcast_max",
        "broadcast_min",
        "broadcast_and",
        "broadcast_or",
        "broadcast_xor",
        "broadcast_shift_left",
        "broadcast_shift_right_arithmetic",
        "broadcast_shift_right_logical",
        "broadcast_next_after",
        "broadcast_complex",
    ] {
        let src = format!(
            "module @c {{ func.func @main(%a: tensor<4x4xf32>, %b: tensor<4xf32>) -> tensor<4x4xf32> {{ %0 = chlo.{bcast_op} %a, %b {{broadcast_dimensions = array<i64: 1>}} : (tensor<4x4xf32>, tensor<4xf32>) -> tensor<4x4xf32> func.return %0 : tensor<4x4xf32> }} }}"
        );
        let parsed = parse_mlir_ast_module(&src);
        assert!(parsed.is_ok());
        if let Ok(m) = parsed {
            let ops = &m
                .functions
                .first()
                .map(|f| &f.body.blocks)
                .into_iter()
                .flatten()
                .next();
            assert!(
                ops.is_some_and(|b| b.operations.iter().all(|o| o.dialect != DialectKind::Chlo))
            );
            assert!(ops.is_some_and(|b| {
                b.operations
                    .iter()
                    .any(|o| o.mnemonic == "broadcast_in_dim")
            }));
        }
    }

    for unary_chlo in [
        "erf", "erfc", "erf_inv", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "asin",
        "acos", "atan", "lgamma",
    ] {
        let src = format!(
            "module @u {{ func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {{ %0 = chlo.{unary_chlo} %x : tensor<4xf32> -> tensor<4xf32> func.return %0 : tensor<4xf32> }} }}"
        );
        let parsed = parse_mlir_ast_module(&src);
        assert!(parsed.is_ok());
        if let Ok(m) = parsed {
            assert!(lower_ast_module_to_parsed_hlo(&m).is_ok());
        }
    }

    let rich_chlo = r"
        module @rich_chlo {
          func.func @main(%a: tensor<2x4xf32>, %b: tensor<4xf32>, %z: tensor<4xcomplex<f32>>, %z64: tensor<4xcomplex<f64>>) -> tensor<2x2xf32> {
            %cmp = chlo.broadcast_compare %a, %b {comparison_direction = #chlo<comparison_direction GT>} : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xi1>
            %sel = chlo.broadcast_select %cmp, %a, %b : (tensor<2x4xi1>, tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
            %cj = chlo.conj %z : tensor<4xcomplex<f32>> -> tensor<4xcomplex<f32>>
            %cj64 = chlo.conj %z64 : tensor<4xcomplex<f64>> -> tensor<4xcomplex<f64>>
            %cst = chlo.constant {value = dense<1.0> : tensor<2x4xf32>} : () -> tensor<2x4xf32>
            %rg = chlo.ragged_dot %a, %cst, %b : (tensor<2x4xf32>, tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x2xf32>
            %tk:2 = chlo.top_k %sel {k = 2 : i64} : tensor<2x4xf32> -> (tensor<2x2xf32>, tensor<2x2xi32>)
            %v, %i = chlo.top_k %sel {k = 2 : i64} : tensor<2x4xf32> -> (tensor<2x2xf32>, tensor<2x2xi32>)
            func.return %v : tensor<2x2xf32>
          }
        }
    ";
    let parsed_rich = parse_mlir_ast_module(rich_chlo);
    assert!(parsed_rich.is_ok());

    // Top-level CHLO op outside func.func
    let mut top_mod = AstModule {
        top_level_operations: vec![AstOperation {
            results: vec![AstOpResult {
                name: String::from("%0"),
                count: 1,
            }],
            dialect: DialectKind::Chlo,
            mnemonic: String::from("sinh"),
            op_kind: AstOpKind::ChloDecomposable(String::from("sinh")),
            operands: vec![AstOperand {
                name: String::from("%x"),
                result_index: None,
                span: TokenSpan::default(),
            }],
            regions: Vec::new(),
            successors: Vec::new(),
            attributes: BTreeMap::new(),
            signature: AstFunctionType::default(),
            location: None,
            span: TokenSpan::default(),
        }],
        ..AstModule::default()
    };
    decompose_chlo_module(&mut top_mod);
    assert!(top_mod.top_level_operations.len() > 1);
}
