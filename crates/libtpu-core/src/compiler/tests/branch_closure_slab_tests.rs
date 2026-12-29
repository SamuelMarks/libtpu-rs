//! 100% branch-closure tests for compiler frontends, passes, slabs, and panel prewarming.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{
    CompileOptionsProtoExt as _, ProgramRelocationProtoExt as _, ProtoSchemaMessage as _,
    TpuCompilationEnvironmentProtoExt as _,
};

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase6_compiler_frontends_and_passes_100_percent_branch_closure() -> LibTpuResult<()> {
    use crate::proto::generated_prost_schemas::xla::{
        hlo_buffer_donor_proto, hlo_input_output_alias_proto,
    };

    /// Selective transform hook that rejects modules named `trigger_transform_hook_err`.
    ///
    /// # Arguments
    ///
    /// * `_pass_name` - Registered pass identifier.
    /// * `ast` - Optional mutable MLIR AST module.
    /// * `hlo` - Mutable HLO module protobuf.
    fn selective_hook(
        _pass_name: &str,
        ast: Option<&mut AstModule>,
        hlo: &mut HloModuleProto,
    ) -> LibTpuResult<()> {
        if hlo.name.contains("trigger_transform_hook_err")
            || ast
                .and_then(|m| m.name.as_deref())
                .is_some_and(|n| n.contains("trigger_transform_hook_err"))
        {
            return Err(LibTpuError::CompilationFailed {
                reason: String::from("selective transform hook rejection"),
            });
        }
        Ok(())
    }
    // 1. compiler.rs: SYNTAX_ERROR substring that is NOT the exact token `SYNTAX_ERROR`,
    //    plus `module @` where AST parsing fails, plus `module @` where lowering fails
    let ok_syn = CompiledProgram::compile(
        "mlir",
        b"module @SYNTAX_ERROR_PREFIX { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
        b"",
    )?;
    assert_eq!(ok_syn.parameter_shapes.len(), 1);
    let malformed_mod = CompiledProgram::compile("mlir", b"module @bad {{{", b"")?;
    assert_eq!(malformed_mod.opcode, TpuOpCode::Identity);
    let undef_ssa_mod = CompiledProgram::compile(
        "mlir",
        b"module @undef_mod { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %x, %missing : tensor<4xf32> return %0 : tensor<4xf32> } }",
        b"",
    )?;
    assert!(
        !undef_ssa_mod.instruction_bundles.is_empty(),
        "non-empty bundles"
    );

    // 2. opcode.rs: zero-length FusedExternalInputStride::contiguous(0) and scalar(0)
    assert_eq!(FusedExternalInputStride::contiguous(0).mod_len, 1);
    assert_eq!(FusedExternalInputStride::scalar(0).repeat_inner, 1);

    // 3. hlo_bridge.rs: stablehlo_to_hlo_module_proto with precision_config
    let bridge_ast = parse_mlir_ast_module(
        r#"module @bridge_prec {
  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
%0 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo.precision<HIGH>, #stablehlo.precision<HIGHEST>]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
return %0 : tensor<2x2xf32>
  }
}"#,
    )?;
    let bridged_proto = stablehlo_to_hlo_module_proto(&bridge_ast)?;
    assert!(
        bridged_proto
            .computations
            .iter()
            .flat_map(|c| c.instructions.iter())
            .any(|i| i.precision_config.is_some())
    );

    // 4. hlo_parser.rs: hlo_proto_to_ast with empty PrecisionConfig, algorithm-only PrecisionConfig, and DefaultBf16 PrecisionConfig
    let mut hlo_p = bridged_proto;
    if let Some(comp) = hlo_p.computations.first_mut() {
        comp.instructions.push(HloInstructionProto {
            id: 90,
            name: String::from("dot_empty_pc"),
            opcode: String::from("dot"),
            shape: Some(ShapeProto {
                element_type: ElementType::F32.as_raw(),
                dimensions: vec![2, 2],
                ..ShapeProto::default()
            }),
            operand_ids: vec![1, 2],
            precision_config: Some(crate::proto::PrecisionConfig {
                operand_precision: Vec::new(),
                algorithm: 0,
            }),
            ..HloInstructionProto::default()
        });
        comp.instructions.push(HloInstructionProto {
            id: 91,
            name: String::from("dot_alg_only"),
            opcode: String::from("dot"),
            shape: Some(ShapeProto {
                element_type: ElementType::F32.as_raw(),
                dimensions: vec![2, 2],
                ..ShapeProto::default()
            }),
            operand_ids: vec![1, 2],
            precision_config: Some(crate::proto::PrecisionConfig {
                operand_precision: Vec::new(),
                algorithm: 12,
            }),
            ..HloInstructionProto::default()
        });
        comp.instructions.push(HloInstructionProto {
            id: 92,
            name: String::from("dot_default_pc"),
            opcode: String::from("dot"),
            shape: Some(ShapeProto {
                element_type: ElementType::F32.as_raw(),
                dimensions: vec![2, 2],
                ..ShapeProto::default()
            }),
            operand_ids: vec![1, 2],
            precision_config: Some(crate::proto::PrecisionConfig {
                operand_precision: vec![0, 0],
                algorithm: 0,
            }),
            ..HloInstructionProto::default()
        });
    }
    let converted_ast = hlo_proto_to_ast(&hlo_p);
    assert!(
        !converted_ast.hlo_computations.is_empty(),
        "non-empty comps"
    );

    // 5. lexer.rs: parse_instruction_attrs with PRECISION + DEFAULT, and direct parse_textual_program branches
    let def_attrs = CompiledProgram::parse_instruction_attrs(
        "%0 = f32[2,2] dot(%a, %b), precision_config={DEFAULT,DEFAULT}",
        &[],
        ElementType::F32,
    );
    assert_eq!(
        def_attrs.precision_mode,
        crate::types::PrecisionMode::DefaultBf16
    );
    let direct_mlir = CompiledProgram::parse_textual_program(
        "module @ok { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
    );
    assert_eq!(direct_mlir.parameter_shapes.len(), 1);
    let direct_empty = CompiledProgram::parse_textual_program("module @empty {}");
    assert!(
        !direct_empty.bundles.is_empty(),
        "non-empty empty-mod bundles"
    );
    let direct_hlo = CompiledProgram::parse_textual_program(
        "HloModule m\n%sub (x: f32[4]) -> f32[4] {\n  ROOT %x = f32[4] parameter(0)\n}\nENTRY %main (a: f32[4]) -> f32[4] {\n  ROOT %c = f32[4] call(%a), to_apply=%sub\n}",
    );
    assert!(!direct_hlo.bundles.is_empty(), "non-empty hlo bundles");

    // 6. parser.rs: classify_ast_operation reduce applies_op variants + Phase 3/6 opcodes + custom assembly batching_dims/applies/number-colon
    for (ap_op, expected) in [
        ("stablehlo.maximum", TpuOpCode::ReduceMax),
        ("stablehlo.max", TpuOpCode::ReduceMax),
        ("stablehlo.minimum", TpuOpCode::ReduceMin),
        ("stablehlo.min", TpuOpCode::ReduceMin),
        ("stablehlo.and", TpuOpCode::And),
        ("stablehlo.or", TpuOpCode::Or),
    ] {
        let mut attrs = std::collections::BTreeMap::new();
        attrs.insert(
            String::from("applies_op"),
            MlirAttribute::String(String::from(ap_op)),
        );
        assert_eq!(
            classify_ast_operation(
                DialectKind::StableHlo,
                "reduce",
                ElementType::F32,
                &attrs,
                &[]
            ),
            AstOpKind::HardwareOp(expected)
        );
    }
    for (mnem, expected) in [
        ("erf_inv", TpuOpCode::ErfInv),
        ("threefry2x32_fused", TpuOpCode::Threefry2x32Fused),
        ("fused_elementwise", TpuOpCode::FusedElementwise),
        ("diagonal_extract", TpuOpCode::DiagonalExtract),
        ("trace_sum", TpuOpCode::TraceSum),
        ("outer_product_f32", TpuOpCode::OuterProductF32),
    ] {
        assert_eq!(
            classify_ast_operation(
                DialectKind::StableHlo,
                mnem,
                ElementType::F32,
                &std::collections::BTreeMap::new(),
                &[]
            ),
            AstOpKind::HardwareOp(expected)
        );
    }
    let custom_asm_ast = parse_mlir_ast_module(
        r"module @custom_asm {
  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>, %c: complex<f32>, %d: complex<f64>) -> tensor<2xf32> {
%0 = stablehlo.dot_general %a, %b, batching_dims = [0] x [0], contracting_dims = [1] precision = [DEFAULT] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2xf32>
return %0 : tensor<2xf32>
  }
}",
    )?;
    assert_eq!(custom_asm_ast.functions.len(), 1);
    let attr_toks = HloLexer::tokenize_spanned("0 : complex<f32>");
    let mut attr_parser = MlirModuleParser::new(&attr_toks);
    let parsed_int_attr = attr_parser.parse_attribute()?;
    assert!(matches!(parsed_int_attr, MlirAttribute::Integer { .. }));
    assert!(
        parse_mlir_ast_module(
            r"module @custom_applies_non_ident {
  func.func @main(%a: tensor<2x2xf32>, %init: tensor<f32>) -> tensor<2xf32> {
%1 = stablehlo.reduce(%a init: %init) applies 0 across dimensions = [1] : (tensor<2x2xf32>, custom_ty<f32>) -> tensor<2xf32>
return %1 : tensor<2xf32>
  }
}",
        )
        .is_err()
    );

    // 7. passes.rs: shape inference on DiagonalExtract / TraceSum / OuterProductF32 + CompareEq CSE
    let mut p_prog = CompiledProgram::compile(
        "mlir",
        b"module @p { func.func @main(%a: tensor<4x4xf32>, %v: tensor<4xf32>) -> tensor<4x4xf32> { return %a : tensor<4x4xf32> } }",
        b"",
    )?;
    let sh_4x4 = Shape::new(ElementType::F32, vec![4, 4], None, None)?;
    p_prog.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DiagonalExtract,
            operand_slots: vec![0],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::TraceSum,
            operand_slots: vec![0],
            output_slot: 3,
            sync_flag_id: 2,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::OuterProductF32,
            operand_slots: vec![1, 1],
            output_slot: 4,
            sync_flag_id: 3,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![1, 0],
            output_slot: 5,
            sync_flag_id: 4,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_4x4.clone(), sh_4x4],
                comparison_direction: String::from("EQ"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::CompareEq,
            operand_slots: vec![1, 0],
            output_slot: 6,
            sync_flag_id: 5,
            attrs: InstructionAttrs {
                comparison_direction: String::from("LT"),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 5,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![1, 0],
            output_slot: 7,
            sync_flag_id: 6,
            attrs: InstructionAttrs::default(),
        },
    ];
    p_prog.output_slots = vec![2, 3, 4, 5, 6, 7];
    p_prog.pass_hlo_verification_and_shape_inference();
    // Clear input_shapes on bundle 5 to exercise `bundle.attrs.input_shapes.len() == 2` false branch in CSE
    if let Some(last_add) = p_prog.instruction_bundles.get_mut(5) {
        last_add.attrs.input_shapes.clear();
    }
    p_prog.pass_common_subexpression_elimination();
    assert_eq!(p_prog.instruction_bundles.len(), 6);

    // Verify 0.0.55 & 0.0.54 DeepSea compiler hash & TpuRuntimeAbiProto feature map
    let rt_abi_55 = current_tpu_runtime_abi_proto_0_0_55();
    assert_eq!(
        rt_abi_55.base_abi_version,
        TPU_RUNTIME_BASE_ABI_VERSION_0_0_55
    );
    assert_eq!(rt_abi_55.compiler_hash, DEEPSEA_COMPILER_HASH_0_0_55);
    assert!(is_compatible_deepsea_compiler_hash(
        DEEPSEA_COMPILER_HASH_0_0_55
    ));
    let rt_abi = current_tpu_runtime_abi_proto_0_0_54();
    assert_eq!(rt_abi.base_abi_version, TPU_RUNTIME_BASE_ABI_VERSION_0_0_54);
    assert_eq!(rt_abi.compiler_hash, DEEPSEA_COMPILER_HASH_0_0_54);
    assert_eq!(rt_abi.hardware_abi_versions.len(), 5);
    assert_eq!(
        rt_abi.host_command_abi_versions.len(),
        TPU_RUNTIME_ABI_FEATURE_MAP_0_0_54.len()
    );
    assert!(is_compatible_deepsea_compiler_hash(""));
    assert!(is_compatible_deepsea_compiler_hash(
        DEEPSEA_COMPILER_HASH_0_0_54
    ));
    assert!(is_compatible_deepsea_compiler_hash(
        LEGACY_DEEPSEA_COMPILER_HASH_0_0_53
    ));
    assert!(!is_compatible_deepsea_compiler_hash("incompatible_hash"));

    // Cover `can_use_cache == false` + failing transform hook (`676 ?`), `ML\xefR`-prefixed binary HLO (`448-470`),
    // `extract_mlir_buffer_donations`, `parse_textual_sig_buffer_donations`, and `hlo_bridge` buffer donations:
    global_xla_transform_registry().register_transform(
        "cov_selective_hook",
        0xCAFE,
        Some(selective_hook),
    )?;
    let ok_res = CompiledProgram::compile(
        "mlir",
        b"module @cov_hook_ok { func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> { return %x : tensor<2xf32> } }",
        &[],
    );
    let err_res = CompiledProgram::compile(
        "mlir",
        b"module @trigger_transform_hook_err { func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> { return %x : tensor<2xf32> } }",
        &[],
    );
    let _ = global_xla_transform_registry().unregister_transform("cov_selective_hook");
    assert!(ok_res.is_ok());
    assert!(err_res.is_err());

    // `ML\xefR`-prefixed `HloModuleProto` and `HloModuleProtoWithConfig` (`441-470`)
    let simple_hlo = HloModuleProto {
        name: String::from("prefixed_hlo"),
        entry_computation_name: String::from("main"),
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            name: String::from("main"),
            id: 1,
            root_id: 10,
            instructions: vec![HloInstructionProto {
                id: 10,
                name: String::from("p0"),
                opcode: String::from("parameter"),
                parameter_number: 0,
                shape: Some(ShapeProto {
                    element_type: ElementType::F32.as_raw(),
                    dimensions: vec![4],
                    ..ShapeProto::default()
                }),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let mut mlir_magic_hlo = MLIR_BYTECODE_MAGIC.to_vec();
    mlir_magic_hlo.extend(simple_hlo.encode_proto());
    assert!(CompiledProgram::compile("hlo", &mlir_magic_hlo, &[]).is_ok());

    let wrapped_hlo = HloModuleProtoWithConfig {
        hlo_module: Some(simple_hlo.clone()),
        ..HloModuleProtoWithConfig::default()
    };
    let wrapped_bytes = wrapped_hlo.encode_proto();
    assert!(hlo_bridge::try_decode_binary_hlo_module_fast(b"   ").is_none());
    assert!(hlo_bridge::try_decode_binary_hlo_module_fast(b"// comment").is_none());
    assert!(hlo_bridge::try_decode_binary_hlo_module_fast(b"# attr").is_none());
    assert!(hlo_bridge::try_decode_binary_hlo_module_fast(b"%0 = add").is_none());
    assert!(hlo_bridge::try_decode_binary_hlo_module_fast(&wrapped_bytes).is_some());
    let mut mlir_magic_wrapped = MLIR_BYTECODE_MAGIC.to_vec();
    mlir_magic_wrapped.extend(wrapped_bytes);
    assert!(CompiledProgram::compile("hlo_with_config", &mlir_magic_wrapped, &[]).is_ok());

    // Exercise `extract_mlir_buffer_donations` (`Some(ast)` + `None` textual fallback + `alias_passthrough_params`)
    let sh4 = Shape::new(ElementType::F32, vec![4], None, None)?;
    let sh8 = Shape::new(ElementType::F32, vec![512], None, None)?;
    let mut ast_don = parse_unified_ast_module(
        "module { func.func @helper(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>, %d: tensor<4xf32>, %e: tensor<4xf32>, %f: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) { return %a, %b, %c, %f : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32> } }",
    )?;
    if let Some(f0) = ast_don.functions.first_mut() {
        if let Some(a0) = f0.arguments.get_mut(0) {
            a0.attrs.insert(
                String::from("tf.aliasing_output"),
                MlirAttribute::String(String::from("0")),
            );
            a0.attrs
                .insert(String::from("jax.buffer_donor"), MlirAttribute::Bool(true));
        }
        if let Some(a1) = f0.arguments.get_mut(1) {
            a1.attrs.insert(
                String::from("tf.aliasing_output"),
                MlirAttribute::DenseI64Array(vec![1]),
            );
            a1.attrs.insert(
                String::from("jax.buffer_donor"),
                MlirAttribute::Integer {
                    value: 1,
                    ty: Some(ElementType::S32),
                },
            );
        }
        if let Some(a2) = f0.arguments.get_mut(2) {
            a2.attrs.insert(
                String::from("jax.buffer_donor"),
                MlirAttribute::String(String::from("true")),
            );
        }
        if let Some(a3) = f0.arguments.get_mut(3) {
            a3.attrs.insert(
                String::from("jax.buffer_donor"),
                MlirAttribute::DenseI64Array(vec![0]),
            );
        }
        if let Some(a4) = f0.arguments.get_mut(4) {
            // Duplicate target output `0` (already claimed) + donor fallback when no free matching output remains
            a4.attrs.insert(
                String::from("tf.aliasing_output"),
                MlirAttribute::Integer {
                    value: 0,
                    ty: Some(ElementType::S32),
                },
            );
            a4.attrs
                .insert(String::from("jax.buffer_donor"), MlirAttribute::Bool(true));
        }
    }
    let ast_pairs = CompiledProgram::extract_mlir_buffer_donations(
        Some(&ast_don),
        "",
        &[
            sh4.clone(),
            sh4.clone(),
            sh4.clone(),
            sh8.clone(),
            sh8.clone(),
            sh4.clone(),
        ],
        &[sh4.clone(), sh4.clone(), sh4.clone(), sh4.clone()],
        &[0, 1, 2, 5, 3, 99],
        true,
    );
    assert_eq!(ast_pairs.len(), 4);
    // Out-of-range `tf.aliasing_output = 99` + donor out of `parameter_shapes` range (`729 F`, `778 F`, `803 F`)
    let mut ast_oob = ast_don.clone();
    if let Some(f0) = ast_oob.functions.first_mut()
        && let Some(a0) = f0.arguments.first_mut()
    {
        a0.attrs.insert(
            String::from("tf.aliasing_output"),
            MlirAttribute::String(String::from("99")),
        );
    }
    let _ = CompiledProgram::extract_mlir_buffer_donations(
        Some(&ast_oob),
        "",
        std::slice::from_ref(&sh8),
        std::slice::from_ref(&sh4),
        &[0, 99],
        true,
    );

    let mut ast_dup_out = ast_don.clone();
    if let Some(f) = ast_dup_out.functions.first_mut() {
        f.arguments.truncate(2);
        for arg in &mut f.arguments {
            arg.attrs.clear();
            arg.attrs.insert(
                String::from("tf.aliasing_output"),
                MlirAttribute::String(String::from("0")),
            );
        }
    }
    let dup_ast_pairs = CompiledProgram::extract_mlir_buffer_donations(
        Some(&ast_dup_out),
        "",
        &[sh4.clone(), sh4.clone()],
        std::slice::from_ref(&sh4),
        &[1],
        true,
    );
    assert_eq!(dup_ast_pairs.len(), 1);

    let txt_dup_sig = "module {\n  func.func @main(%a: tensor<4xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<4xf32> {tf.aliasing_output = 0 : i32}) -> tensor<4xf32>\n}";
    let dup_txt_pairs = CompiledProgram::extract_mlir_buffer_donations(
        None,
        txt_dup_sig,
        &[sh4.clone(), sh4.clone()],
        std::slice::from_ref(&sh4),
        &[1],
        true,
    );
    assert_eq!(dup_txt_pairs.len(), 1);

    let txt_sig = "module {\n  func.func @main(%a: tensor<4xf32> {tf.aliasing_output = 0 : i32, meta = [1, 2]}, %b: tensor<4xf32> {jax.buffer_donor = true}, %c: tensor<512xf32> {tf.aliasing_output = 0 : i32, jax.buffer_donor = false}, %d: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>)\n}";
    let txt_pairs = CompiledProgram::extract_mlir_buffer_donations(
        None,
        txt_sig,
        &[sh4.clone(), sh4.clone(), sh8.clone(), sh4.clone()],
        &[sh4.clone(), sh4.clone(), sh4.clone()],
        &[0, 1, 3],
        true,
    );
    assert_eq!(txt_pairs.len(), 3);
    for edge_txt in [
        "module { // tf.aliasing_output without func signature }",
        "module {\n  func.func @no_open_paren jax.buffer_donor\n}",
        "module {\n  func.func @no_close_paren(%a: tensor<4xf32> {jax.buffer_donor = true}\n}",
        "module {\n  func.func @edges(%a: tensor<4xf32> {tf.aliasing_output}, %b: tensor<4xf32> {tf.aliasing_output = bad}, %c: tensor<4xf32> {tf.aliasing_output = 99}, %d: tensor<512xf32> {tf.aliasing_output = 0}, ) -> tensor<4xf32>\n}",
    ] {
        let _ = CompiledProgram::extract_mlir_buffer_donations(
            None,
            edge_txt,
            &[sh4.clone(), sh4.clone(), sh4.clone(), sh8.clone()],
            std::slice::from_ref(&sh4),
            &[99],
            true,
        );
    }

    // Exercise `hlo_bridge::extract_buffer_donations_from_hlo_proto` across all branches
    let mut hlo_don_proto = simple_hlo;
    hlo_don_proto.input_output_alias = Some(crate::proto::HloInputOutputAliasProto {
        entries: vec![
            hlo_input_output_alias_proto::AliasEntryProto {
                output_shape_index: vec![0],
                parameter_number: -1,
                parameter_shape_index: Vec::new(),
                kind: 2,
            },
            hlo_input_output_alias_proto::AliasEntryProto {
                output_shape_index: vec![0],
                parameter_number: 0,
                parameter_shape_index: Vec::new(),
                kind: 2,
            },
            // Duplicate parameter `0` (`!claimed_params.contains(&p_idx)` -> `F`)
            hlo_input_output_alias_proto::AliasEntryProto {
                output_shape_index: vec![1],
                parameter_number: 0,
                parameter_shape_index: Vec::new(),
                kind: 1,
            },
            // Out-of-range parameter `99` (`(Some(p_sh), Some(o_sh))` -> `F`)
            hlo_input_output_alias_proto::AliasEntryProto {
                output_shape_index: vec![1],
                parameter_number: 99,
                parameter_shape_index: Vec::new(),
                kind: 1,
            },
            // Mismatched shape (`sh8` vs `sh4`)
            hlo_input_output_alias_proto::AliasEntryProto {
                output_shape_index: Vec::new(),
                parameter_number: 2,
                parameter_shape_index: Vec::new(),
                kind: 1,
            },
            // Duplicate output `0` with matching shape (`!claimed_outputs.contains(&o_idx)` -> `F`)
            hlo_input_output_alias_proto::AliasEntryProto {
                output_shape_index: vec![0],
                parameter_number: 3,
                parameter_shape_index: Vec::new(),
                kind: 1,
            },
        ],
    });
    hlo_don_proto.buffer_donor = Some(crate::proto::HloBufferDonorProto {
        entries: vec![
            hlo_buffer_donor_proto::BufferDonorEntryProto {
                parameter_number: -1,
                parameter_shape_index: Vec::new(),
            },
            hlo_buffer_donor_proto::BufferDonorEntryProto {
                parameter_number: 0, // already claimed
                parameter_shape_index: Vec::new(),
            },
            hlo_buffer_donor_proto::BufferDonorEntryProto {
                parameter_number: 99, // out of range
                parameter_shape_index: Vec::new(),
            },
            hlo_buffer_donor_proto::BufferDonorEntryProto {
                parameter_number: 1, // matches output 1
                parameter_shape_index: Vec::new(),
            },
            hlo_buffer_donor_proto::BufferDonorEntryProto {
                parameter_number: 2, // `sh8` mismatches remaining `sh4`
                parameter_shape_index: Vec::new(),
            },
        ],
    });
    let hlo_pairs = hlo_bridge::extract_buffer_donations_from_hlo_proto(
        &hlo_don_proto,
        &[sh4.clone(), sh4.clone(), sh8, sh4.clone(), sh4.clone()],
        &[sh4.clone(), sh4.clone(), sh4.clone(), sh4],
        &[3, 1, 2, 4, 99],
        true,
    );
    assert_eq!(hlo_pairs.len(), 3);

    // Compile `HloModuleProtoWithConfig` wire bytes passed under `"mlir"` format
    let wrapped_hlo = HloModuleProtoWithConfig {
        hlo_module: Some(HloModuleProto {
            name: String::from("wrapped_mlir_hlo"),
            entry_computation_name: String::from("main"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                id: 1,
                root_id: 2,
                instructions: vec![
                    HloInstructionProto {
                        name: String::from("p0"),
                        opcode: String::from("parameter"),
                        id: 1,
                        parameter_number: 0,
                        shape: Some(ShapeProto {
                            element_type: 11,
                            dimensions: vec![4],
                            ..ShapeProto::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        name: String::from("root"),
                        opcode: String::from("negate"),
                        id: 2,
                        operand_ids: vec![1],
                        shape: Some(ShapeProto {
                            element_type: 11,
                            dimensions: vec![4],
                            ..ShapeProto::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        }),
        ..HloModuleProtoWithConfig::default()
    };
    let wrapped_bytes = prost::Message::encode_to_vec(&wrapped_hlo);
    let compiled_wrapped = CompiledProgram::compile("mlir", &wrapped_bytes, b"")?;
    assert_eq!(compiled_wrapped.name, "wrapped_mlir_hlo");
    Ok(())
}

/// Verifies `MlirDenseResourceBorrowError` propagation during compilation and `constant_slab` `Blake3` resident digest hashing in
///
/// [`CompiledProgram::compute_unsealed_resident_hash64`].
#[test]
fn test_compile_dense_resource_borrow_error_and_constant_slab_resident_hash() -> LibTpuResult<()> {
    let truncated_res_mlir = concat!(
        "module @bad_res {\n",
        "  func.func @main() -> tensor<16xf32> {\n",
        "    %0 = stablehlo.constant dense_resource<w> : tensor<16xf32>\n",
        "    return %0 : tensor<16xf32>\n",
        "  }\n",
        "}\n",
        "{-#\n",
        "  dialect_resources: {\n",
        "    builtin: {\n",
        "      w: \"0x080000000000803F\"\n",
        "    }\n",
        "  }\n",
        "#-}\n",
    );
    let err = CompiledProgram::compile("mlir", truncated_res_mlir.as_bytes(), b"");
    assert!(matches!(
        err,
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));

    let mut hex_blob = String::from("0x08000000");
    hex_blob.push_str(&"0000803F".repeat(1024));
    let large_res_mlir = format!(
        "module @large_slab_res {{\n\
           func.func @main(%x: tensor<1024xf32>) -> tensor<1024xf32> {{\n\
             %w = stablehlo.constant dense_resource<w> : tensor<1024xf32>\n\
             %y = stablehlo.add %x, %w : tensor<1024xf32>\n\
             return %y : tensor<1024xf32>\n\
           }}\n\
         }}\n\
         {{-#\n\
           dialect_resources: {{\n\
             builtin: {{\n\
               w: \"{hex_blob}\"\n\
             }}\n\
           }}\n\
         #-}}\n"
    );
    let mut prog = CompiledProgram::compile("mlir", large_res_mlir.as_bytes(), b"")?;
    assert!(
        prog.instruction_bundles
            .iter()
            .any(|b| b.attrs.constant_slab.is_some())
    );
    prog.seal_resident_hash64();
    assert!(prog.sealed_resident_hash64 >= 1);
    Ok(())
}

/// Verifies LLVM MLIR v6 `MlirDenseResourceBorrowError` propagation and borrowed slab fast-path lowering in [`CompiledProgram::compile`],
///
/// plus all guard branches of [`CompiledProgram::prewarm_stationary_weight_panels`].
#[test]
fn test_compile_v6_borrow_error_and_prewarm_stationary_weight_panels() -> LibTpuResult<()> {
    let mut trunc_v6 = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
    trunc_v6.extend(encode_mlir_prefix_varint(6));
    trunc_v6.extend_from_slice(b"MLIR20.0.0\0");
    trunc_v6.push(5);
    trunc_v6.extend(encode_mlir_prefix_varint(512));
    trunc_v6.extend_from_slice(&[1, 2, 3, 4]);
    assert!(matches!(
        CompiledProgram::compile("mlir", &trunc_v6, b""),
        Err(LibTpuError::MlirDenseResourceBorrowError(_))
    ));

    let base_mlir = concat!(
        "module @prewarm_panels {\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    return %x : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let mut prog = CompiledProgram::compile("mlir", base_mlir.as_bytes(), b"")?;
    let slab_2k = AlignedTensorSlab::from_vec(vec![0_u8; 2048]);
    let sh_1d = Shape::new(ElementType::Bf16, vec![32], None, None)?;
    let mut sh_neg_k = Shape::new(ElementType::Bf16, vec![32, 32], None, None)?;
    sh_neg_k.dims = vec![-1, 32];
    let mut sh_neg_n = Shape::new(ElementType::Bf16, vec![32, 32], None, None)?;
    sh_neg_n.dims = vec![32, -1];
    let sh_valid_2d = Shape::new(ElementType::Bf16, vec![32, 32], None, None)?;

    let mk_dot = |pc: u32, operands: Vec<usize>, out: usize| TpuInstructionBundle {
        pc_offset: pc,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: operands,
        output_slot: out,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            dot_rhs_batch_dims: Vec::new(),
            dot_rhs_contracting_dims: vec![0],
            ..InstructionAttrs::default()
        },
    };
    let mk_const = |pc: u32, out: usize, slab: Option<AlignedTensorSlab>, shape: Option<Shape>| {
        TpuInstructionBundle {
            pc_offset: pc,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: out,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                constant_slab: slab,
                output_shape: shape,
                ..InstructionAttrs::default()
            },
        }
    };

    prog.instruction_bundles = vec![
        mk_dot(0, vec![0], 10),
        mk_dot(1, vec![0, 1], 11),
        mk_dot(2, vec![0, 2], 12),
        mk_dot(3, vec![0, 3], 13),
        mk_dot(4, vec![0, 4], 14),
        mk_dot(5, vec![0, 5], 15),
        mk_const(6, 1, Some(slab_2k.clone()), None),
        mk_const(7, 2, Some(slab_2k.clone()), Some(sh_1d)),
        mk_const(8, 3, Some(slab_2k.clone()), Some(sh_neg_k)),
        mk_const(9, 4, Some(slab_2k.clone()), Some(sh_neg_n)),
        mk_const(10, 5, Some(slab_2k), Some(sh_valid_2d)),
    ];
    prog.prewarm_stationary_weight_panels();

    // Exercise cross-crate rlib instantiation branches in `libtpu-compiler` & `libtpu-proto`
    let borrowed_attr = MlirAttribute::BorrowedDenseSlab {
        slab: AlignedTensorSlab::from_vec(vec![0_u8; 4]),
        tensor_type: None,
    };
    assert!(
        borrowed_attr
            .to_mlir_string()
            .contains("__libtpu_slab_len_4")
    );
    assert_eq!(lexer::floor_utf8_char_boundary("", 0), 0);
    assert_eq!(lexer::floor_utf8_char_boundary("é", 1), 0);
    let mut mixed_hex = vec![b'a'; 131_072];
    mixed_hex.extend(std::iter::repeat_n(b'Z', 131_072));
    assert!(lexer::decode_hex_nibble_slice_parallel(&mixed_hex).is_none());
    assert_eq!(lexer::hex_char_to_nibble('A'), Some(10));
    let mut unterm_hex = "\"0x1234";
    assert!(lexer::winnow_lex_string_or_hex(&mut unterm_hex).is_err());
    let mut esc_hex = "\"0x12\\x34\"";
    assert!(lexer::winnow_lex_string_or_hex(&mut esc_hex).is_ok());

    let oob_reloc = crate::proto::ProgramRelocationProto {
        bundle: 99,
        ..crate::proto::ProgramRelocationProto::default()
    };
    let mut tiny_imem = [0_u8; 8];
    oob_reloc.apply_to_imem(&mut tiny_imem, &[], &[]);

    let env_proto = crate::proto::TpuCompilationEnvironmentProto {
        xla_tpu_scoped_vmem_limit_sweep_profile_path: Some(String::from(
            "xla_tpu_scoped_vmem_limit_kib=32768;xla_tpu_scoped_vmem_limit_kib=bad;other=1",
        )),
        ..crate::proto::TpuCompilationEnvironmentProto::default()
    };
    let mut vmem_kib = 16_384_u64;
    let mut flag_map = std::collections::BTreeMap::new();
    env_proto.apply_to_flag_map_in_schema(
        "xla.jellyfish.TpuCompilationEnvironment",
        &mut vmem_kib,
        &mut flag_map,
    );
    assert_eq!(vmem_kib, 32_768);
    Ok(())
}
