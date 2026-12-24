//! Property-based shape round-trips and exhaustive pass/codec/lexer/parser tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_compiler_structured_ast_passes_and_lexer_branches() {
    // 1. Lexer / legacy textual parser branches (`permutation`, scalar `dense<2.5> : tensor<1xf32>`, `return `)
    let perm_attrs = CompiledProgram::parse_instruction_attrs(
        "permutation = [1, 0], dense<2.5> : tensor<1xf32>",
        &[],
        ElementType::F32,
    );
    assert_eq!(perm_attrs.permutation, vec![1, 0]);
    assert_eq!(perm_attrs.constant_bytes.len(), 4);
    let ret_prog = CompiledProgram::parse_textual_program(
        "func @m(%a: tensor<4xf32>) -> tensor<4xf32> {\n  %0 = add %a, %a : tensor<4xf32>\n  return %0 : tensor<4xf32>\n}",
    );
    assert_eq!(ret_prog.bundles.len(), 1);

    // 2. HloParser AST lowering for Call, While, Conditional (case & if), SPMDShardToFullShape, conv_dims, padding_flat, lhs/rhs_contracting_dimensions
    let rich_mlir = r#"module @rich_ast attributes {mhlo.num_partitions = 2 : i32} {
        func.func private @callee(%x: tensor<4xf32>) -> tensor<4xf32> {
            %d = stablehlo.add %x, %x : tensor<4xf32>
            func.return %d : tensor<4xf32>
        }
        func.func @main(%arg0: tensor<4xf32>, %idx: tensor<i32>, %pred: tensor<i1>, %img: tensor<1x4x4x2xf32>, %ker: tensor<2x2x2x2xf32>, %m0: tensor<2x2xf32>, %m1: tensor<2x2xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
            %called = func.call @callee(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
            %lim = stablehlo.constant dense<4.0> : tensor<4xf32>
            %w = "stablehlo.while"(%called) ({
              ^bb0(%s: tensor<4xf32>):
                %cmp = stablehlo.compare LT, %s, %lim : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                stablehlo.return %cmp : tensor<4xi1>
            }, {
              ^bb0(%s: tensor<4xf32>):
                %nx = stablehlo.add %s, %arg0 : tensor<4xf32>
                stablehlo.return %nx : tensor<4xf32>
            }) : (tensor<4xf32>) -> tensor<4xf32>
            %cs = "stablehlo.case"(%idx, %w) ({
              ^bb0(%b0: tensor<4xf32>):
                stablehlo.return %b0 : tensor<4xf32>
            }, {
              ^bb0(%b1: tensor<4xf32>):
                %t1 = stablehlo.multiply %b1, %b1 : tensor<4xf32>
                stablehlo.return %t1 : tensor<4xf32>
            }) : (tensor<i32>, tensor<4xf32>) -> tensor<4xf32>
            %if_out = "stablehlo.if"(%pred) ({
                stablehlo.return %cs : tensor<4xf32>
            }, {
                stablehlo.return %w : tensor<4xf32>
            }) : (tensor<i1>) -> tensor<4xf32>
            %conv = "stablehlo.convolution"(%img, %ker) {conv_dims = [0, 3, 2, 3, 0, 3], input_spatial_dims = [1, 2], kernel_spatial_dims = [0, 1], output_spatial_dims = [1, 2], padding_flat = [1, 1, 0, 0]} : (tensor<1x4x4x2xf32>, tensor<2x2x2x2xf32>) -> tensor<1x5x3x2xf32>
            %conv_short_pad = "stablehlo.convolution"(%img, %ker) {padding_flat = [1]} : (tensor<1x4x4x2xf32>, tensor<2x2x2x2xf32>) -> tensor<1x4x4x2xf32>
            %conv_pre_pad = "stablehlo.convolution"(%img, %ker) {edge_padding_low = [0, 0], padding_flat = [1, 1]} : (tensor<1x4x4x2xf32>, tensor<2x2x2x2xf32>) -> tensor<1x4x4x2xf32>
            %dot = "stablehlo.dot_general"(%m0, %m1) {lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0], lhs_batching_dimensions = [], rhs_batching_dimensions = []} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
            %dot_batched = "stablehlo.dot_general"(%m0, %m1) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>, lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2xf32>
            %ext_call = func.call @external_unregistered(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
            %missing_arg_call = func.call @callee() : () -> tensor<4xf32>
            %w_1reg = "stablehlo.while"(%arg0) ({
                stablehlo.return %pred : tensor<i1>
            }) : (tensor<4xf32>) -> tensor<4xf32>
            %w_empty_blks = "stablehlo.while"(%arg0) ({}, {}) : (tensor<4xf32>) -> tensor<4xf32>
            %w_extra_args = "stablehlo.while"(%arg0) ({
              ^bb0(%s0: tensor<4xf32>, %s1: tensor<4xf32>):
                stablehlo.return %pred : tensor<i1>
            }, {
              ^bb0(%s0: tensor<4xf32>, %s1: tensor<4xf32>):
                stablehlo.return %s0 : tensor<4xf32>
            }) : (tensor<4xf32>) -> tensor<4xf32>
            %if_1reg = "stablehlo.if"(%pred) ({
                stablehlo.return %arg0 : tensor<4xf32>
            }) : (tensor<i1>) -> tensor<4xf32>
            %if_empty_blks = "stablehlo.if"(%pred) ({}, {}) : (tensor<i1>) -> tensor<4xf32>
            %cs_no_branch_op = "stablehlo.case"(%idx) ({
              ^bb0(%b0: tensor<4xf32>):
                stablehlo.return %arg0 : tensor<4xf32>
            }, {
              ^bb0(%b1: tensor<4xf32>):
                stablehlo.return %arg0 : tensor<4xf32>
            }) : (tensor<i32>) -> tensor<4xf32>
            %spmd_no_op = stablehlo.custom_call @SPMDShardToFullShape() {call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{manual}"} : () -> tensor<4xf32>
            %spmd_out = stablehlo.custom_call @SPMDShardToFullShape(%if_out) {call_target_name = "SPMDShardToFullShape"} : (tensor<4xf32>) -> tensor<8xf32>
            %keep = stablehlo.add %spmd_no_op, %if_out : tensor<4xf32>
            func.return %spmd_out, %keep : tensor<8xf32>, tensor<4xf32>
        }
    }"#;
    let compiled = CompiledProgram::compile("mlir", rich_mlir.as_bytes(), b"");
    assert!(compiled.is_ok());

    // 3. Cover `passes.rs`: `SPMDShardToFullShape` with `output_shape: None` & `out_idx` > `output_shapes.len()`,
    //    `pack_independent_vliw_bundles` `src2_vreg == first_dst`, and CSE + DCE over nested `While` & `Conditional`
    if let Ok(mut prog) = compiled {
        prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 50,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 50,
            sync_flag_id: 51,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                output_shape: None,
                ..InstructionAttrs::default()
            },
        });
        prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 51,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 51,
            sync_flag_id: 52,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                output_shape: Some(Shape {
                    element_type: ElementType::F32,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: crate::types::MemoryLayout::default_tpu_tiled(1),
                }),
                ..InstructionAttrs::default()
            },
        });
        prog.output_slots.push(50);
        prog.output_slots.push(51);
        prog.num_partitions = 2;
        prog.pass_spmd_sharding_propagation();
        prog.pass_spmd_partitioning();

        // CSE + DCE with duplicate pure ops feeding `While` (`while_state_slots` live, `output_slot` not in `output_slots`)
        // and `Conditional` (`conditional_result_slots` live, `output_slot` not in `output_slots`)
        let f32_4 = Shape {
            element_type: ElementType::F32,
            dims: vec![4],
            dynamic_dims: vec![false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(1),
        };
        let mut cse_prog = prog.clone();
        cse_prog.parameter_shapes = vec![f32_4.clone()];
        cse_prog.output_shapes = vec![f32_4.clone(), f32_4];
        cse_prog.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::ExpF32,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::ExpF32,
                operand_slots: vec![0],
                output_slot: 2,
                sync_flag_id: 2,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::While,
                operand_slots: vec![2],
                output_slot: 90,
                sync_flag_id: 3,
                attrs: InstructionAttrs {
                    while_state_slots: vec![3],
                    while_cond_slot: Some(2),
                    while_body_slots: vec![2],
                    sub_computations: vec![vec![TpuInstructionBundle {
                        pc_offset: 0,
                        opcode: TpuOpCode::NegF32,
                        operand_slots: vec![2],
                        output_slot: 4,
                        sync_flag_id: 1,
                        attrs: InstructionAttrs::default(),
                    }]],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::Conditional,
                operand_slots: vec![2],
                output_slot: 91,
                sync_flag_id: 4,
                attrs: InstructionAttrs {
                    conditional_result_slots: vec![5],
                    branch_output_slots: vec![vec![2]],
                    sub_computations: vec![Vec::new()],
                    ..InstructionAttrs::default()
                },
            },
        ];
        cse_prog.output_slots = vec![3, 5];
        cse_prog.pass_common_subexpression_elimination();
        cse_prog.pass_dead_code_elimination();
        assert_eq!(cse_prog.instruction_bundles.len(), 3);

        // Pack independent VLIW bundles where `second.vector_slots[0].src2_vreg == first_dst`
        let vliw_prog = CompiledProgram {
            instruction_bundles: vec![
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::AddF32,
                    operand_slots: vec![0, 0],
                    output_slot: 3,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs::default(),
                },
                TpuInstructionBundle {
                    pc_offset: 1,
                    opcode: TpuOpCode::Select,
                    operand_slots: vec![0, 1, 3],
                    output_slot: 4,
                    sync_flag_id: 2,
                    attrs: InstructionAttrs::default(),
                },
            ],
            ..cse_prog
        };
        assert_eq!(vliw_prog.pack_independent_vliw_bundles().len(), 2);

        // Deterministic constant-folding coverage across all foldable unary & binary opcodes
        let mut cf_prog = prog;
        cf_prog.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                constant_bytes: ElementType::F32.pack_from_f64_slice(&[4.0]),
                ..InstructionAttrs::default()
            },
        }];
        let mut next_out = 2_usize;
        for u_op in [
            TpuOpCode::Abs,
            TpuOpCode::ExpF32,
            TpuOpCode::TanhF32,
            TpuOpCode::Sqrt,
            TpuOpCode::NegF32,
        ] {
            cf_prog.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: u32::try_from(next_out).unwrap_or(0),
                opcode: u_op,
                operand_slots: vec![1],
                output_slot: next_out,
                sync_flag_id: 1,
                attrs: InstructionAttrs::default(),
            });
            next_out += 1;
        }
        for b_op in [
            TpuOpCode::AddF32,
            TpuOpCode::SubF32,
            TpuOpCode::MaxF32,
            TpuOpCode::MinF32,
            TpuOpCode::MulF32,
        ] {
            cf_prog.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: u32::try_from(next_out).unwrap_or(0),
                opcode: b_op,
                operand_slots: vec![1, 1],
                output_slot: next_out,
                sync_flag_id: 1,
                attrs: InstructionAttrs::default(),
            });
            next_out += 1;
        }
        cf_prog.pass_constant_folding();
        assert!(
            cf_prog
                .instruction_bundles
                .iter()
                .all(|b| b.opcode == TpuOpCode::Constant)
        );
    }
}

proptest::proptest! {
    #[test]
    fn proptest_winnow_tensor_shape_and_compiler_roundtrip(
        d0 in 1_i64..32,
        d1 in 1_i64..32,
    ) {
        let mlir_spec = format!("tensor<{d0}x{d1}xf32>");
        let parsed_mlir = CompiledProgram::parse_tensor_type(&mlir_spec);
        proptest::prop_assert!(parsed_mlir.is_ok());
        if let Ok(sh) = parsed_mlir {
            proptest::prop_assert_eq!(sh.dims, vec![d0, d1]);
            proptest::prop_assert_eq!(sh.element_type, ElementType::F32);
        }

        let hlo_spec = format!("bf16[{d0},{d1}]{{1,0}}");
        let parsed_hlo = CompiledProgram::parse_hlo_shape_token(&hlo_spec);
        proptest::prop_assert!(parsed_hlo.is_ok());
        if let Ok(sh) = parsed_hlo {
            proptest::prop_assert_eq!(sh.dims, vec![d0, d1]);
            proptest::prop_assert_eq!(sh.element_type, ElementType::Bf16);
        }

        // Full recursive-descent MLIR AST parse & lower roundtrip
        let full_mlir = format!(
            "module @prop_mod {{ func.func @main(%arg0: tensor<{d0}x{d1}xf32>, %arg1: tensor<{d0}x{d1}xf32>) -> tensor<{d0}x{d1}xf32> {{ %0 = stablehlo.add %arg0, %arg1 : tensor<{d0}x{d1}xf32> func.return %0 : tensor<{d0}x{d1}xf32> }} }}"
        );
        let ast_res = HloParser::parse_verified_ast_module(&full_mlir);
        proptest::prop_assert!(ast_res.is_ok());
        if let Ok(ast) = ast_res {
            let lowered = lower_ast_module_to_parsed_hlo(&ast);
            proptest::prop_assert!(lowered.is_ok());
        }
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::indexing_slicing,
    unused_qualifications
)]
fn test_phase8_compiler_passes_codecs_lexer_parser_exhaustive() -> LibTpuResult<()> {
    use prost::Message as _;
    // 1. ParsedShardingSpec with `<= [reshape]T(perm)` device transposition & fallback
    let spec_trans =
        passes::ParsedShardingSpec::from_str_with_partitions("{devices=[2,2]<=[2,2]T(1,0)}", 4);
    assert_eq!(spec_trans.device_assignment, vec![0, 2, 1, 3]);
    let spec_bad_perm =
        passes::ParsedShardingSpec::from_str_with_partitions("{devices=[2,2]<=[2,2]T(0)}", 4);
    assert_eq!(spec_bad_perm.device_assignment, vec![0, 1, 2, 3]);
    let spec_explicit =
        passes::ParsedShardingSpec::from_str_with_partitions("{devices=[2,2]3,2,1,0}", 4);
    assert_eq!(
        spec_explicit.to_op_sharding_proto().tile_assignment_devices,
        vec![3, 2, 1, 0]
    );
    let spec_rep = passes::ParsedShardingSpec::from_str_with_partitions("{replicated}", 4);
    let g_sh = Shape::new(ElementType::F32, vec![4, 4], None, None)?;
    assert_eq!(spec_rep.partition_shape(&g_sh).dims, vec![4, 4]);
    assert_eq!(spec_rep.to_op_sharding_proto().r#type, 0);

    // 2. propagate_explicit_gspmd_shardings: partial-replicated 2x2 DotGeneral, 1D reshape, SPMDShardToFullShape, and boolean And/Or reduce
    let tp_2x2_mlir = br#"module @tp {
      sdy.mesh @m = <["x"=2, "y"=2]>
      func.func @main(
        %a: tensor<8x4xf32> {mhlo.sharding = "{devices=[2,1,2]<=[4] last_tile_dim_replicate}"},
        %b: tensor<4x6xf32>
      ) -> tensor<8x6xf32> {
        %0 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<8x4xf32>, tensor<4x6xf32>) -> tensor<8x6xf32>
        return %0 : tensor<8x6xf32>
      }
    }"#;
    let tp_prog = CompiledProgram::compile("mlir", tp_2x2_mlir, b"")?;
    assert_eq!(tp_prog.output_shapes[0].dims, vec![4, 6]);

    let sh_1d_mlir = br#"module @r1d {
      sdy.mesh @m = <["x"=4]>
      func.func @main(%x: tensor<4x4xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) -> tensor<16xf32> {
        %0 = stablehlo.reshape %x : (tensor<4x4xf32>) -> tensor<16xf32>
        return %0 : tensor<16xf32>
      }
    }"#;
    let sh_1d_prog = CompiledProgram::compile("mlir", sh_1d_mlir, b"")?;
    assert_eq!(sh_1d_prog.output_shapes[0].dims, vec![4]);

    let shmap_mlir = br#"module @shmap {
      sdy.mesh @m = <["x"=4]>
      func.func @main(%x: tensor<4x4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<4x4xf32> {
        %0 = stablehlo.custom_call @SPMDFullToShardShape(%x) {call_target_name = "SPMDFullToShardShape", mhlo.sharding = "{manual}"} : (tensor<4x4xf32>) -> tensor<4x4xf32>
        %1 = stablehlo.custom_call @SPMDShardToFullShape(%0) {call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{devices=[4,1]<=[4]}"} : (tensor<1x4xf32>) -> tensor<4x4xf32>
        return %1 : tensor<4x4xf32>
      }
    }"#;
    let shmap_prog = CompiledProgram::compile("mlir", shmap_mlir, b"")?;
    assert_eq!(shmap_prog.output_shapes[0].dims, vec![1, 4]);

    let bool_red_mlir = br#"module @bred {
      func.func @main(%m: tensor<3x3xi1>) -> tensor<3xi1> {
        %c = stablehlo.constant dense<true> : tensor<i1>
        %0 = "stablehlo.reduce"(%m, %c) ({
        ^bb0(%a: tensor<i1>, %b: tensor<i1>):
          %r = stablehlo.and %a, %b : tensor<i1>
          stablehlo.return %r : tensor<i1>
        }) {dimensions = array<i64: 1>} : (tensor<3x3xi1>, tensor<i1>) -> tensor<3xi1>
        return %0 : tensor<3xi1>
      }
    }"#;
    let bool_prog = CompiledProgram::compile("mlir", bool_red_mlir, b"")?;
    assert_eq!(bool_prog.output_shapes[0].dims, vec![3]);

    // 3. XLU-only VFC / JFC / PFC bundle round-trip in isa/codecs.rs
    let mut vfc_xlu = LloBundle {
        generation: crate::types::TpuGeneration::V6e,
        ..LloBundle::default()
    };
    vfc_xlu.xlu_slots[0] = ExtendedUnarySlot {
        opcode: TpuOpCode::ExpF32 as u8,
        perm_mode: 2,
        dst_vreg: 3,
        src_vreg: 1,
        imm16: 7,
    };
    let viperfish_encoded = <ViperfishIsaCodec as GenerationIsaCodec>::encode_bundle(&vfc_xlu);
    let viperfish_decoded =
        <ViperfishIsaCodec as GenerationIsaCodec>::decode_bundle(&viperfish_encoded, 0)?;
    assert_eq!(viperfish_decoded.vector_slots[0].opcode, 0);
    assert_eq!(
        viperfish_decoded.xlu_slots[0].opcode,
        TpuOpCode::ExpF32 as u8
    );

    let jellyfish_encoded = <JellyfishIsaCodec as GenerationIsaCodec>::encode_bundle(&vfc_xlu);
    let jellyfish_decoded =
        <JellyfishIsaCodec as GenerationIsaCodec>::decode_bundle(&jellyfish_encoded, 0)?;
    assert_eq!(jellyfish_decoded.vector_slots[0].opcode, 0);
    assert_eq!(jellyfish_decoded.xlu_slots[0].perm_mode, 2);

    let pufferfish_encoded = <PufferfishIsaCodec as GenerationIsaCodec>::encode_bundle(&vfc_xlu);
    let pufferfish_decoded =
        <PufferfishIsaCodec as GenerationIsaCodec>::decode_bundle(&pufferfish_encoded, 0)?;
    assert_eq!(pufferfish_decoded.vector_slots[0].opcode, 0);
    assert_eq!(pufferfish_decoded.xlu_slots[0].imm16, 7);

    // 4. HloParser::from_hlo_module_proto without host_program_shape & empty computations (lexer.rs 1096..1101)
    let min_proto = crate::proto::HloModuleProto {
        name: String::from("add_mod"),
        computations: Vec::new(),
        ..crate::proto::HloModuleProto::default()
    };
    let min_parsed = CompiledProgram::lower_from_hlo_proto(&min_proto)?;
    assert_eq!(min_parsed.2.len(), 1);
    let with_host_sh = crate::proto::HloModuleProto {
        name: String::from("h_mod"),
        host_program_shape: Some(crate::proto::ProgramShapeProto::default()),
        ..crate::proto::HloModuleProto::default()
    };
    assert_eq!(
        CompiledProgram::lower_from_hlo_proto(&with_host_sh)?
            .2
            .len(),
        0
    );
    assert!(!parser::region_is_scatter_overwrite(&[]));

    // Cover HloModuleProto CompareEq + binary And shape inference & ParsedShardingSpec edge cases
    let cmp_proto = crate::proto::HloModuleProto {
        name: String::from("cmp_mod"),
        computations: vec![crate::proto::HloComputationProto {
            name: String::from("main"),
            root_id: 3,
            instructions: vec![
                crate::proto::HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    shape: Some(crate::proto::ShapeProto {
                        element_type: ElementType::F32.as_raw(),
                        dimensions: vec![4],
                        ..crate::proto::ShapeProto::default()
                    }),
                    ..crate::proto::HloInstructionProto::default()
                },
                crate::proto::HloInstructionProto {
                    id: 2,
                    name: String::from("and.1"),
                    opcode: String::from("and"),
                    operand_ids: vec![1, 1],
                    ..crate::proto::HloInstructionProto::default()
                },
                crate::proto::HloInstructionProto {
                    id: 3,
                    name: String::from("cmp.1"),
                    opcode: String::from("compare"),
                    operand_ids: vec![1, 1],
                    ..crate::proto::HloInstructionProto::default()
                },
            ],
            ..crate::proto::HloComputationProto::default()
        }],
        ..crate::proto::HloModuleProto::default()
    };
    let mut cmp_prog = CompiledProgram::compile("hlo", &cmp_proto.encode_to_vec(), b"")?;
    cmp_prog.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::And,
            sync_flag_id: 0,
            operand_slots: vec![0, 0],
            output_slot: 1,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::CompareEq,
            sync_flag_id: 0,
            operand_slots: vec![0, 0],
            output_slot: 2,
            attrs: InstructionAttrs::default(),
        },
    ];
    cmp_prog.pass_hlo_verification_and_shape_inference();
    assert_eq!(
        cmp_prog.instruction_bundles[1]
            .attrs
            .output_shape
            .as_ref()
            .map(|s| s.element_type),
        Some(ElementType::Pred)
    );

    let _ = passes::ParsedShardingSpec::from_str_with_partitions("{devices=[2,2]<=[4", 4);
    let _ = passes::ParsedShardingSpec::from_str_with_partitions("{devices=[2,2]<=[2,2]T(1,0", 4);
    let _ = passes::ParsedShardingSpec::from_str_with_partitions("{devices=[2,2]<=[0]T()}", 4);
    let custom_spec = passes::ParsedShardingSpec {
        is_replicated: false,
        tile_factors: vec![2, 2],
        device_assignment: vec![0],
        replicate_on_last_tile_dim: false,
        canonical_key: String::from("k"),
    };
    assert_eq!(
        custom_spec.to_op_sharding_proto().tile_assignment_devices,
        vec![0, 1, 2, 3]
    );

    // Cover DotGeneral both-replicated -> {replicated}, 2x2 -> [2,2], and unmappedDot operands
    let dot_variations_mlir = br#"module @dv {
      sdy.mesh @m = <["x"=2, "y"=2]>
      func.func @main(
        %a: tensor<4x4xf32> {mhlo.sharding = "{replicated}"},
        %b: tensor<4x4xf32> {mhlo.sharding = "{devices=[1,2,2]<=[4] last_tile_dim_replicate}"}
      ) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
        %c = stablehlo.constant dense<1.0> : tensor<4x4xf32>
        %d_rep = "stablehlo.dot_general"(%a, %a) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
        %d_c = "stablehlo.dot_general"(%c, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
        %d_full = "stablehlo.dot_general"(%b, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
        return %d_rep, %d_full : tensor<4x4xf32>, tensor<4x4xf32>
      }
    }"#;
    let dv_prog = CompiledProgram::compile("mlir", dot_variations_mlir, b"")?;
    assert_eq!(dv_prog.output_shapes[0].dims, vec![4, 4]);
    assert_eq!(dv_prog.output_shapes[1].dims, vec![2, 2]);
    let r1d_rep_mlir = br#"module @r1r {
      sdy.mesh @m = <["x"=4]>
      func.func @main(%x: tensor<4x4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<8xf32> {
        %c = stablehlo.constant dense<1.0> : tensor<8xf32>
        return %c : tensor<8xf32>
      }
    }"#;
    assert_eq!(
        CompiledProgram::compile("mlir", r1d_rep_mlir, b"")?.output_shapes[0].dims,
        vec![8]
    );

    let min_prog = CompiledProgram::compile("hlo", &min_proto.encode_to_vec(), b"")?;
    assert_eq!(min_prog.parameter_shapes.len(), 1);

    // 5. compiler.rs sharding attr edge cases (non-sharding attr, empty sharding, result-only sharding)
    //    + passes.rs zero-operand output_slot (shape-match & {replicated} fallback)
    //    + parser.rs overwrite scatter & select-in-reduce
    let res_only_sh_mlir = br#"module @ro {
      sdy.mesh @m = <["x"=4]>
      func.func @main(%x: tensor<4x2xf32> {jax.arg_info = "x", mhlo.sharding = ""}) -> (tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) {
        %c = stablehlo.constant dense<1.0> : tensor<4x2xf32>
        return %c : tensor<4x2xf32>
      }
    }"#;
    let ro_prog = CompiledProgram::compile("mlir", res_only_sh_mlir, b"")?;
    assert_eq!(ro_prog.output_shapes[0].dims, vec![1, 2]);

    let c_match_mlir = br#"module @cm {
      sdy.mesh @m = <["x"=4]>
      func.func @main(%x: tensor<4x2xf32> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) -> (tensor<4x2xf32>, tensor<2x2xf32>) {
        %c1 = stablehlo.constant dense<1.0> : tensor<4x2xf32>
        %c2 = stablehlo.constant dense<2.0> : tensor<2x2xf32>
        return %c1, %c2 : tensor<4x2xf32>, tensor<2x2xf32>
      }
    }"#;
    let const_match_prog = CompiledProgram::compile("mlir", c_match_mlir, b"")?;
    assert_eq!(const_match_prog.output_shapes[0].dims, vec![1, 2]);
    assert_eq!(const_match_prog.output_shapes[1].dims, vec![2, 2]);

    let scatter_ow_mlir = br#"module @sow {
      func.func @main(%base: tensor<4xf32>, %idx: tensor<2x1xi32>, %upd: tensor<2xf32>) -> tensor<4xf32> {
        %0 = "stablehlo.scatter"(%base, %idx, %upd) ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          stablehlo.return %b : tensor<f32>
        }) {scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>} : (tensor<4xf32>, tensor<2x1xi32>, tensor<2xf32>) -> tensor<4xf32>
        %c0 = stablehlo.constant dense<0.0> : tensor<f32>
        %1 = "stablehlo.reduce"(%0, %c0) ({
        ^bb0(%x: tensor<f32>, %y: tensor<f32>):
          %gt = stablehlo.compare GT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
          %sel = stablehlo.select %gt, %x, %y : (tensor<i1>, tensor<f32>, tensor<f32>) -> tensor<f32>
          stablehlo.return %sel : tensor<f32>
        }) {dimensions = array<i64: 0>} : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
        return %0 : tensor<4xf32>
      }
    }"#;
    let sow_prog = CompiledProgram::compile("mlir", scatter_ow_mlir, b"")?;
    assert!(
        sow_prog
            .instruction_bundles
            .iter()
            .any(|b| b.attrs.scatter_overwrite)
    );

    let rep_lhs_sharded_rhs_mlir = br#"module @rhs_sh {
      sdy.mesh @m = <["y"=4]>
      func.func @main(
        %a: tensor<4x8xf32> {mhlo.sharding = "{replicated}"},
        %b: tensor<8x16xf32> {mhlo.sharding = "{devices=[1,4]<=[4]}"}
      ) -> tensor<4x16xf32> {
        %0 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
        return %0 : tensor<4x16xf32>
      }
    }"#;
    let mut rhs_sh_prog = CompiledProgram::compile("mlir", rep_lhs_sharded_rhs_mlir, b"")?;
    assert_eq!(rhs_sh_prog.output_shapes[0].dims, vec![4, 4]);

    // Exercise ast.rs mesh/replica-group edge branches, hlo_parser exp2/log2/broadcast/zero-const, and passes.rs SPMDShardToFullShape guards
    let short_mesh = ast::SdyMeshAttr {
        name: String::from("m"),
        axes: vec![(String::from("x"), 2)],
        device_ids: vec![0],
    };
    assert_eq!(
        ast::expand_mesh_axes_to_replica_groups(&short_mesh, &[]).len(),
        2
    );
    assert_eq!(
        ast::parse_replica_group_mesh_axes_text(
            "#stablehlo.replica_group_mesh_axes<mesh = @m, axes = [\"\", \"x\"]>"
        ),
        Some((String::from("m"), vec![String::from("x")]))
    );
    let de_both = MlirAttribute::DenseElements(ast::DenseElementsAttr {
        is_splat: false,
        values_f64: vec![1.0, 2.0, 3.0, 4.0],
        raw_bytes: Some(vec![0_u8; 16]),
        tensor_type: Some(ast::RankedTensorType {
            dims: vec![ast::DimensionSize::Static(2), ast::DimensionSize::Static(3)],
            element_type: ElementType::S64,
            encoding: None,
            layout: None,
        }),
    });
    assert_eq!(de_both.as_usize_vec(), vec![1, 2, 3, 4]);
    assert_eq!(
        de_both
            .to_replica_groups(&std::collections::BTreeMap::new())
            .len(),
        1
    );

    let exp2_bcast_mlir = br#"module @exp2_bcast attributes {mhlo.num_partitions = 2 : i32} {
      func.func @main(%x: tensor<2x2xf32> {mhlo.sharding = "{devices=[2,1]<=[2]}"}) -> tensor<2x2xf32> {
        %0 = stablehlo.exp2 %x : tensor<2x2xf32>
        %1 = stablehlo.log2 %0 : tensor<2x2xf32>
        %2 = "stablehlo.broadcast"(%1) {broadcast_dimensions = array<i64: 0, 1>} : (tensor<2x2xf32>) -> tensor<2x2xf32>
        %3 = "stablehlo.broadcast"(%2) : (tensor<2x2xf32>) -> tensor<2xf32>
        %4 = stablehlo.custom_call @SPMDShardToFullShape(%1) {call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{devices=[2,1]<=[2]}"} : (tensor<2x2xf32>) -> tensor<2x2xf32>
        return %4 : tensor<2x2xf32>
      }
    }"#;
    assert_eq!(ast::DimensionSize::Bounded(-1).concrete_extent(), 1);
    let mut eb_prog = CompiledProgram::compile("mlir", exp2_bcast_mlir, b"")?;
    eb_prog.num_partitions = 2;
    eb_prog.pass_spmd_sharding_propagation();
    for b in &mut eb_prog.instruction_bundles {
        if b.attrs.custom_call_target == "SPMDShardToFullShape" {
            b.attrs.input_shapes.clear();
        }
    }
    eb_prog.pass_spmd_sharding_propagation();
    eb_prog.explicit_parameter_shardings.clear();
    eb_prog.pass_spmd_sharding_propagation();

    let zero_const_hlo =
        b"HloModule z\nENTRY %main () -> f32[0] {\n  ROOT %c = f32[0] constant({})\n}\n";
    let zc_prog = CompiledProgram::compile("hlo", zero_const_hlo, b"")?;
    assert_eq!(zc_prog.instruction_bundles.len(), 1);
    rhs_sh_prog.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 99,
        opcode: TpuOpCode::DotGeneralF32,
        sync_flag_id: 0,
        operand_slots: vec![0, 999],
        output_slot: 1000,
        attrs: InstructionAttrs::default(),
    });
    rhs_sh_prog.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 100,
        opcode: TpuOpCode::DotGeneralF32,
        sync_flag_id: 0,
        operand_slots: vec![998, 0],
        output_slot: 1001,
        attrs: InstructionAttrs::default(),
    });
    rhs_sh_prog.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 101,
        opcode: TpuOpCode::And,
        sync_flag_id: 0,
        operand_slots: vec![0],
        output_slot: 1002,
        attrs: InstructionAttrs {
            reduce_dims: vec![1],
            ..InstructionAttrs::default()
        },
    });
    rhs_sh_prog.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 102,
        opcode: TpuOpCode::Or,
        sync_flag_id: 0,
        operand_slots: vec![0],
        output_slot: 1003,
        attrs: InstructionAttrs {
            reduce_dims: vec![0],
            ..InstructionAttrs::default()
        },
    });
    rhs_sh_prog.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 103,
        opcode: TpuOpCode::Identity,
        sync_flag_id: 0,
        operand_slots: vec![0],
        output_slot: 1004,
        attrs: InstructionAttrs {
            custom_call_target: String::from("SPMDShardToFullShape"),
            sharding_spec: String::new(),
            ..InstructionAttrs::default()
        },
    });
    rhs_sh_prog.num_partitions = 4;
    rhs_sh_prog.propagate_explicit_gspmd_shardings();
    rhs_sh_prog.run_all_passes();
    Ok(())
}
