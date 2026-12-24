//! Unit tests for `TokenCursor`, shape inference, and `BinaryAttrTypeEntry` codecs.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_parser_edge_cases_and_token_cursor() {
    use self::parser::TokenCursor;

    // Exercise TokenCursor methods (mismatch + EOF branches)
    let cur_tokens = HloLexer::tokenize_spanned("@sym %ssa ^bb0 #attr !ty \"str\" 42 ident (");
    let mut cur = TokenCursor::new(&cur_tokens);
    assert!(cur.peek().is_some());
    assert!(TokenCursor::new(&cur_tokens).expect_symbol().is_ok());
    // Mismatch calls before consuming matching token
    assert!(cur.consume_ssa_spanned().is_none());
    assert!(cur.consume_caret_spanned().is_none());
    assert!(cur.consume_attr_alias_spanned().is_none());
    assert!(cur.consume_type_alias_spanned().is_none());
    assert!(cur.consume_string_str().is_none());
    assert!(cur.consume_number_str().is_none());
    assert!(cur.consume_any_ident_str().is_none());
    assert!(cur.expect_punct('(').is_err());
    assert!(cur.expect_ident().is_err());
    assert!(cur.expect_ssa().is_err());
    // Consume @sym, then mismatch consume_symbol_str on %ssa
    let mut cur2 = TokenCursor::new(&cur_tokens);
    assert_eq!(cur2.consume_symbol_str().as_deref(), Some("sym"));
    assert!(cur2.consume_symbol_str().is_none());
    assert!(cur2.consume_ssa_spanned().is_some());
    assert!(cur2.consume_caret_spanned().is_some());
    assert!(cur2.consume_attr_alias_spanned().is_some());
    assert!(cur2.consume_type_alias_spanned().is_some());
    assert_eq!(cur2.consume_string_str().as_deref(), Some("str"));
    assert_eq!(cur2.consume_number_str().as_deref(), Some("42"));
    assert_eq!(cur2.consume_any_ident_str().as_deref(), Some("ident"));
    assert!(cur2.expect_punct('(').is_ok());
    // Test expect_symbol mismatch on non-symbol token
    assert!(cur.expect_symbol().is_err());
    // Now at EOF: test all consume_* and expect_* at EOF
    assert!(!cur2.is_open(')'));
    assert!(cur2.consume_symbol_str().is_none());
    assert!(cur2.consume_ssa_spanned().is_none());
    assert!(cur2.consume_caret_spanned().is_none());
    assert!(cur2.consume_attr_alias_spanned().is_none());
    assert!(cur2.consume_type_alias_spanned().is_none());
    assert!(cur2.consume_string_str().is_none());
    assert!(cur2.consume_number_str().is_none());
    assert!(cur2.consume_any_ident_str().is_none());
    assert!(cur2.expect_punct(')').is_err());
    assert!(cur2.expect_ident().is_err());
    assert!(cur2.expect_ssa().is_err());
    assert!(cur2.expect_symbol().is_err());

    // Exercise all scalar & tensor element types, bounded dims, custom encodings, quantized types
    for ty_src in [
        "tensor<4xf64>",
        "tensor<4xf16>",
        "tensor<4xi16>",
        "tensor<4xi8>",
        "tensor<4xui32>",
        "tensor<4xui64>",
        "tensor<4xui16>",
        "tensor<4xui8>",
        "tensor<4xcomplex<f32>>",
        "tensor<4xcomplex<f64>>",
        "tensor<4xf8E5M2>",
        "tensor<4xf8E4M3FN>",
        "tensor<4xf8E4M3B11FNUZ>",
        "tensor<4xi4>",
        "tensor<4xui4>",
        "tensor<4xi2>",
        "tensor<4xui2>",
        "tensor<f32>",
        "tensor<4x<=16xf32, #custom.enc<a::b, ..., @sym, \"s\", <=8, >=2, [1], (tensor<4xf32>) -> tensor<4xf32>>>",
        "tensor<4x!quant.uniform<i4:f32, 0.1:0>>",
        "tensor<4x!quant.uniform<u8:f32, 0.1:0>>",
        "!quant.uniform<i8:f32, 0.05:10>",
        "!tpu.semaphore",
        "!mhlo.token",
        "token",
        "(tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)",
        "() -> tensor<4xf32>",
    ] {
        let sp = HloLexer::tokenize_spanned(ty_src);
        let mut p = MlirModuleParser::new(&sp);
        assert!(p.parse_type().is_ok(), "Failed to parse type: {ty_src}");
    }

    // Exercise invalid type error paths
    for bad_ty in [
        "unknown_scalar",
        "tensor<4xbad_dtype>",
        "tensor<4x<=badxf32>",
        "tensor<bad_dimxf32>",
        "memref<4xbad_dtype>",
        "vector<4xbad_dtype>",
        "tensor<4xf32",
        "!custom.undef<inner>",
    ] {
        let sp = HloLexer::tokenize_spanned(bad_ty);
        let mut p = MlirModuleParser::new(&sp);
        assert!(p.parse_type().is_err(), "Expected error on: {bad_ty}");
    }

    // Exercise module/function/region/operation/attribute edge cases
    let edge_mlir = r#"
        #loc_top = loc("top.py":1:1)
        !alias_t = tensor<4xf32>
        builtin.module {
            sdy.mesh @m1 = <["x"=2], device_ids=[0, 1]>
            sdy.mesh @m2 = bad_mesh
            sdy.mesh @m3 = <>
            func.func nested main(tensor<4xf32> {arg_flag}, tensor<4xf32>) -> tensor<4xf32>
            func.func @void_fn() {
                func.return
            }
            func.func @multi_blk(%a: !alias_t) -> !alias_t {
                %r:2 = stablehlo.rng_bit_generator %a, algorithm = DEFAULT : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
                %g = stablehlo.gather %a, %a, #stablehlo.gather<offset_dims = [0], index_vector_dim = 0> : tensor<4xf32>, tensor<4xf32> -> tensor<4xf32>
                %sc = stablehlo.scatter %a, %a, %a, #stablehlo.scatter<update_window_dims = [0], index_vector_dim = 0> ({
                ^bb0(%x: tensor<f32>, %y: tensor<f32>):
                    %and_v = stablehlo.and %x, %y : tensor<f32>
                    stablehlo.return %and_v : tensor<f32>
                }) : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                %red_and = stablehlo.reduce(%a init: %a) across dims = [0] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32> reducer(%x: tensor<f32>, %y: tensor<f32>) {
                    %and_v2 = stablehlo.and %x, %y : tensor<f32>
                    stablehlo.return %and_v2 : tensor<f32>
                }
                %red_or = stablehlo.reduce(%a init: %a) across dims = [0] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32> reducer(%x: tensor<f32>, %y: tensor<f32>) {
                    %or_v = stablehlo.or %x, %y : tensor<f32>
                    stablehlo.return %or_v : tensor<f32>
                }
                %red_other = stablehlo.reduce(%a init: %a) across dims = [0] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32> reducer(%x: tensor<f32>, %y: tensor<f32>) {
                    %abs_v = stablehlo.abs %x : tensor<f32>
                    stablehlo.return %abs_v : tensor<f32>
                }
                %cmp_eq = stablehlo.compare EQ, %a, %a, UNKNOWN_CT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                %cmp_bad = stablehlo.compare BAD_DIR, %a, %a : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                %cmp_gen = "stablehlo.compare"(%a, %a) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                %for_no_iv = scf.for to %a step %a -> tensor<4xf32> {
                    scf.yield %a : tensor<4xf32>
                }
                %c_s32 = chlo.broadcast_add %a, %a {} : (tensor<4xs32>, tensor<4xs32>) -> tensor<4xs32>
                %custom_attr_op = stablehlo.abs %a, #stablehlo<precision DEFAULT>, #sdy.sharding_per_value<[<@m1, [{"x"}]>]> : tensor<4xf32> -> (tensor<4xf32>)
                tpu.wait_dma %a : (tensor<4xf32>)
                cf.br ^bb1
            ^bb0:
            ^bb1:
                %neg = stablehlo.negate %r#0 : tensor<4xf32>
                cf.br ^bb2
            ^bb2(%b_arg: tensor<4xf32>):
                func.return %b_arg : tensor<4xf32>
            }
        }
        }
        %top_op = stablehlo.abs %a : tensor<4xf32>
        123
        %eof_op = stablehlo.abs %a
    "#;
    let parsed_edge = parse_mlir_ast_module(edge_mlir);
    assert!(parsed_edge.is_ok());

    // Exercise remaining attribute and location branches
    let extra_attrs = r#"
        #loc_def = loc("file.py":2:3)
        module attributes {
            hex_int = 0x2A : i32,
            hex_flt = 0x1.8p+1,
            flt_val = 2.5 : f32,
            int_unknown_ty = 7 : unknown_ty,
            nan_val = nan,
            inf_val = inf,
            bool_t = true,
            bool_f = false,
            "quoted_key" = 1,
            colon_kv : 123,
            hex_blob = "0x0000803F",
            arr_b = array<i1: true, false, 1, 0, ignore>,
            dense_b = dense<[true, false, nan, inf]> : tensor<4xf32>,
            dense_memref = dense<1.0> : memref<4xf32, #other_space>,
            dense_untyped = dense<1.0>,
            dr_untyped = dense_resource<blob_id>,
            loc_named = loc("step_name"),
            loc_Empty = loc(),
            loc_fused_meta = loc(fused<my_meta>["a.py":1:1]),
            loc_ref = #loc_def,
            dir_id = LT,
            ct_id = FLOAT,
            cd_bad = #stablehlo<comparison_direction BAD>,
            ct_bad = #stablehlo<comparison_type BAD>,
            sh_prio = #sdy.sharding<mesh, [{"x", p1}, {"y", pbad}, {}p2]>,
            sh_bare = #sdy.sharding<mesh>,
            sh_custom = #stablehlo<custom_payload>,
            other_alias = #custom.dialect<payload>,
            ssa_fallback = %fallback_tok,
            ty_attr = tensor<2xf32>,
            sym_trailing = @root::
        } {
        }
    "#;
    assert!(parse_mlir_ast_module(extra_attrs).is_ok());

    // Negative attribute & operation parser tests
    let eof_tokens = HloLexer::tokenize_spanned("");
    let mut eof_parser = MlirModuleParser::new(&eof_tokens);
    assert!(eof_parser.parse_attribute().is_err());
    assert!(eof_parser.parse_operation().is_err());

    let lhs_tokens = HloLexer::tokenize_spanned("%lhs_only");
    let mut lhs_parser = MlirModuleParser::new(&lhs_tokens);
    assert!(lhs_parser.parse_operation().is_err());

    let invalid_dict_tokens = HloLexer::tokenize_spanned("{ 123 = 456 }");
    let mut invalid_dict_parser = MlirModuleParser::new(&invalid_dict_tokens);
    assert!(invalid_dict_parser.parse_attribute_dict().is_err());

    assert!(parse_float_literal("+nan").is_nan());
    assert!((parse_float_literal("0x1p+2") - 4.0).abs() < 1e-6);
    assert!((parse_float_literal("true") - 1.0).abs() < 1e-6);
    assert!(parse_float_literal("false").abs() < 1e-6);

    // Test MlirBytecodeHeader::encode_from_ast_module, decode_binary_attr_types, decode_resource_blobs, and versioned kDialect
    let ast_src = r#"
        module @bc_roundtrip {
            func.func @main(%arg0: tensor<f32>, %arg1: tensor<4xf32>, %arg2: tensor<4xf32>) -> tensor<4xf32> {
                %0 = stablehlo.constant dense<"0x0000803F000000400000404000008040"> : tensor<4xf32>
                %1 = "vhlo.add_v1"(%arg0, %arg1) ({
                ^bb0(%r0: tensor<f32>):
                    stablehlo.return %r0 : tensor<f32>
                }) {some_attr = 1 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                %2 = add %0, %1 : tensor<4xf32>
                func.return %2 : tensor<4xf32>
            }
        }
    "#;
    if let Ok(ast_m) = parse_mlir_ast_module(ast_src) {
        let bc_bytes = MlirBytecodeHeader::encode_from_ast_module(&ast_m);
        assert!(bc_bytes.starts_with(MLIR_BYTECODE_MAGIC));
        let decoded_hdr = MlirBytecodeHeader::decode(&bc_bytes);
        assert!(decoded_hdr.is_ok());
        if let Ok(mut hdr) = decoded_hdr {
            let d_descs = hdr.decode_dialect_descriptors();
            assert_ne!(d_descs, [] as [MlirDialectDescriptor; 0]);
            if let Some(first_d) = d_descs.first() {
                assert_eq!(first_d.clone(), *first_d);
                assert_ne!(format!("{first_d:?}"), "");
            }
            hdr.attr_type_entries.push(String::from("f32"));
            hdr.attr_type_entries.push(String::from("memref<4xf32>"));
            hdr.attr_type_entries.push(String::from("vector<4xf32>"));
            hdr.attr_type_entries
                .push(String::from("tuple<tensor<4xf32>>"));
            hdr.attr_type_entries.push(String::from("complex<f32>"));
            hdr.attr_type_entries.push(String::from("!tpu.semaphore"));
            hdr.attr_type_entries
                .push(String::from("!quant.uniform<i8:f32, 0.1:0>"));
            hdr.attr_type_entries.push(String::from("token"));
            hdr.attr_type_entries
                .push(String::from("tensor<bad_unparseable>"));
            hdr.attr_type_entries.push(String::from("dense<1.0>"));
            hdr.attr_type_entries.push(String::from("array<i64: 1, 2>"));
            hdr.attr_type_entries
                .push(String::from("#stablehlo<comparison_direction EQ>"));
            hdr.attr_type_entries
                .push(String::from("#unknown_unparseable_alias"));
            hdr.attr_type_entries.push(String::from("42"));
            hdr.attr_type_entries.push(String::from("custom_attr"));
            let (tys, attrs) = hdr.decode_binary_attr_types();
            assert!(!tys.is_empty() && !attrs.is_empty());

            // Test resource blobs with and without offsets
            assert_eq!(hdr.decode_resource_blobs().len(), 1);
            hdr.resources = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];
            hdr.resource_offsets.clear();
            assert_eq!(hdr.decode_resource_blobs().len(), 1);
            hdr.resource_offsets = vec![4, 4];
            assert_eq!(hdr.decode_resource_blobs().len(), 2);
            hdr.resource_offsets = vec![0];
            assert_eq!(hdr.decode_resource_blobs().len(), 1);

            hdr.string_table.push(String::from("unqualified_op"));
            hdr.ir_op_records
                .extend_from_slice(&[(hdr.string_table.len() - 1) as u64, 0x06, 0]);
            let rt_ast = hdr.to_ast_module();
            assert_eq!(rt_ast.name.as_deref(), Some("bc_roundtrip"));
        }
    }
    let empty_ast = AstModule::default();
    let empty_bc = MlirBytecodeHeader::encode_from_ast_module(&empty_ast);
    if let Ok(mut hdr) = MlirBytecodeHeader::decode(&empty_bc) {
        hdr.attr_type_entries.clear();
        let (tys, _) = hdr.decode_binary_attr_types();
        assert_eq!(tys.len(), 2);
        hdr.attr_type_offsets.clear();
        let (tys_empty, _) = hdr.decode_binary_attr_types();
        assert_eq!(tys_empty.len(), 1);
    }

    // Test EM_DEEPSEA (0x1AE0) ELF64 packaging, relocation, and deserialization
    if let Ok(mut prog_elf) = CompiledProgram::compile(
        "mlir",
        b"module @deepsea_elf { %0 = stablehlo.constant dense<2.0> : tensor<4xf32> %1 = stablehlo.add %0, %0 : tensor<4xf32> %2 = stablehlo.multiply %1, %0 : tensor<4xf32> %3 = stablehlo.subtract %2, %0 : tensor<4xf32> return %3 : tensor<4xf32> }",
        b"",
    ) {
        let elf64 = prog_elf.to_deepsea_elf64();
        assert!(elf64.starts_with(b"\x7fELF"));
        let reloc = CompiledProgram::from_deepsea_elf64(&elf64, 0x1000_0000, 0x2000);
        assert!(reloc.is_ok());
        if let Ok(r) = reloc {
            assert!(r.applied_relocations >= 4);
            assert_ne!(r.relocated_imem, [] as [u8; 0]);
            assert_ne!(r.constant_pool, [] as [u8; 0]);
            assert_eq!(r.program.name, prog_elf.name);
            assert_ne!(format!("{r:?}"), "");
            let r_cl = r.clone();
            assert_eq!(r_cl.applied_relocations, r.applied_relocations);
        }
        assert!(CompiledProgram::deserialize(&elf64).is_ok());
        assert!(CompiledProgram::from_deepsea_elf64(b"short", 0, 0).is_err());
        let mut wrong_mach = elf64.clone();
        if let Some(m0) = wrong_mach.get_mut(18) {
            *m0 = 0x3E;
        }
        if let Some(m1) = wrong_mach.get_mut(19) {
            *m1 = 0x00;
        }
        assert!(CompiledProgram::from_deepsea_elf64(&wrong_mach, 0, 0).is_err());
        let mut trunc_shdr = elf64;
        trunc_shdr.truncate(80);
        assert!(CompiledProgram::from_deepsea_elf64(&trunc_shdr, 0, 0).is_err());

        // Test pass_dead_code_elimination, shape inference, and extended algebraic/constant folding
        prog_elf.pass_dead_code_elimination();
        let mut empty_out_prog = prog_elf.clone();
        empty_out_prog.output_slots.clear();
        empty_out_prog.pass_dead_code_elimination();
        let mut dce_prog = prog_elf.clone();
        dce_prog.output_slots = vec![1];
        dce_prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 10,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 0],
            output_slot: 99,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        });
        dce_prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 11,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![0],
            output_slot: 98,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        });
        dce_prog.pass_dead_code_elimination();
        assert!(
            dce_prog
                .instruction_bundles
                .iter()
                .all(|b| b.output_slot != 99)
        );
        }

    // Test per-op shape inference and extended algebraic/constant folding
    if let Ok(mut shape_prog) =
        CompiledProgram::compile("mlir", b"module @sh { stablehlo.add }", b"")
    {
        let base_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![4, 4],
            dynamic_dims: vec![false, false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(2),
        };
        shape_prog.parameter_shapes = vec![base_sh.clone(), base_sh];
        shape_prog.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: vec![],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    constant_bytes: vec![0_u8; 16],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Transpose,
                operand_slots: vec![0],
                output_slot: 3,
                sync_flag_id: 2,
                attrs: InstructionAttrs {
                    permutation: vec![1, 0],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::Transpose,
                operand_slots: vec![3],
                output_slot: 4,
                sync_flag_id: 3,
                attrs: InstructionAttrs {
                    permutation: vec![1, 0],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::Reshape,
                operand_slots: vec![0],
                output_slot: 5,
                sync_flag_id: 4,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::Reshape,
                operand_slots: vec![5],
                output_slot: 6,
                sync_flag_id: 5,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 5,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![0],
                output_slot: 7,
                sync_flag_id: 6,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![2, 2],
                    slice_strides: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 6,
                opcode: TpuOpCode::Pad,
                operand_slots: vec![0],
                output_slot: 8,
                sync_flag_id: 7,
                attrs: InstructionAttrs {
                    pad_edge_low: vec![1, 1],
                    pad_edge_high: vec![1, 1],
                    pad_interior: vec![0, 0],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 7,
                opcode: TpuOpCode::Concatenate,
                operand_slots: vec![0, 1],
                output_slot: 9,
                sync_flag_id: 8,
                attrs: InstructionAttrs {
                    concat_dim: 0,
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 8,
                opcode: TpuOpCode::ReduceSumF32,
                operand_slots: vec![0],
                output_slot: 10,
                sync_flag_id: 9,
                attrs: InstructionAttrs {
                    reduce_dims: vec![0, 1],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 9,
                opcode: TpuOpCode::ReduceSumF32,
                operand_slots: vec![0],
                output_slot: 14,
                sync_flag_id: 13,
                attrs: InstructionAttrs {
                    reduce_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 10,
                opcode: TpuOpCode::CompareEq,
                operand_slots: vec![0, 1],
                output_slot: 11,
                sync_flag_id: 10,
                attrs: InstructionAttrs::default(),
            },
        ];
        shape_prog.pass_hlo_verification_and_shape_inference();
        shape_prog.pass_algebraic_simplifier();
        for u_op in [
            TpuOpCode::Abs,
            TpuOpCode::ExpF32,
            TpuOpCode::TanhF32,
            TpuOpCode::Sqrt,
        ] {
            shape_prog.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: 10,
                opcode: u_op,
                operand_slots: vec![2],
                output_slot: 12,
                sync_flag_id: 11,
                attrs: InstructionAttrs::default(),
            });
        }
        for b_op in [TpuOpCode::SubF32, TpuOpCode::MaxF32, TpuOpCode::MinF32] {
            shape_prog.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: 11,
                opcode: b_op,
                operand_slots: vec![2, 2],
                output_slot: 13,
                sync_flag_id: 12,
                attrs: InstructionAttrs::default(),
            });
        }
        shape_prog.pass_constant_folding();
    }

    // Test versioned kDialect ((str_idx << 1) | 1 followed by version len & bytes)
    let mut ver_dial = Vec::new();
    ver_dial.extend_from_slice(&encode_mlir_prefix_varint((10 << 1) | 1));
    ver_dial.extend_from_slice(&encode_mlir_prefix_varint(2));
    ver_dial.extend_from_slice(&[1, 9]);
    let ver_hdr = MlirBytecodeHeader {
        version: 6,
        producer: String::from("MLIR20"),
        section_count: 2,
        sections: vec![
            MlirBytecodeSection {
                section_id: 0,
                alignment: None,
                data: b"s0\0s1\0s2\0s3\0s4\0s5\0s6\0s7\0s8\0s9\0vhlo\0".to_vec(),
            },
            MlirBytecodeSection {
                section_id: 1,
                alignment: None,
                data: ver_dial,
            },
        ],
        string_table: Vec::new(),
        dialects: Vec::new(),
        attr_type_offsets: Vec::new(),
        attr_type_entries: Vec::new(),
        ir_op_records: Vec::new(),
        resources: Vec::new(),
        resource_offsets: Vec::new(),
        properties: Vec::new(),
    };
    let encoded_ver = ver_hdr.encode();
    if let Ok(dec_ver) = MlirBytecodeHeader::decode(&encoded_ver) {
        assert_eq!(dec_ver.dialects, vec!["vhlo"]);
    }

    // Test CompiledProgram::compile on bytecode where string_table is generic so kIR fallback triggers
    let mut fallback_enc = MlirBytecodeEncoder::new("MLIR20");
    let _ = fallback_enc.intern_string("@mod");
    let op_idx = fallback_enc.intern_string("vhlo.exponential_v1");
    fallback_enc.operations.push(MlirBytecodeOpNode {
        name_index: op_idx,
        encoding_mask: 0x06,
        attr_dict_index: None,
        operands: vec![0],
        result_type_indices: vec![0],
        successors: Vec::new(),
        num_regions: 0,
        properties_index: None,
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    });
    let mut raw_fb = fallback_enc.encode_to_bytes();
    // Replace string table entry in-place only in ir_op_records test:
    let _ = CompiledProgram::compile("mlir", &raw_fb, b"");
    raw_fb.clear();

    // Test BinaryAttrTypeEntry custom dialect encoding/decoding across all 14 tags and dtypes
    let sample_strings = vec![
        String::from("vhlo.func_v1"),
        String::from("vhlo.dot_general_v1"),
        String::from("vhlo.add_v1"),
        String::from("x"),
        String::from("y"),
        String::from("mesh"),
    ];
    for et in [
        ElementType::Pred,
        ElementType::S4,
        ElementType::U4,
        ElementType::S8,
        ElementType::U8,
        ElementType::S16,
        ElementType::U16,
        ElementType::S32,
        ElementType::U32,
        ElementType::S64,
        ElementType::U64,
        ElementType::F16,
        ElementType::Bf16,
        ElementType::F32,
        ElementType::F64,
        ElementType::F8E4M3Fn,
        ElementType::F8E5M2,
    ] {
        let sc = BinaryAttrTypeEntry::ScalarType(et);
        let enc = sc.encode_binary();
        assert_eq!(
            BinaryAttrTypeEntry::decode_binary(&enc).ok(),
            Some(sc.clone())
        );
        assert_ne!(sc.to_canonical_mlir_string(&sample_strings), "");
    }
    let all_bin_entries = vec![
        BinaryAttrTypeEntry::IntegerType {
            width: 32,
            signedness: 1,
        },
        BinaryAttrTypeEntry::IntegerType {
            width: 16,
            signedness: 2,
        },
        BinaryAttrTypeEntry::RankedTensorType {
            dims: Vec::new(),
            element_type: ElementType::F32,
            memory_space: 0,
        },
        BinaryAttrTypeEntry::RankedTensorType {
            dims: vec![-1, 4],
            element_type: ElementType::Bf16,
            memory_space: 1,
        },
        BinaryAttrTypeEntry::FunctionType {
            input_type_indices: vec![0, 1],
            result_type_indices: vec![0],
        },
        BinaryAttrTypeEntry::IntegerAttr {
            value: -42,
            element_type: ElementType::S32,
        },
        BinaryAttrTypeEntry::FloatAttr {
            bits: 3.5_f64.to_bits(),
            element_type: ElementType::F32,
        },
        BinaryAttrTypeEntry::StringAttr { string_index: 3 },
        BinaryAttrTypeEntry::StringAttr { string_index: 99 },
        BinaryAttrTypeEntry::DictionaryAttr {
            entries: vec![(3, 0), (4, 1)],
        },
        BinaryAttrTypeEntry::DenseElementsAttr {
            dims: vec![2],
            element_type: ElementType::F32,
            is_splat: false,
            raw_bytes: vec![0, 0, 128, 63, 0, 0, 0, 64],
        },
        BinaryAttrTypeEntry::DenseElementsAttr {
            dims: Vec::new(),
            element_type: ElementType::F32,
            is_splat: true,
            raw_bytes: vec![0, 0, 128, 63],
        },
        BinaryAttrTypeEntry::DenseResourceAttr {
            dims: vec![2, 2],
            element_type: ElementType::F32,
            resource_index: 0,
        },
        BinaryAttrTypeEntry::DotDimensionNumbersAttr {
            lhs_batching: vec![0],
            rhs_batching: vec![0],
            lhs_contracting: vec![2],
            rhs_contracting: vec![1],
        },
        BinaryAttrTypeEntry::SdyMeshAttr {
            axes: vec![(3, 2), (4, 4)],
        },
        BinaryAttrTypeEntry::SdyShardingAttr {
            mesh_name_index: 5,
            dim_axis_indices: vec![vec![3], vec![4]],
        },
        BinaryAttrTypeEntry::TpuTiledLayoutAttr {
            tile_dims: vec![8, 128],
            memory_space: 1,
        },
        BinaryAttrTypeEntry::UnknownLocAttr,
        BinaryAttrTypeEntry::FileLineColLocAttr {
            file_string_index: 3,
            line: 42,
            column: 7,
        },
        BinaryAttrTypeEntry::FileLineColLocAttr {
            file_string_index: 99,
            line: 1,
            column: 1,
        },
        BinaryAttrTypeEntry::CallSiteLocAttr {
            callee_loc_index: 0,
            caller_loc_index: 1,
        },
        BinaryAttrTypeEntry::FusedLocAttr {
            loc_indices: vec![0, 1],
        },
        BinaryAttrTypeEntry::NameLocAttr {
            name_string_index: 3,
            child_loc_index: 0,
        },
        BinaryAttrTypeEntry::NameLocAttr {
            name_string_index: 99,
            child_loc_index: 0,
        },
    ];
    let mut bin_mod_enc = MlirBytecodeEncoder::new("MLIR20.0.0");
    for s in &sample_strings {
        let _ = bin_mod_enc.intern_string(s);
    }
    bin_mod_enc.dialects.push(String::from("vhlo"));
    let t_4xf32_idx = bin_mod_enc.intern_binary_attr_type(BinaryAttrTypeEntry::RankedTensorType {
        dims: vec![4],
        element_type: ElementType::F32,
        memory_space: 0,
    });
    assert_eq!(
        bin_mod_enc.intern_binary_attr_type(BinaryAttrTypeEntry::RankedTensorType {
            dims: vec![4],
            element_type: ElementType::F32,
            memory_space: 0,
        }),
        t_4xf32_idx
    );
    for entry in &all_bin_entries {
        let raw = entry.encode_binary();
        assert_ne!(raw.len(), 0);
        let decoded = BinaryAttrTypeEntry::decode_binary(&raw);
        assert_eq!(decoded.ok().as_ref(), Some(entry));
        let _ = entry.to_canonical_mlir_string(&sample_strings);
        let _ = bin_mod_enc.intern_binary_attr_type(entry.clone());
    }
    assert!(BinaryAttrTypeEntry::decode_binary(b"bad").is_err());
    assert!(BinaryAttrTypeEntry::decode_binary(&[]).is_err());
    assert!(BinaryAttrTypeEntry::decode_binary(&[0x00, 0x01]).is_err());
    let bad_tag = encode_mlir_prefix_varint(99);
    assert!(BinaryAttrTypeEntry::decode_binary(&bad_tag).is_err());
    let mut trunc_float = encode_mlir_prefix_varint(6);
    trunc_float.extend_from_slice(&encode_mlir_prefix_varint(11));
    trunc_float.extend_from_slice(&[1, 2, 3]);
    assert!(BinaryAttrTypeEntry::decode_binary(&trunc_float).is_err());

    let _ = bin_mod_enc.add_resource_blob(vec![
        0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64,
    ]);
    bin_mod_enc.operations.push(MlirBytecodeOpNode {
        name_index: 0, // vhlo.func_v1
        encoding_mask: 0x80 | 0x10,
        attr_dict_index: None,
        operands: Vec::new(),
        result_type_indices: vec![t_4xf32_idx],
        successors: Vec::new(),
        num_regions: 1,
        properties_index: None,
        inline_regions: vec![vec![MlirBytecodeOpNode {
            name_index: 2, // vhlo.add_v1
            encoding_mask: 0x86,
            attr_dict_index: None,
            operands: vec![0, 1],
            result_type_indices: vec![t_4xf32_idx],
            successors: Vec::new(),
            num_regions: 0,
            properties_index: None,
            inline_regions: Vec::new(),
            region_block_arg_types: Vec::new(),
        }]],
        region_block_arg_types: vec![vec![t_4xf32_idx, t_4xf32_idx]],
    });
    let bin_mod_bytes = bin_mod_enc.encode_to_bytes();
    let bin_mod_dec = MlirBytecodeHeader::decode(&bin_mod_bytes);
    assert!(bin_mod_dec.is_ok());
    if let Ok(mut b_hdr) = bin_mod_dec {
        assert_ne!(
            b_hdr.decode_custom_binary_entries(),
            [] as [BinaryAttrTypeEntry; 0]
        );
        let b_ast = b_hdr.to_ast_module();
        assert_eq!(b_ast.functions.len(), 1);
        assert_eq!(b_ast.functions.first().map(|f| f.arguments.len()), Some(2));
        b_hdr.attr_type_entries.clear();
        let (tys, attrs) = b_hdr.decode_binary_attr_types();
        assert_ne!(tys, [] as [MlirType; 0]);
        assert_ne!(attrs, [] as [MlirAttribute; 0]);
    }
    let compiled_bin_vhlo = CompiledProgram::compile("mlir", &bin_mod_bytes, b"");
    assert!(compiled_bin_vhlo.is_ok());
}
