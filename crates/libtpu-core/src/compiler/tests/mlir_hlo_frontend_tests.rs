//! Unit tests for deserialization errors, lexer, recursive-descent MLIR, and textual HLO.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::compiler::TpuInstructionBundleVliwExt as _;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_deserialize_error_branches() {
    assert!(CompiledProgram::deserialize(b"short").is_err());
    assert!(CompiledProgram::deserialize(b"BADMAGIC123456789").is_err());
    assert!(CompiledProgram::deserialize(EXECUTABLE_MAGIC).is_err());

    let mut bad_ver = Vec::from(EXECUTABLE_MAGIC.as_slice());
    bad_ver.extend_from_slice(&99_u32.to_le_bytes());
    assert!(CompiledProgram::deserialize(&bad_ver).is_err());

    let mut missing_op = Vec::from(EXECUTABLE_MAGIC.as_slice());
    missing_op.extend_from_slice(&EXECUTABLE_FORMAT_VERSION.to_le_bytes());
    assert!(CompiledProgram::deserialize(&missing_op).is_err());

    let mut bad_op = Vec::from(EXECUTABLE_MAGIC.as_slice());
    bad_op.extend_from_slice(&EXECUTABLE_FORMAT_VERSION.to_le_bytes());
    bad_op.push(250);
    assert!(CompiledProgram::deserialize(&bad_op).is_err());

    let mut trunc_fmt_u32 = Vec::from(EXECUTABLE_MAGIC.as_slice());
    trunc_fmt_u32.extend_from_slice(&EXECUTABLE_FORMAT_VERSION.to_le_bytes());
    trunc_fmt_u32.push(0);
    assert!(CompiledProgram::deserialize(&trunc_fmt_u32).is_err());

    let mut empty_src_payload = Vec::from(EXECUTABLE_MAGIC.as_slice());
    empty_src_payload.extend_from_slice(&EXECUTABLE_FORMAT_VERSION.to_le_bytes());
    empty_src_payload.push(0);
    empty_src_payload.extend_from_slice(&4_u32.to_le_bytes());
    empty_src_payload.extend_from_slice(b"mlir");
    empty_src_payload.extend_from_slice(&0_u32.to_le_bytes());
    empty_src_payload.extend_from_slice(&0_u32.to_le_bytes());
    assert!(CompiledProgram::deserialize(&empty_src_payload).is_err());

    let mut trunc_fmt = Vec::from(EXECUTABLE_MAGIC.as_slice());
    trunc_fmt.extend_from_slice(&EXECUTABLE_FORMAT_VERSION.to_le_bytes());
    trunc_fmt.push(0);
    trunc_fmt.extend_from_slice(&100_u32.to_le_bytes());
    assert!(CompiledProgram::deserialize(&trunc_fmt).is_err());

    let mut bad_utf8_fmt = Vec::from(EXECUTABLE_MAGIC.as_slice());
    bad_utf8_fmt.extend_from_slice(&EXECUTABLE_FORMAT_VERSION.to_le_bytes());
    bad_utf8_fmt.push(0);
    bad_utf8_fmt.extend_from_slice(&2_u32.to_le_bytes());
    bad_utf8_fmt.extend_from_slice(&[0xff, 0xfe, 0, 0, 0, 0]);
    assert!(CompiledProgram::deserialize(&bad_utf8_fmt).is_err());

    let mut trunc_src = Vec::from(EXECUTABLE_MAGIC.as_slice());
    trunc_src.extend_from_slice(&EXECUTABLE_FORMAT_VERSION.to_le_bytes());
    trunc_src.push(0);
    trunc_src.extend_from_slice(&4_u32.to_le_bytes());
    trunc_src.extend_from_slice(b"mlir");
    trunc_src.extend_from_slice(&100_u32.to_le_bytes());
    assert!(CompiledProgram::deserialize(&trunc_src).is_err());

    let trunc_opt_test = b"module @cst_vec { func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> { %0 = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
 func.return %0 : tensor<2xf32> } }";
    assert!(CompiledProgram::compile("mlir", trunc_opt_test, b"").is_ok());
    let cst_single_test = b"module @cst_s1 { func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> { %0 = stablehlo.constant dense<5.0> : tensor<1xf32>
 return %0 : tensor<1xf32> } }";
    assert!(CompiledProgram::compile("mlir", cst_single_test, b"").is_ok());
    let hlo_entry_test = b"HloModule m
ENTRY %main (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %r = f32[4] negate(%x)
}";
    let hlo_entry_res = CompiledProgram::compile("hlo", hlo_entry_test, b"");
    assert!(hlo_entry_res.is_ok());
    if let Ok(prog) = hlo_entry_res {
        let ba = prog.build_buffer_assignment_proto();
        assert_eq!(ba.buffer_allocations.len(), 3);
        assert!(
            <crate::proto::BufferAssignmentProto as crate::proto::ProtoSchemaMessage>::decode_proto(
                &crate::proto::ProtoSchemaMessage::encode_proto(&ba),
            )
            .ok()
            .is_some()
        );
    }

    let mut trunc_opt = Vec::from(EXECUTABLE_MAGIC.as_slice());
    trunc_opt.extend_from_slice(&EXECUTABLE_FORMAT_VERSION.to_le_bytes());
    trunc_opt.push(0);
    trunc_opt.extend_from_slice(&4_u32.to_le_bytes());
    trunc_opt.extend_from_slice(b"mlir");
    trunc_opt.extend_from_slice(&2_u32.to_le_bytes());
    trunc_opt.extend_from_slice(b"id");
    trunc_opt.extend_from_slice(&100_u32.to_le_bytes());
    assert!(CompiledProgram::deserialize(&trunc_opt).is_err());

    let hdr = ExecutableBinaryHeader {
        magic: *EXECUTABLE_MAGIC,
        version_le: EXECUTABLE_FORMAT_VERSION,
    };
    assert_eq!(hdr.clone(), hdr);
    assert_ne!(format!("{hdr:?}"), "");

    // Test petgraph + indexmap DAG analysis (valid DAG and cyclic graph)
    let valid_comp = HloComputationProto {
        name: String::from("dag_main"),
        id: 1,
        root_id: 3,
        instructions: vec![
            HloInstructionProto {
                name: String::from("p0"),
                opcode: String::from("parameter"),
                shape: Some(ShapeProto {
                    element_type: 11,
                    dimensions: vec![16, 128],
                    ..ShapeProto::default()
                }),
                id: 1,
                operand_ids: vec![999], // external/unknown operand ID gracefully ignored
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                name: String::from("neg"),
                opcode: String::from("negate"),
                id: 2,
                operand_ids: vec![1],
                ..HloInstructionProto::default()
            },
        ],
        ..HloComputationProto::default()
    };
    let dag_res = analyze_hlo_computation_dag(&valid_comp);
    assert!(dag_res.is_ok());
    if let Ok(dag_rep) = dag_res {
        assert_eq!(dag_rep.topological_order, vec![1, 2]);
        assert_eq!(dag_rep.buffer_offsets.len(), 2);
        assert_eq!(dag_rep.total_hbm_bytes, 12288);
        assert_eq!(dag_rep.clone(), dag_rep);
        assert_ne!(format!("{dag_rep:?}"), "");
    }

    let cyclic_comp = HloComputationProto {
        name: String::from("cyclic"),
        id: 2,
        root_id: 2,
        instructions: vec![
            HloInstructionProto {
                name: String::from("a"),
                opcode: String::from("negate"),
                id: 1,
                operand_ids: vec![2],
                ..HloInstructionProto::default()
            },
            HloInstructionProto {
                name: String::from("b"),
                opcode: String::from("negate"),
                id: 2,
                operand_ids: vec![1],
                ..HloInstructionProto::default()
            },
        ],
        ..HloComputationProto::default()
    };
    assert!(analyze_hlo_computation_dag(&cyclic_comp).is_err());
    assert!(CompiledProgram::parse_hlo_shape_token("[2,2]").is_err());

    // Test constant folding (NegF32, AddF32, MulF32 on Constant bundles), CSE, and liveness intervals
    let cst_fold_mlir = b"module @cst_fold {

      func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {

        %c0 = stablehlo.constant dense<2.0> : tensor<4xf32>

        %c1 = stablehlo.negate %c0

        %c2 = stablehlo.add %c0, %c1

        %c3 = stablehlo.multiply %c0, %c2

        %x0 = stablehlo.add %arg0, %c3

        %x1 = stablehlo.add %arg0, %c3

        %x2 = stablehlo.negate %x1

        %rng = stablehlo.rng_bit_generator %x2

        return %x1 : tensor<4xf32>

      }

    }";
    let cst_fold_res = CompiledProgram::compile("mlir", cst_fold_mlir, b"");
    assert!(cst_fold_res.is_ok());
    if let Ok(prog) = cst_fold_res {
        let intervals = prog.compute_liveness_intervals();
        assert_ne!(intervals, [] as [RegisterLivenessInterval; 0]);
        if let Some(iv) = intervals.first() {
            assert_eq!(iv.slot_index, 0);
            assert_ne!(format!("{iv:?}"), "");
        }
    }
    let cse_key = CseExpressionKey {
        opcode: TpuOpCode::Slice,
        operand_slots: vec![0],
        attrs: InstructionAttrs::default(),
    };
    assert_eq!(cse_key.clone(), cse_key);
    assert_ne!(format!("{cse_key:?}"), "");

    // Test LloBundle 64-byte codec and to_ir_bundle roundtrip across arities 0, 1, 2, 3 and invalid opcodes
    for (op, ops) in [
        (TpuOpCode::Constant, vec![]),
        (TpuOpCode::NegF32, vec![0]),
        (TpuOpCode::AddF32, vec![0, 1]),
        (TpuOpCode::Select, vec![0, 1, 2]),
    ] {
        let bundle = TpuInstructionBundle {
            pc_offset: 3,
            opcode: op,
            operand_slots: ops,
            output_slot: 4,
            sync_flag_id: 7,
            attrs: InstructionAttrs::default(),
        };
        let vliw = LloBundle::from_ir_bundle(&bundle);
        assert!(vliw.is_ok());
        if let Ok(lb) = vliw {
            let raw_bytes = lb.to_bytes();
            let decoded = decode_canonical_64b_bundle(&raw_bytes, 0);
            assert!(decoded.is_ok());
            let roundtripped = lb.to_ir_bundle(3);
            assert_eq!(roundtripped.ok().map(|b| b.opcode), Some(bundle.opcode));
        }
    }
    let mut bad_vliw = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AddF32,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs::default(),
    }
    .encode_architectural_bundle();
    bad_vliw.vector_slots[0].opcode = 300;
    let mut bad_bytes_300 = bad_vliw.to_bytes();
    bad_bytes_300[7] ^= 0xFF;
    assert!(decode_canonical_64b_bundle(&bad_bytes_300, 0).is_err());
    assert!(bad_vliw.to_ir_bundle(0).is_err());
    bad_vliw.vector_slots[0].opcode = 250;
    assert!(bad_vliw.to_ir_bundle(0).is_err());

    // Test LloBundle::from_ir_bundle bounds validation
    let valid_ir = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AddF32,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs::default(),
    };
    assert!(LloBundle::from_ir_bundle(&valid_ir).is_ok());
    let overflow_out_ir = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AddF32,
        operand_slots: vec![0, 1],
        output_slot: 300,
        sync_flag_id: 1,
        attrs: InstructionAttrs::default(),
    };
    assert!(LloBundle::from_ir_bundle(&overflow_out_ir).is_err());
    let overflow_op_ir = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AddF32,
        operand_slots: vec![0, 256],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs::default(),
    };
    assert!(LloBundle::from_ir_bundle(&overflow_op_ir).is_err());

    // Test HloParser::parse_module and MlirBytecodeHeader::decode_strict
    assert!(HloParser::parse_module("").is_err());
    assert!(HloParser::parse_module("module @m { \"unclosed }").is_err());
    assert!(HloParser::parse_module("module @m { } }").is_err());
    assert!(HloParser::parse_module("module @m { ( }").is_err());
    assert!(HloParser::parse_module("SYNTAX_ERROR").is_err());
    assert!(HloParser::parse_module("INVALID_HLO").is_err());
    let parsed_mod_res =
        HloParser::parse_module("module @m { %0 = stablehlo.add(%arg0, %arg1) : [4] }");
    assert!(parsed_mod_res.is_ok());
    if let Ok(parsed_mod) = parsed_mod_res {
        assert_eq!(parsed_mod.primary_op, TpuOpCode::AddF32);
        assert_eq!(parsed_mod.clone(), parsed_mod);
        assert_ne!(format!("{parsed_mod:?}"), "");
    }
    assert!(CompiledProgram::parse_hlo_shape_token("c64[2,2]").is_ok());
    assert!(CompiledProgram::parse_hlo_shape_token("c128[2,2]").is_ok());
    let hlo_tuple_src = "HloModule tuple_out\nENTRY main {\n  %p0 = f32[4] parameter(0)\n  %p1 = f32[4] parameter(1)\n  %sum = f32[4] add(%p0, %p1)\n  %prod = f32[4] multiply(%p0, %p1)\n  ROOT %res = (f32[4], f32[4]) tuple(%sum, %prod)\n}";
    let tuple_res = CompiledProgram::compile("hlo", hlo_tuple_src.as_bytes(), b"");
    assert!(tuple_res.is_ok());
    if let Ok(tuple_mod) = tuple_res {
        assert_eq!(tuple_mod.output_slots.len(), 2);
        assert_eq!(tuple_mod.output_shapes.len(), 2);
    }
    let attr_bundle = TpuInstructionBundle {
        pc_offset: 5,
        opcode: TpuOpCode::ExpF32,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 2,
        attrs: InstructionAttrs {
            iota_dim: 2,
            concat_dim: 3,
            reduce_dims: vec![1],
            ..InstructionAttrs::default()
        },
    };
    let encoded_attr_vliw = attr_bundle.encode_architectural_bundle();
    let decoded_attr_res = TpuInstructionBundle::from_llo_bundle(&encoded_attr_vliw, 0);
    assert!(decoded_attr_res.is_ok());
    if let Ok(decoded_attr_bundle) = decoded_attr_res {
        assert_eq!(decoded_attr_bundle.attrs.iota_dim, 2);
        assert_eq!(decoded_attr_bundle.attrs.concat_dim, 3);
        assert_eq!(decoded_attr_bundle.attrs.reduce_dims, vec![1]);
    }
    let pack_res = CompiledProgram::compile("mlir", b"module @pack { stablehlo.add }", b"");
    assert!(pack_res.is_ok());
    if let Ok(mut pack_prog) = pack_res {
        pack_prog.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 3,
                sync_flag_id: 2,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: 4,
                sync_flag_id: 3,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::ExpF32,
                operand_slots: vec![0],
                output_slot: 5,
                sync_flag_id: 4,
                attrs: InstructionAttrs::default(),
            },
        ];
        pack_prog.pass_hlo_operator_fusion();
        assert_eq!(
            pack_prog
                .instruction_bundles
                .get(1)
                .and_then(|b| b.attrs.fused_epilogue_op),
            Some(TpuOpCode::AddF32)
        );
        let packed_vliw = pack_prog.pack_independent_vliw_bundles();
        assert_eq!(packed_vliw.len(), 2);
        let _cfg_guard = crate::config::GLOBAL_CONFIG_TEST_LOCK.lock();
        for tpu_gen in [
            crate::types::TpuGeneration::V7x,
            crate::types::TpuGeneration::V6e,
            crate::types::TpuGeneration::V5p,
            crate::types::TpuGeneration::V5e,
        ] {
            crate::config::set_global_init_config(crate::config::TpuInitConfig {
                generation: tpu_gen,
                ..crate::config::TpuInitConfig::default()
            });
            pack_prog.pass_llo_vliw_bundle_scheduling();
            let sched = LloVliwScheduler::new(tpu_gen);
            assert_eq!(sched.clone(), sched);
            assert_ne!(format!("{sched:?}"), "");
            let _ = sched.instruction_latency_cycles(TpuOpCode::Constant);
            let _ = sched.instruction_latency_cycles(TpuOpCode::AllReduceSumF32);
            let mut sched_inputs = pack_prog.instruction_bundles.clone();
            sched_inputs.push(TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::AllReduceSumF32,
                operand_slots: vec![5],
                output_slot: 6,
                sync_flag_id: 5,
                attrs: InstructionAttrs::default(),
            });
            let scheduled = sched.schedule_bundles(&sched_inputs);
            assert_eq!(scheduled.len(), 5);
            for (pc_i, sb) in scheduled.iter().enumerate() {
                let _ = sb.active_slot_count();
                let _ = sb.stall_cycles;
                let dis = disassemble_llo_bundle(sb, pc_i);
                assert!(dis.contains("[pc="));
            }
        }
        if let Some(first_bundle) = pack_prog.instruction_bundles.first() {
            let mut zero_gen_vliw = first_bundle.encode_architectural_bundle();
            zero_gen_vliw.vector_slots[0].opcode = 999;
            assert!(disassemble_llo_bundle(&zero_gen_vliw, 0).contains("AddF32"));
        }
    }
    assert!(MlirBytecodeHeader::decode_strict(MLIR_BYTECODE_MAGIC).is_ok());
    assert!(MlirBytecodeHeader::decode_strict(b"not_mlir").is_err());

    // Test pass_algebraic_simplifier across uniform vs non-uniform constant tensors
    let alg_res = CompiledProgram::compile("mlir", b"module @alg { stablehlo.add }", b"");
    assert!(alg_res.is_ok());
    if let Ok(mut prog) = alg_res {
        let zero_bytes = ElementType::F32.pack_from_f64_slice(&[0.0, 0.0]);
        let one_bytes = ElementType::F32.pack_from_f64_slice(&[1.0, 1.0]);
        let mixed_bytes = ElementType::F32.pack_from_f64_slice(&[0.0, 5.0]);
        prog.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    constant_bytes: zero_bytes,
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 2,
                sync_flag_id: 2,
                attrs: InstructionAttrs {
                    constant_bytes: one_bytes,
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 3,
                sync_flag_id: 3,
                attrs: InstructionAttrs {
                    constant_bytes: mixed_bytes,
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: 4,
                sync_flag_id: 4,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![1, 4],
                output_slot: 5,
                sync_flag_id: 5,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 5,
                opcode: TpuOpCode::MulF32,
                operand_slots: vec![5, 2],
                output_slot: 6,
                sync_flag_id: 6,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 6,
                opcode: TpuOpCode::MulF32,
                operand_slots: vec![2, 6],
                output_slot: 7,
                sync_flag_id: 7,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 7,
                opcode: TpuOpCode::MulF32,
                operand_slots: vec![7, 1],
                output_slot: 8,
                sync_flag_id: 8,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 8,
                opcode: TpuOpCode::MulF32,
                operand_slots: vec![1, 7],
                output_slot: 9,
                sync_flag_id: 9,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 9,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 3],
                output_slot: 10,
                sync_flag_id: 10,
                attrs: InstructionAttrs::default(),
            },
        ];
        prog.pass_algebraic_simplifier();
        assert!(prog.to_isa_program_proto().is_ok());
        assert!(prog.to_serialized_executable_proto().is_ok());
        let mut bad_prog = prog.clone();
        bad_prog.compile_options_bytes = vec![0xFF, 0xFF, 0xFF];
        assert!(bad_prog.to_serialized_executable_proto().is_err());
        let opcodes: Vec<TpuOpCode> = prog.instruction_bundles.iter().map(|b| b.opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                TpuOpCode::Constant,
                TpuOpCode::Constant,
                TpuOpCode::Constant,
                TpuOpCode::Identity,
                TpuOpCode::Identity,
                TpuOpCode::Identity,
                TpuOpCode::Identity,
                TpuOpCode::Identity,
                TpuOpCode::Identity,
                TpuOpCode::AddF32,
            ]
        );
    }
}

#[test]
fn test_lexer_comments_strings_hex_and_sigils() {
    let src = r#"
        // Single-line comment with UTF-8: λ -> 🚀
        /* Multi-line block comment
           spanning lines */
        #loc0 = loc("model.py":42:8)
        !tpu_sem = !tpu.semaphore
        module @test_mod {
            func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                ^bb0(%x: tensor<4xf32>):
                %0:2 = "stablehlo.custom_call"(%arg0) {
                    backend_config = "line1\nline2\t\"quoted\"\\\r\0\x41\z",
                    hex_data = dense<"0x0000803F00000040">,
                    sci = 1.0e-5,
                    neg_sci = -3.14E+2,
                    pos_num = +2.5,
                    hex_int = 0xFF,
                    hex_flt = 0x1.8p+1,
                    inf_val = +inf,
                    ninf_val = -inf
                } : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) loc(#loc0)
                func.return %0#0 : tensor<4xf32>
            }
        } // trailing comment without newline"#;
    let checked = HloLexer::tokenize_checked(src);
    assert!(checked.is_ok());
    let spanned = HloLexer::tokenize_spanned(src);
    assert!(spanned.len() > 1);
    assert!(
        spanned
            .iter()
            .any(|st| matches!(&st.token, HloToken::AttrAlias(a) if a == "#loc0"))
    );
    assert!(
        spanned
            .iter()
            .any(|st| matches!(&st.token, HloToken::TypeAlias(a) if a == "!tpu_sem"))
    );
    assert!(
        spanned
            .iter()
            .any(|st| matches!(&st.token, HloToken::CaretId(c) if c == "^bb0"))
    );
    assert!(
        spanned
            .iter()
            .any(|st| matches!(&st.token, HloToken::HexBlob(b) if b.len() == 8))
    );
    assert!(
        spanned
            .iter()
            .any(|st| matches!(&st.token, HloToken::SsaValue(s) if s == "%0#0"))
    );

    // Compound punctuation tokens
    let punct_tokens = HloLexer::tokenize("-> ... :: <= >= == != =");
    assert!(punct_tokens.contains(&HloToken::Arrow));
    assert!(punct_tokens.contains(&HloToken::Ellipsis));
    assert!(punct_tokens.contains(&HloToken::DoubleColon));
    assert!(punct_tokens.contains(&HloToken::Le));
    assert!(punct_tokens.contains(&HloToken::Ge));
    assert!(punct_tokens.contains(&HloToken::EqEq));
    assert!(punct_tokens.contains(&HloToken::NotEq));

    // Negative lexer tests: unclosed block comment, unclosed quote, bad \xHH escape, trailing backslash
    assert!(HloLexer::tokenize_checked("/* unclosed comment").is_err());
    assert!(HloLexer::tokenize_checked("\"unclosed string").is_err());
    assert!(HloLexer::tokenize_checked("\"trailing\\").is_err());
    assert!(HloLexer::tokenize_checked("\"bad\\xZZescape\"").is_err());
    assert!(HloLexer::tokenize_checked("\"bad\\x4Zescape\"").is_err());
    assert!(HloLexer::tokenize_checked("a / b /* star * inside */ \"\\x6a\"").is_ok());
    // Direct tokenize on unclosed block comment / string and edge numeric/hex strings
    assert_eq!(HloLexer::tokenize("/* unclosed").len(), 0);
    let edge_tokens =
        HloLexer::tokenize("-infinity +infinity -a +b \"0x\" \"0x123\" \"0x12zz\" \"0xdeadbeef\"");
    assert!(edge_tokens.contains(&HloToken::Punct('-')));
    assert!(edge_tokens.contains(&HloToken::Punct('+')));
    let _ = HloLexer::tokenize_spanned("\"unclosed");
    let _ = HloLexer::tokenize_spanned("\"bad\\x1\"");
    let _ = HloLexer::tokenize_spanned("\"bad\\");
    assert!(HloParser::parse_verified_ast_module("").is_err());
    assert!(CompiledProgram::compile("mlir", b"sdy.mesh", b"").is_ok());
    assert!(CompiledProgram::compile("mlir", b"sdy.mesh @m = <[\"x\"=2]>", b"").is_ok());
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_ast_types_attributes_and_helpers() {
    for (prefix, expected_kind, expected_str) in [
        ("stablehlo", DialectKind::StableHlo, "stablehlo"),
        ("vhlo", DialectKind::Vhlo, "vhlo"),
        ("mhlo", DialectKind::Mhlo, "mhlo"),
        ("chlo", DialectKind::Chlo, "chlo"),
        ("sdy", DialectKind::Sdy, "sdy"),
        ("tpu", DialectKind::TpuMosaic, "tpu"),
        ("func", DialectKind::Func, "func"),
        ("arith", DialectKind::Arith, "arith"),
        ("scf", DialectKind::Scf, "scf"),
        ("vector", DialectKind::Vector, "vector"),
        ("memref", DialectKind::MemRef, "memref"),
        ("builtin", DialectKind::Builtin, "builtin"),
        ("other", DialectKind::XlaHlo, "hlo"),
    ] {
        let dk = DialectKind::from_prefix(prefix);
        assert_eq!(dk, expected_kind);
        assert_eq!(dk.as_str(), expected_str);
    }

    assert_eq!(DimensionSize::Static(8).concrete_or_bound(), 8);
    assert_eq!(DimensionSize::Bounded(16).concrete_or_bound(), 16);
    assert_eq!(DimensionSize::Dynamic.concrete_or_bound(), 1);
    assert!(!DimensionSize::Static(8).is_dynamic());
    assert!(DimensionSize::Bounded(16).is_dynamic());
    assert!(DimensionSize::Dynamic.is_dynamic());

    for (space_str, expected_space) in [
        ("hbm", Some(TpuMemorySpace::Hbm)),
        ("vmem", Some(TpuMemorySpace::Vmem)),
        ("smem", Some(TpuMemorySpace::Smem)),
        ("cmem", Some(TpuMemorySpace::Cmem)),
        ("semaphore_mem", Some(TpuMemorySpace::SemaphoreMem)),
        ("unknown", None),
    ] {
        assert_eq!(TpuMemorySpace::from_ident(space_str), expected_space);
    }

    for (dir_str, expected_dir) in [
        ("EQ", ComparisonDirection::Eq),
        ("NE", ComparisonDirection::Ne),
        ("GE", ComparisonDirection::Ge),
        ("GT", ComparisonDirection::Gt),
        ("LE", ComparisonDirection::Le),
        ("LT", ComparisonDirection::Lt),
    ] {
        let parsed = ComparisonDirection::from_ident(dir_str);
        assert_eq!(parsed, Some(expected_dir));
        assert_eq!(expected_dir.as_str(), dir_str);
    }
    assert!(ComparisonDirection::from_ident("BAD").is_none());

    for (ct_str, expected_ct) in [
        ("FLOAT", Some(ComparisonType::Float)),
        ("TOTALORDER", Some(ComparisonType::TotalOrder)),
        ("SIGNED", Some(ComparisonType::Signed)),
        ("UNSIGNED", Some(ComparisonType::Unsigned)),
        ("BAD", None),
    ] {
        assert_eq!(ComparisonType::from_ident(ct_str), expected_ct);
    }

    // Test MlirType methods across all variants
    let rt = MlirType::RankedTensor(RankedTensorType {
        dims: vec![DimensionSize::Static(4), DimensionSize::Dynamic],
        element_type: ElementType::F32,
        encoding: Some(TensorEncodingAttr::Bounds(vec![None, Some(8)])),
        layout: None,
    });
    assert_eq!(rt.element_type(), ElementType::F32);
    assert!(rt.to_shape().is_some());

    let unranked = MlirType::UnrankedTensor(ElementType::Bf16);
    assert_eq!(unranked.element_type(), ElementType::Bf16);
    assert!(unranked.to_shape().is_some());

    let mr = MlirType::MemRef(MemRefType {
        dims: vec![DimensionSize::Static(8), DimensionSize::Static(128)],
        element_type: ElementType::Bf16,
        layout: Some(MemRefLayoutAttr::Tiled {
            tile_dims: vec![8, 128],
        }),
        memory_space: Some(TpuMemorySpace::Vmem),
    });
    assert_eq!(mr.element_type(), ElementType::Bf16);
    assert!(mr.to_shape().is_some());

    let vec_ty = MlirType::Vector(VectorType {
        dims: vec![DimensionSize::Static(8), DimensionSize::Static(128)],
        scalable_dims: vec![false, false],
        element_type: ElementType::F32,
    });
    assert_eq!(vec_ty.element_type(), ElementType::F32);
    assert!(vec_ty.to_shape().is_some());

    let quant_ty = MlirType::Quantized(QuantizedElementType {
        storage_type: ElementType::S8,
        expressed_type: ElementType::F32,
        scales: vec![0.05],
        zero_points: vec![2],
        quantized_dimension: None,
    });
    assert_eq!(quant_ty.element_type(), ElementType::S8);
    assert!(quant_ty.to_shape().is_some());

    let sem_ty = MlirType::Semaphore(TpuSemaphoreKind::Dma);
    assert_eq!(sem_ty.element_type(), ElementType::U32);
    assert!(sem_ty.to_shape().is_some());

    let tok_ty = MlirType::Token;
    assert_eq!(tok_ty.element_type(), ElementType::U32);
    assert!(tok_ty.to_shape().is_some());

    let tup_ty = MlirType::Tuple(vec![rt.clone(), MlirType::Scalar(ElementType::S32)]);
    assert_eq!(tup_ty.element_type(), ElementType::F32);
    assert!(tup_ty.to_shape().is_some());
    assert_eq!(tup_ty.flatten_shapes().len(), 2);

    let fn_ty = MlirType::Function(AstFunctionType {
        inputs: vec![rt.clone()],
        results: vec![rt],
    });
    assert_eq!(fn_ty.element_type(), ElementType::F32);
    assert!(fn_ty.to_shape().is_some());

    // Test MlirAttribute helper methods
    let a_i64 = MlirAttribute::DenseI64Array(vec![1, 2, -1]);
    assert_eq!(a_i64.as_usize_vec(), vec![1, 2]);
    let a_arr = MlirAttribute::Array(vec![
        MlirAttribute::Integer { value: 3, ty: None },
        MlirAttribute::Bool(true),
    ]);
    assert_eq!(a_arr.as_usize_vec(), vec![3]);
    let a_de = MlirAttribute::DenseElements(DenseElementsAttr {
        values_f64: vec![4.0, -1.0, 5.0],
        raw_bytes: None,
        is_splat: false,
        tensor_type: None,
    });
    assert_eq!(a_de.as_usize_vec(), vec![4, 5]);
    assert_eq!(MlirAttribute::Bool(false).as_usize_vec().len(), 0);
    assert_eq!(
        MlirAttribute::Integer { value: 7, ty: None }.as_usize(),
        Some(7)
    );
    assert_eq!(MlirAttribute::Bool(true).as_usize(), None);
    assert_eq!(
        MlirAttribute::String(String::from("abc")).as_str(),
        Some("abc")
    );
    assert_eq!(
        MlirAttribute::SymbolRef(vec![String::from("m"), String::from("x")]).as_str(),
        Some("x")
    );
    assert_eq!(MlirAttribute::Bool(false).as_str(), None);

    let empty_mesh = SdyMeshAttr {
        name: String::from("m"),
        axes: Vec::new(),
        device_ids: vec![0, 1, 2, 3],
    };
    assert_eq!(empty_mesh.total_devices(), 4);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_recursive_descent_mlir_dialects_stablehlo_mhlo_chlo_sdy_mosaic() {
    let mlir_all_dialects = r#"
        #loc0 = loc(unknown)
        #loc1 = loc("train.py":12:4)
        #loc2 = loc(callsite(#loc1 at #loc0))
        #loc3 = loc(fused[#loc0, #loc1])
        #loc4 = loc("step"(#loc1))
        #my_sharding = #sdy.sharding<@mesh, [{"x"}, {"y", ?, p1}], replicated={"z"}, unreduced={"w"}>
        !my_tensor = tensor<4x4xf32>

        module @spmd_mosaic_module attributes {
            mhlo.num_partitions = 8 : i64,
            mhlo.num_replicas = 2 : i64
        } {
            sdy.mesh @mesh = <["x"=2, "y"=4], device_ids=[0, 1, 2, 3, 4, 5, 6, 7]>

            func.func private @helper(%h0: !my_tensor) -> !my_tensor {
                %h1 = chlo.broadcast_add %h0, %h0 {broadcast_dimensions = array<i64: 0, 1>} : (!my_tensor, !my_tensor) -> !my_tensor
                %h2 = chlo.erf %h1 : !my_tensor -> !my_tensor
                %h3 = chlo.lgamma %h2 : !my_tensor -> !my_tensor
                %h4 = chlo.acosh %h3 : !my_tensor -> !my_tensor
                %h5 = chlo.sinh %h4 : !my_tensor -> !my_tensor
                %h6 = chlo.atanh %h5 : !my_tensor -> !my_tensor
                %h7 = chlo.next_after %h6, %h0 : (!my_tensor, !my_tensor) -> !my_tensor
                %h8 = chlo.conj %h7 : !my_tensor -> !my_tensor
                %h9 = chlo.erfc %h8 : !my_tensor -> !my_tensor
                func.return %h9 : !my_tensor
            }

            func.func public @main(
                %arg0: tensor<4x4xf32> {sdy.sharding = #my_sharding} loc(#loc1),
                %arg1: tensor<4x4xf32> {mhlo.sharding = "{devices=[2,4]0,1,2,3,4,5,6,7}"} loc(#loc2)
            ) -> (tensor<4x4xf32> {sdy.sharding = #my_sharding}) attributes {
                tpu.core_type = #tpu.core_type<tensor_core>
            } {
                %c0 = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]]> : tensor<4x4xf32>
                %c_splat = stablehlo.constant dense<2.0> : tensor<4x4xf32>
                %c_hex = stablehlo.constant dense<"0x0000803F000000400000404000008040"> : tensor<4xf32>
                %c_res = stablehlo.constant dense_resource<__elided__> : tensor<4x4xf32>
                %cmp = stablehlo.compare LT, %arg0, %arg1, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
                %sel = stablehlo.select %cmp, %arg0, %arg1 : (tensor<4x4xi1>, tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
                %dot = stablehlo.dot_general %sel, %c0, #stablehlo.dot<
                    lhs_batching_dimensions = [],
                    rhs_batching_dimensions = [],
                    lhs_contracting_dimensions = [1],
                    rhs_contracting_dimensions = [0]
                >, precision = [#stablehlo<precision HIGH>, #stablehlo<precision HIGHEST>] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
                %sh_c = sdy.sharding_constraint %dot <@mesh, [{"x"}, {"y"}]> : tensor<4x4xf32>
                %manual = sdy.manual_computation(%sh_c)
                    in_shardings=[<@mesh, [{"x"}, {"y"}]>]
                    out_shardings=[<@mesh, [{"x"}, {"y"}]>]
                    manual_axes={"x"} (%m_arg: tensor<2x4xf32>) {
                    %m_red = "stablehlo.all_reduce"(%m_arg) ({
                        ^bb0(%r0: tensor<f32>, %r1: tensor<f32>):
                        %r_sum = stablehlo.add %r0, %r1 : tensor<f32>
                        stablehlo.return %r_sum : tensor<f32>
                    }) {
                        channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                        use_global_device_ids = array<i1: true>
                    } : (tensor<2x4xf32>) -> tensor<2x4xf32>
                    sdy.return %m_red : tensor<2x4xf32>
                } : (tensor<4x4xf32>) -> tensor<4x4xf32>
                %red_max = "stablehlo.reduce"(%manual, %c_splat) ({
                    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                    %m = stablehlo.maximum %a, %b : tensor<f32>
                    stablehlo.return %m : tensor<f32>
                }) {dimensions = array<i64: 1>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
                %red_min = "stablehlo.reduce"(%red_max, %c_splat) ({
                    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                    %m = stablehlo.minimum %a, %b : tensor<f32>
                    stablehlo.return %m : tensor<f32>
                }) {dimensions = array<i64: 1>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
                %tup = stablehlo.tuple %red_min, %c_splat : tuple<tensor<4x4xf32>, tensor<4x4xf32>>
                %gte = stablehlo.get_tuple_element %tup {index = 0 : i32} : (tuple<tensor<4x4xf32>, tensor<4x4xf32>>) -> tensor<4x4xf32>
                func.return %gte : tensor<4x4xf32> loc(#loc3)
            }
        }
    "#;

    let ast = HloParser::parse_ast_module(mlir_all_dialects);
    assert!(ast.is_ok());
    let ast_mod = ast.unwrap_or_default();
    assert_eq!(ast_mod.name.as_deref(), Some("spmd_mosaic_module"));
    assert_eq!(ast_mod.functions.len(), 2);
    assert!(ast_mod.sdy_meshes.contains_key("mesh"));
    assert!(verify_ast_module_semantics(&ast_mod).is_ok());

    let lowered = lower_ast_module_to_parsed_hlo(&ast_mod);
    assert!(lowered.is_ok());

    let compiled = CompiledProgram::compile("mlir", mlir_all_dialects.as_bytes(), b"");
    assert!(compiled.is_ok());
    if let Ok(prog) = compiled {
        assert_eq!(prog.num_partitions, 8);
    }
}

#[test]
fn test_mosaic_scf_vector_memref_and_quantized_types_parsing() {
    let mosaic_kernel = r"
        module @mosaic_kernel {
            func.func @kernel(
                %in_vmem: memref<8x128xbf16, #tpu.tiled<(8, 128)>, #tpu.memory_space<vmem>>,
                %out_hbm: memref<8x128xf32, strided<[128, 1], offset: 0>, #tpu.memory_space<hbm>>,
                %smem_buf: memref<16xi32, #tpu.memory_space<smem>>,
                %cmem_buf: memref<16xf32, #tpu.memory_space<cmem>>,
                %sem_mem: memref<1x!tpu.semaphore, #tpu.memory_space<semaphore_mem>>,
                %dma_sem: !tpu.dma_semaphore,
                %q_in: tensor<4x?x!quant.uniform<i8:f32, 0.05:10>, #stablehlo.bounds<?, 16>>,
                %unranked: tensor<*xf32>,
                %c_scalar: complex<f32>,
                %c64_scalar: complex<f64>
            ) -> vector<8x128xf32> {
                %c0 = arith.constant 0 : index
                %c8 = arith.constant 8 : index
                %c1 = arith.constant 1 : index
                %v0 = vector.transfer_read %in_vmem[%c0, %c0] : memref<8x128xbf16>, vector<8x128xbf16>
                %loop_res = scf.for %iv = %c0 to %c8 step %c1 iter_args(%acc = %v0) -> (vector<8x128xbf16>) {
                    %loaded = tpu.vector_load %in_vmem[%iv, %c0] : memref<8x128xbf16>, vector<8x128xbf16>
                    %prod = tpu.matmul %acc, %loaded {
                        dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<arbitrary>]
                    } : (vector<8x128xbf16>, vector<8x128xbf16>) -> vector<8x128xbf16>
                    scf.yield %prod : vector<8x128xbf16>
                }
                tpu.enqueue_dma %in_vmem, %out_hbm, %dma_sem : (memref<8x128xbf16>, memref<8x128xf32>, !tpu.dma_semaphore) -> ()
                tpu.wait_dma %dma_sem : (!tpu.dma_semaphore) -> ()
                tpu.semaphore_signal %sem_mem : (memref<1x!tpu.semaphore>) -> ()
                %casted = arith.extf %loop_res : vector<8x128xbf16> to vector<8x128xf32>
                func.return %casted : vector<8x128xf32>
            }
        }
    ";
    let parsed = parse_mlir_ast_module(mosaic_kernel);
    assert!(parsed.is_ok());
    let ast = parsed.unwrap_or_default();
    assert_eq!(ast.functions.len(), 1);
    let lowered = lower_ast_module_to_parsed_hlo(&ast);
    assert!(lowered.is_ok());
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_textual_xla_hlo_multi_computation_and_proto_bridge() {
    use self::hlo_parser::HloTextParser;

    let hlo_text = r#"
        HloModule multi_comp_test, entry_computation_layout={(f32[4,4]{1,0:T(8,128)(2,1)S(1)}, f32[<=4, ?]) -> (f32[4], f32[4,4])}, replica_count=2, num_partitions=4, is_scheduled=true, allow_spmd_sharding_propagation_to_output={true}

        %reducer (x: f32[], y: f32[]) -> f32[] {
            %x = f32[] parameter(0)
            %y = f32[] parameter(1)
            ROOT %max = f32[] maximum(f32[] %x, f32[] %y)
        }

        %min_reducer (f32[], f32[]) {
            %x = f32[] parameter(0)
            %y = f32[] parameter(1)
            %min = f32[] minimum(%x, %y)
        }

        ENTRY %main (p0: f32[4,4], p1: f32[4,4]) -> (f32[4], f32[4,4]) {
            %p0 = f32[4,4]{:T(8,128)S(1)} parameter(0), sharding={devices=[2,2]}0,1
            %p1 = f32[4,4]{1,0} parameter(1), sharding={replicated}
            %tok = token[] after-all()
            %init = f32[] constant({0})
            %dyn_op = f32[<=4, ?, @ignore] reshape(%p0, +), iota_dimension=0, backend_config="str_cfg", metadata={op_name="m"}, feature_group_count=1, api_version=API_VERSION_TYPED_FFI
            %conv = f32[4,4] convolution(%p0, %p1), window={size=3x3 stride=1x1 pad=1_1x1_1 lhs_dilate=1x1 rhs_dilate=1x1}, dim_labels=b01f_01io->b01f
            %dot = f32[4,4] dot(%conv, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}, lhs_batch_dims={0}, rhs_batch_dims={0}
            %sliced = f32[2,2] slice(%dot), slice={[0:2:1], [0:2:1]}
            %padded = f32[4,4] pad(%sliced, %init), padding=1_1_0x1_1_0, sharding={replicated}
            %cc = f32[4,4] custom-call(%padded), custom_call_target="tpu_custom_kernel", backend_config={"flag": 1}, channel_id=2, replica_groups={{0,1},{2,3}}, control-predecessors={%tok}
            %w = f32[4,4] while(%cc), condition=%reducer, body=%min_reducer
            %ar = f32[4,4] all-reduce(%w), to_apply=%reducer
            %rs = f32[4,4] reduce-scatter(%ar), to_apply=%reducer
            %unk = f32[4,4] unknown-hlo-op(%rs)
            %red = f32[4] reduce(%unk, %init), dimensions={1}, to_apply=%reducer, direction=LT
            %red2 = f32[4] reduce(%unk, %init), dimensions={1}, to_apply=%min_reducer
            %tup = (f32[4], f32[4,4]) tuple(%red, %cc)
            %gte0 = f32[4] get-tuple-element(%tup), index=0
            %gte_direct = f32[4] get-tuple-element(%red2), index=0
            ROOT %out_tup = (f32[4], f32[4,4]) tuple(%gte0, %cc)
        }
    "#;

    let ast_res = HloParser::parse_ast_module(hlo_text);
    assert!(ast_res.is_ok(), "HLO parse failed: {ast_res:?}");
    let ast = ast_res.unwrap_or_default();
    assert_eq!(ast.hlo_computations.len(), 3);

    // Convert AST -> Proto -> AST -> Lowered
    let mut proto = hlo_ast_to_proto(&ast);
    let _ = hlo_proto_to_ast(&proto);
    proto.entry_computation_id = 0;
    if let Some(comp) = proto.computations.first_mut()
        && let Some(inst) = comp.instructions.first_mut()
        && let Some(sh) = inst.shape.as_mut()
    {
        sh.dimensions.push(-1);
        sh.is_dynamic_dimension.push(true);
    }
    assert_eq!(proto.computations.len(), 3);
    let mut roundtrip_ast = hlo_proto_to_ast(&proto);
    assert_eq!(roundtrip_ast.hlo_computations.len(), 3);
    if let Some(comp) = roundtrip_ast.hlo_computations.first_mut()
        && let Some(inst) = comp.instructions.first_mut()
    {
        inst.result_type = MlirType::Scalar(ElementType::F32);
    }
    let _ = hlo_ast_to_proto(&roundtrip_ast);
    let lowered = lower_ast_module_to_parsed_hlo(&ast);
    assert!(lowered.is_ok());
    if let Ok(lowered_mod) = lowered {
        assert_eq!(lowered_mod.output_shapes.len(), 2);
    }

    let compiled = CompiledProgram::compile("hlo", hlo_text.as_bytes(), b"");
    assert!(compiled.is_ok());
    if let Ok(prog) = compiled {
        assert_eq!(prog.num_replicas, 2);
        assert_eq!(prog.num_partitions, 4);
    }

    // Bare HLO instructions, 1-D layout `{0}`, padding before ROOT, and ROOT on gte / non-tuple
    let bare_hlo = "HloModule bare_mod\n ENTRY %m (p: f32[4]) -> f32[4] {\n %p = f32[4]{0} parameter(0)\n %pad = f32[4] pad(%p, %p), padding=1_1_0\n ROOT %g = f32[4] get-tuple-element(%pad), index=0\n }";
    let bare_ast = HloParser::parse_ast_module(bare_hlo);
    assert!(bare_ast.is_ok(), "bare_hlo failed: {bare_ast:?}");
    assert!(lower_ast_module_to_parsed_hlo(&bare_ast.unwrap_or_default()).is_ok());

    let single_inst_hlo = "HloModule single_mod\n %x = f32[4] negate(%p)";
    let single_ast = HloParser::parse_ast_module(single_inst_hlo);
    assert!(single_ast.is_ok());
    assert!(HloParser::parse_ast_module("HloModule trailing_comma,").is_ok());

    let root_scalar_hlo = "HloModule root_mod\n %comp (x: f32[4]) -> f32[4] {\n %x = f32[4] parameter(0)\n ROOT %neg = f32[4] negate(%x), sharding={unclosed";
    let root_ast = HloParser::parse_ast_module(root_scalar_hlo).unwrap_or_default();
    assert!(lower_ast_module_to_parsed_hlo(&root_ast).is_ok());

    // Negative HloTextParser error branches
    let bad_sp = HloLexer::tokenize_spanned("123");
    assert!(HloTextParser::new(&bad_sp).parse_computation().is_err());
    assert!(HloTextParser::new(&bad_sp).parse_instruction().is_err());
    let bad_op_sp = HloLexer::tokenize_spanned("%x = f32[4] 123");
    assert!(HloTextParser::new(&bad_op_sp).parse_instruction().is_err());
    let bad_sh_sp = HloLexer::tokenize_spanned("bad_dtype[4]");
    assert!(
        HloTextParser::new(&bad_sh_sp)
            .parse_hlo_shape_type()
            .is_err()
    );
    let trail_comma_sp = HloLexer::tokenize_spanned("%x = f32[4] negate(%a), 123");
    assert!(
        HloTextParser::new(&trail_comma_sp)
            .parse_instruction()
            .is_ok()
    );

    // Lowering empty AstModule and top-level MLIR operations / multi-result regions / tuples
    assert!(lower_ast_module_to_parsed_hlo(&AstModule::default()).is_ok());
    let top_mlir = r#"
        %no_opnd = "stablehlo.negate"() : () -> tensor<4xf32>
        %untyped_c = "stablehlo.constant"() {value = dense<2.0>} : () -> tensor<4xf32>
        %a = stablehlo.constant dense<1.0> : tensor<4xf32>
        %s1 = stablehlo.constant dense<1.0> : tensor<1xf32>
        %t = stablehlo.tuple %a, %a : tuple<tensor<4xf32>, tensor<4xf32>>
        stablehlo.tuple %a : tensor<4xf32>
        %g = stablehlo.get_tuple_element %a, index = 0 : (tensor<4xf32>) -> tensor<4xf32>
        %ar = "stablehlo.all_reduce"(%a) ({
        ^bb0(%x: tensor<f32>, %y: tensor<f32>):
            %s = stablehlo.add %x, %y : tensor<f32>
            stablehlo.return %s : tensor<f32>
        }) : (tensor<4xf32>) -> tensor<4xf32>
        %rs = stablehlo.reduce_scatter %a : tensor<4xf32>
        %mc:2 = "sdy.manual_computation"() ({
        ^bb0(%b0: tensor<4xf32>):
            sdy.return %b0, %b0 : tensor<4xf32>, tensor<4xf32>
        }) : () -> (tensor<4xf32>, tensor<4xf32>)
        func.return %t : tuple<tensor<4xf32>, tensor<4xf32>>
    "#;
    let top_ast = parse_mlir_ast_module(top_mlir).unwrap_or_default();
    assert!(lower_ast_module_to_parsed_hlo(&top_ast).is_ok());

    // Verify semantics on nested region and Chlo broadcast with different dims
    let valid_nested_and_chlo = r#"
        func.func @main(%a: tensor<4xf32>, %b: tensor<1xf32>) -> tensor<4xf32> {
            %c = chlo.broadcast_add %a, %b : (tensor<4xf32>, tensor<1xf32>) -> tensor<4xf32>
            %m = "sdy.manual_computation"(%c) ({
            ^bb0(%in: tensor<4xf32>):
                sdy.return %in : tensor<4xf32>
            }) : (tensor<4xf32>) -> tensor<4xf32>
            func.return %m : tensor<4xf32>
        }
    "#;
    let v_ast = HloLexer::tokenize_spanned(valid_nested_and_chlo);
    let v_mod = MlirModuleParser::new(&v_ast)
        .parse_module()
        .unwrap_or_default();
    assert!(verify_ast_module_semantics(&v_mod).is_ok());

    let bad_etype = r"
        func.func @main(%a: tensor<4xf32>, %b: tensor<4xs32>) -> tensor<4xf32> {
            %0 = stablehlo.add %a, %b : (tensor<4xf32>, tensor<4xs32>) -> tensor<4xf32>
            func.return %0 : tensor<4xf32>
        }
    ";
    assert!(HloParser::parse_verified_ast_module(bad_etype).is_err());

    let bad_sdy_dot = r#"
        module @bad_sharding {
            sdy.mesh @mesh = <["tp"=4]>
            func.func @main(%a: tensor<4x8xf32>, %b: tensor<16x4xf32>) -> tensor<4x4xf32> {
                %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<16x4xf32>) -> tensor<4x4xf32>
                func.return %0 : tensor<4x4xf32>
            }
        }
    "#;
    let bad_sdy_ast = parse_mlir_ast_module(bad_sdy_dot).unwrap_or_default();
    assert!(matches!(
        lower_ast_module_to_parsed_hlo(&bad_sdy_ast),
        Err(LibTpuError::ShapeInferenceError { .. })
    ));
}

#[test]
fn test_ast_verification_errors_and_edge_cases() {
    // Undefined SSA value error
    let bad_ssa = r"
        func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
            %0 = stablehlo.add %arg0, %undefined_val : tensor<4xf32>
            func.return %0 : tensor<4xf32>
        }
    ";
    let res_ssa = HloParser::parse_verified_ast_module(bad_ssa);
    assert!(matches!(
        res_ssa,
        Err(LibTpuError::UndefinedSsaValue { .. })
    ));

    // Binary arity mismatch error
    let bad_arity = r#"
        func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
            %0 = "stablehlo.add"(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
            func.return %0 : tensor<4xf32>
        }
    "#;
    let res_arity = HloParser::parse_verified_ast_module(bad_arity);
    assert!(matches!(
        res_arity,
        Err(LibTpuError::ShapeInferenceError { .. })
    ));

    // Shape mismatch error
    let bad_shape = r"
        func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<8xf32>) -> tensor<4xf32> {
            %0 = stablehlo.add %arg0, %arg1 : (tensor<4xf32>, tensor<8xf32>) -> tensor<4xf32>
            func.return %0 : tensor<4xf32>
        }
    ";
    let res_shape = HloParser::parse_verified_ast_module(bad_shape);
    assert!(matches!(
        res_shape,
        Err(LibTpuError::ShapeInferenceError { .. })
    ));

    // sdy.manual_computation missing region error
    let bad_sdy = r#"
        func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
            %0 = "sdy.manual_computation"(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
            func.return %0 : tensor<4xf32>
        }
    "#;
    let res_sdy = HloParser::parse_verified_ast_module(bad_sdy);
    assert!(matches!(
        res_sdy,
        Err(LibTpuError::DialectVerificationError { .. })
    ));

    // Undefined #alias and !alias errors
    let sp_attr = HloLexer::tokenize_spanned("#unknown_alias");
    let mut p_attr = MlirModuleParser::new(&sp_attr);
    assert!(matches!(
        p_attr.parse_attribute(),
        Err(LibTpuError::UndefinedAlias { .. })
    ));

    let sp_type = HloLexer::tokenize_spanned("!unknown_type");
    let mut p_type = MlirModuleParser::new(&sp_type);
    assert!(matches!(
        p_type.parse_type(),
        Err(LibTpuError::UndefinedAlias { .. })
    ));

    // Integer add lowering (`AddS32`)
    let int_mlir = r"
        func.func @main(%a: tensor<4xs32>, %b: tensor<4xs32>) -> tensor<4xs32> {
            %0 = stablehlo.add %a, %b : tensor<4xs32>
            func.return %0 : tensor<4xs32>
        }
    ";
    let int_prog = CompiledProgram::compile("mlir", int_mlir.as_bytes(), b"");
    assert!(int_prog.is_ok());
    if let Ok(p) = int_prog {
        assert_eq!(p.opcode, TpuOpCode::AddS32);
    }

    // Parse float literals (hex floats, bit patterns, nan, inf)
    assert!(parse_float_literal("nan").is_nan());
    assert!(parse_float_literal("inf").is_infinite());
    assert!(parse_float_literal("-inf").is_infinite());
    assert!((parse_float_literal("0x1.8p+1") - 3.0).abs() < 1e-6);
    assert!((parse_float_literal("0x3F800000") - 1.0).abs() < 1e-6);
    assert!((parse_float_literal("0x3FF0000000000000") - 1.0).abs() < 1e-6);
}

#[test]
fn test_classify_all_dialect_operations_and_attributes() {
    let mut attrs = std::collections::BTreeMap::new();
    attrs.insert(
        String::from("comparison_direction"),
        MlirAttribute::ComparisonDirection(ComparisonDirection::Gt),
    );
    for (dialect, mnem) in [
        (DialectKind::Func, "return"),
        (DialectKind::Func, "call"),
        (DialectKind::Sdy, "return"),
        (DialectKind::Sdy, "manual_computation"),
        (DialectKind::Sdy, "sharding_constraint"),
        (DialectKind::Sdy, "data_flow_edge"),
        (DialectKind::Sdy, "mesh"),
        (DialectKind::Sdy, "constant"),
        (DialectKind::Sdy, "all_gather"),
        (DialectKind::Sdy, "all_reduce"),
        (DialectKind::Sdy, "all_slice"),
        (DialectKind::Sdy, "all_to_all"),
        (DialectKind::Sdy, "collective_permute"),
        (DialectKind::Sdy, "reduce_scatter"),
        (DialectKind::Chlo, "top_k"),
        (DialectKind::Chlo, "erf"),
        (DialectKind::Chlo, "tan"),
        (DialectKind::Chlo, "ragged_dot"),
        (DialectKind::Chlo, "broadcast_add"),
        (DialectKind::Chlo, "broadcast_sub"),
        (DialectKind::Chlo, "broadcast_mul"),
        (DialectKind::Chlo, "broadcast_div"),
        (DialectKind::Chlo, "broadcast_max"),
        (DialectKind::Chlo, "broadcast_min"),
        (DialectKind::Chlo, "broadcast_pow"),
        (DialectKind::Chlo, "broadcast_atan2"),
        (DialectKind::Chlo, "broadcast_select"),
        (DialectKind::Chlo, "broadcast_compare"),
        (DialectKind::Chlo, "zeta"),
        (DialectKind::TpuMosaic, "matmul"),
        (DialectKind::TpuMosaic, "enqueue_dma"),
        (DialectKind::TpuMosaic, "wait_dma"),
        (DialectKind::TpuMosaic, "semaphore_signal"),
        (DialectKind::TpuMosaic, "vector_load"),
        (DialectKind::TpuMosaic, "iota"),
        (DialectKind::TpuMosaic, "repeat"),
        (DialectKind::TpuMosaic, "rotate"),
        (DialectKind::TpuMosaic, "concat"),
        (DialectKind::TpuMosaic, "memref_slice"),
        (DialectKind::TpuMosaic, "pack_subelements"),
        (DialectKind::TpuMosaic, "region"),
        (DialectKind::Scf, "for"),
        (DialectKind::Scf, "while"),
        (DialectKind::Scf, "if"),
        (DialectKind::Scf, "yield"),
        (DialectKind::Arith, "constant"),
        (DialectKind::Arith, "addi"),
        (DialectKind::Arith, "addf"),
        (DialectKind::Arith, "subi"),
        (DialectKind::Arith, "muli"),
        (DialectKind::Arith, "divsi"),
        (DialectKind::Arith, "remsi"),
        (DialectKind::Arith, "maxsi"),
        (DialectKind::Arith, "minsi"),
        (DialectKind::Arith, "andi"),
        (DialectKind::Arith, "ori"),
        (DialectKind::Arith, "xori"),
        (DialectKind::Arith, "shli"),
        (DialectKind::Arith, "shrsi"),
        (DialectKind::Arith, "shrui"),
        (DialectKind::Arith, "cmpi"),
        (DialectKind::Arith, "select"),
        (DialectKind::Arith, "negf"),
        (DialectKind::Arith, "index_cast"),
        (DialectKind::Arith, "bitcast"),
        (DialectKind::Vector, "broadcast"),
        (DialectKind::Vector, "contract"),
        (DialectKind::Vector, "extract"),
        (DialectKind::Vector, "insert"),
        (DialectKind::Vector, "multi_reduction"),
        (DialectKind::Vector, "shape_cast"),
        (DialectKind::Vector, "transpose"),
        (DialectKind::Vector, "transfer_read"),
        (DialectKind::MemRef, "load"),
        (DialectKind::MemRef, "subview"),
        (DialectKind::MemRef, "reinterpret_cast"),
        (DialectKind::StableHlo, "while"),
        (DialectKind::StableHlo, "if"),
        (DialectKind::StableHlo, "optimization_barrier"),
    ] {
        let kind = classify_ast_operation(dialect, mnem, ElementType::F32, &attrs, &[]);
        assert_ne!(format!("{kind:?}"), "");
    }

    // Test dialect attributes (#stablehlo.gather, #stablehlo.scatter, #stablehlo<fft_type ...>, etc.)
    let attr_src = r#"
        {
            g = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], operand_batching_dims = [], start_indices_batching_dims = [], start_index_map = [0], index_vector_dim = 1>,
            s = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], input_batching_dims = [], scatter_indices_batching_dims = [], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>,
            cd = #stablehlo<comparison_direction LE>,
            ct = #stablehlo<comparison_type SIGNED>,
            fft1 = #stablehlo<fft_type IFFT>,
            fft2 = #stablehlo<fft_type RFFT>,
            fft3 = #stablehlo<fft_type IRFFT>,
            fft4 = #stablehlo<fft_type FFT>,
            rng1 = #stablehlo<rng_algorithm THREE_FRY>,
            rng2 = #stablehlo<rng_algorithm PHILOX>,
            rng3 = #stablehlo<rng_algorithm DEFAULT>,
            tr1 = #stablehlo<transpose TRANSPOSE>,
            tr2 = #stablehlo<transpose ADJOINT>,
            tr3 = #stablehlo<transpose NO_TRANSPOSE>,
            sp = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"y"}]>]>,
            mesh_inline = #sdy.mesh<["a"=2]>,
            ms = #tpu.memory_space<vmem>,
            aff = affine_map<(d0, d1) -> (d0, d1)>,
            sym_chain = @root::@sub
        }
    "#;
    let tokens = HloLexer::tokenize_spanned(attr_src);
    let mut parser = MlirModuleParser::new(&tokens);
    let dict = parser.parse_attribute_dict();
    assert!(dict.is_ok());
    assert_eq!(dict.unwrap_or_default().len(), 19);
}
