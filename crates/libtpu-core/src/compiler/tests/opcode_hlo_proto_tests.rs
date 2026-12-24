//! Unit tests for `TpuOpCode` variants, compilation formats, and binary `HloModuleProto`.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::compiler::TpuInstructionBundleVliwExt as _;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_opcode_and_compile_variants() {
    for b in 0..=142 {
        let op = TpuOpCode::from_byte(b);
        assert!(op.is_ok());
        assert_eq!(TpuOpCode::from_raw(b), op);
        if let Ok(o) = op {
            let _ = o.arity();
            let _ = o.is_binary();
            let _ = o.is_transcendental();
            let _ = o.has_side_effects();
        }
    }
    assert_eq!(
        ProgramFormat::from_str_checked("mlir").ok(),
        Some(ProgramFormat::Mlir)
    );
    assert_eq!(
        ProgramFormat::from_str_checked("hlo").ok(),
        Some(ProgramFormat::Hlo)
    );
    assert_eq!(
        ProgramFormat::from_str_checked("hlo_with_config").ok(),
        Some(ProgramFormat::HloWithConfig)
    );
    assert!(ProgramFormat::from_str_checked("bad_fmt").is_err());
    assert_eq!(ProgramFormat::Mlir.as_str(), "mlir");
    assert_eq!(ProgramFormat::Hlo.as_str(), "hlo");
    assert_eq!(ProgramFormat::HloWithConfig.as_str(), "hlo_with_config");
    assert_eq!(ProgramFormat::Mlir.clone(), ProgramFormat::Mlir);
    assert_ne!(format!("{:?}", ProgramFormat::Mlir), "");
    assert!(TpuOpCode::from_byte(250).is_err());
    assert!(TpuOpCode::from_raw(250).is_err());
    for m in [
        "shift_left",
        "shift_right_arithmetic",
        "shift_right_logical",
        "population_count",
        "count_leading_zeros",
        "convolution",
        "gather",
        "scatter",
        "dynamic_update_slice",
        "dynamic_slice",
        "reduce_window",
        "sort",
        "rng_bit_generator",
        "tpu.memref_slice",
        "tpu.erase_memref_layout",
        "all_to_all",
        "exponential_minus_one",
        "log_plus_one",
        "logistic",
        "erf",
        "round_nearest_even",
        "sign",
        "is_finite",
        "power",
        "atan2",
        "clamp",
        "popcnt",
        "pad",
        "select_and_scatter",
        "batch_norm_inference",
        "fft",
        "cholesky",
        "triangular_solve",
        "expm1",
        "log1p",
        "round_nearest_afz",
        "cbrt",
        "tan(",
        "stablehlo.tan",
        "top_k",
        "uniform_quantize",
        "uniform_dequantize",
        "partition_id",
        "replica_id",
        "after_all",
        "infeed",
        "outfeed",
        "send",
        "recv",
        "get_tuple_element",
        "tuple",
    ] {
        assert!(CompiledProgram::compile("mlir", m.as_bytes(), b"").is_ok());
    }

    for hlo_spec in [
        "f32[2,3]{1,0}",
        "f64[4]",
        "bf16[4]",
        "f16[4]",
        "s32[4]",
        "s64[4]",
        "s16[4]",
        "s8[4]",
        "u32[4]",
        "u64[4]",
        "u16[4]",
        "u8[4]",
        "pred[4]",
        "i1[]",
    ] {
        assert!(CompiledProgram::parse_hlo_shape_token(hlo_spec).is_ok());
    }
    assert!(CompiledProgram::parse_hlo_shape_token("unknown[4]").is_err());
    assert!(CompiledProgram::parse_hlo_shape_token("f32[bad]").is_err());
    assert!(CompiledProgram::parse_hlo_shape_token("no_brackets").is_err());

    assert_eq!(
        CompiledProgram::parse_usize_list_attr("permutation = [1, 0]", "permutation"),
        vec![1, 0]
    );
    assert_eq!(
        CompiledProgram::parse_usize_list_attr("permutation = ]1, 0[", "permutation"),
        [] as [usize; 0]
    );
    assert!(
        CompiledProgram::parse_usize_list_attr_checked("permutation = ]1, 0[", "permutation")
            .is_err()
    );
    assert!(
        CompiledProgram::parse_usize_list_attr_checked(
            "permutation = [99999999999999999999999999999]",
            "permutation"
        )
        .is_err()
    );
    assert_eq!(
        CompiledProgram::parse_single_usize_attr("dimension = 2, iota_dimension = 1", "dimension"),
        Some(2)
    );
    assert!(CompiledProgram::parse_single_usize_attr("dimension : 2", "dimension").is_none());
    assert!(CompiledProgram::parse_single_usize_attr("dimension = bad", "dimension").is_none());
    assert_eq!(
        CompiledProgram::parse_usize_list_attr(
            "permutation = array<i64: 1, bad, 0>",
            "permutation"
        ),
        vec![1, 0]
    );
    let lex_tokens = HloLexer::tokenize("module @m -> -1.5 %a0 _x");
    let spanned_tokens = HloLexer::tokenize_spanned("module @m -> -1.5 %a0 _x");
    assert_eq!(spanned_tokens.len(), lex_tokens.len());
    if let Some(first_sp) = spanned_tokens.first() {
        assert_eq!(first_sp.clone(), *first_sp);
        assert_eq!(first_sp.span.clone(), first_sp.span);
        assert_ne!(format!("{first_sp:?}{:?}", first_sp.span), "");
    }
    assert_ne!(format!("{HloLexer:?}{HloParser:?}{lex_tokens:?}"), "");
    assert_eq!(lex_tokens.clone(), lex_tokens);

    let dense_attrs = CompiledProgram::parse_instruction_attrs(
        r#"stablehlo.constant dense<2.5> comparison_direction = #stablehlo<comparison_direction LT> call_target_name = "my_cc" : tensor<4xf32>"#,
        &[],
        ElementType::F32,
    );
    assert_eq!(dense_attrs.constant_bytes.len(), 16);
    assert_eq!(dense_attrs.comparison_direction, "LT");
    assert_eq!(dense_attrs.custom_call_target, "my_cc");
    let dense_list_attrs = CompiledProgram::parse_instruction_attrs(
        "stablehlo.constant dense<[1.0, 2.0]>",
        &[],
        ElementType::F32,
    );
    assert_eq!(dense_list_attrs.constant_bytes.len(), 8);
    let hlo_shape_attrs = CompiledProgram::parse_instruction_attrs(
        "f32[2,2] transpose(%p0), dimensions={1,0}, iota_dimension = 1",
        &[],
        ElementType::F32,
    );
    assert!(hlo_shape_attrs.output_shape.is_some());
    assert_eq!(hlo_shape_attrs.iota_dim, 1);
    let concat_attrs = CompiledProgram::parse_instruction_attrs(
        "stablehlo.concatenate %0, %1, dimension = 2 : tensor<4xf32>",
        &[],
        ElementType::F32,
    );
    assert_eq!(concat_attrs.concat_dim, 2);

    for spec in [
        "tensor<4xf32>",
        "tensor<2x2xf64>",
        "tensor<4xbf16>",
        "tensor<4xf16>",
        "tensor<4xs32>",
        "tensor<4xs64>",
        "tensor<4xs16>",
        "tensor<4xs8>",
        "tensor<4xu32>",
        "tensor<4xu64>",
        "tensor<4xu16>",
        "tensor<4xu8>",
        "tensor<4xi1>",
        "tensor<4xc64>",
        "tensor<4xc128>",
        "tensor<4xf8e5m2>",
        "tensor<4xf8e4m3fn>",
        "tensor<4xf8e4m3b11fnuz>",
        "tensor<4xs4>",
        "tensor<4xi4>",
        "tensor<4xu4>",
        "tensor<4xui4>",
        "tensor<4xs2>",
        "tensor<4xi2>",
        "tensor<4xu2>",
        "tensor<4xui2>",
    ] {
        assert!(CompiledProgram::parse_tensor_type(spec).is_ok());
    }
    assert!(CompiledProgram::parse_tensor_type("tensor<f32>").is_ok());
    assert!(CompiledProgram::parse_tensor_type("tensor<-1xf32>").is_err());
    assert!(CompiledProgram::parse_tensor_type("tensor<badxf32>").is_err());
    assert!(CompiledProgram::parse_tensor_type("tensor<4xunknown>").is_err());
    assert!(CompiledProgram::parse_tensor_type("tensor<unclosed").is_err());
    assert!(CompiledProgram::parse_tensor_type("not_a_tensor").is_err());

    for phase in COMPILATION_PHASE_NAMES {
        let res = CompiledProgram::run_compilation_phase(
            phase,
            b"module @phased { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        );
        assert!(res.is_ok());
        if let Ok(serialized_phase) = res {
            assert!(CompiledProgram::run_compilation_phase(phase, &serialized_phase, b"").is_ok());
        }
        let proto_res = CompiledProgram::run_compilation_phase_proto(
            phase,
            b"module @phased_proto { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        );
        assert!(proto_res.is_ok());
        if let Ok(p_proto) = proto_res {
            assert_eq!(p_proto.producer_phase, phase);
            let enc_partial = crate::proto::ProtoSchemaMessage::encode_proto(&p_proto);
            assert!(CompiledProgram::run_compilation_phase(phase, &enc_partial, b"").is_ok());
        }
    }
    let empty_partial = PjRtPartialProgramProto {
        program: Vec::new(),
        program_format: String::from("mlir"),
        producer_phase: String::from("hlo_verification"),
        consumer_phases: Vec::new(),
        version: String::from("1.0"),
        program_name: String::from("empty"),
    };
    assert!(
        CompiledProgram::run_compilation_phase(
            "hlo_verification",
            &crate::proto::ProtoSchemaMessage::encode_proto(&empty_partial),
            b""
        )
        .is_ok()
    );
    assert!(CompiledProgram::run_compilation_phase("bad_phase", b"return", b"").is_err());
    assert!(CompiledProgram::run_compilation_phase("hlo_verification", b"", b"").is_err());
    assert!(CompiledProgram::run_compilation_phase_proto("bad_phase", b"return", b"").is_err());

    let mosaic_text = r#"module @mosaic_kernel attributes {tpu.compilation_target = "tpu_v5p", tpu.core_type = "tensor_core", mhlo.layout_mode = "{1,0}", mhlo.sharding = "{replicated}", dimension_semantics = ["parallel", "arbitrary"], scratch_vmem_bytes = 4096} {
      func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
        %0 = tpu.matmul %arg0, %arg1 : tensor<2x2xf32>
        return %0 : tensor<2x2xf32>
      }
    }"#;
    let mosaic_meta = CompiledProgram::parse_mosaic_metadata(mosaic_text);
    assert!(mosaic_meta.has_mosaic_ops);
    assert_eq!(mosaic_meta.compilation_target, "tpu_v5p");
    assert_eq!(mosaic_meta.core_type, "tensor_core");
    assert_eq!(mosaic_meta.layout_mode, "{1,0}");
    assert_eq!(mosaic_meta.sharding, "{replicated}");
    assert_eq!(
        mosaic_meta.dimension_semantics,
        vec![String::from("parallel"), String::from("arbitrary")]
    );
    assert_eq!(mosaic_meta.scratch_vmem_bytes, 4096);
    assert_eq!(mosaic_meta.clone(), mosaic_meta);
    assert_ne!(format!("{mosaic_meta:?}"), "");
    let unquoted_meta = CompiledProgram::parse_mosaic_metadata(
        r#"tpu.compilation_target = unquoted tpu.core_type = "unclosed"#,
    );
    assert!(unquoted_meta.has_mosaic_ops);
    for mosaic_op in [
        b"module @m { tpu.matmul }" as &[u8],
        b"module @m { tpu.matmul_push_rhs }",
        b"module @m { tpu.matmul_acc }",
        b"module @m { tpu.matmul_pop }",
        b"module @m { tpu.enqueue_dma }",
        b"module @m { tpu.wait_dma }",
        b"module @m { tpu.dma_copy }",
        b"module @m { tpu.dma_wait }",
        b"module @m { tpu.semaphore_signal }",
        b"module @m { tpu.semaphore_wait }",
        b"module @m { tpu.semaphore_read }",
        b"module @m { tpu.barrier }",
        b"module @m { tpu.vector_load }",
        b"module @m { tpu.vector_store }",
        b"module @m { tpu.load }",
        b"module @m { tpu.store }",
        b"module @m { tpu.iota }",
        b"module @m { tpu.repeat }",
        b"module @m { tpu.rotate }",
        b"module @m { tpu.pack_subelements }",
        b"module @m { tpu.unpack_subelements }",
        b"module @m { tpu.memref_squeeze }",
        b"module @m { tpu.memref_bitcast }",
        b"module @m { tpu.relabel }",
        b"module @m { tpu.bitcast }",
        b"module @m { tpu.roll }",
        b"module @m { tpu.region }",
        b"module @m { collective_permute }",
    ] {
        assert!(CompiledProgram::compile("mlir", mosaic_op, b"").is_ok());
    }

    assert!(CompiledProgram::compile("unknown_fmt", b"code", b"").is_err());
    assert!(CompiledProgram::compile("hlo_with_config", b"return", b"").is_ok());
    assert!(CompiledProgram::compile("mlir", b"", b"").is_err());
    assert!(CompiledProgram::compile("mlir", b"SYNTAX_ERROR", b"").is_err());
    assert!(
        CompiledProgram::compile("mlir", b"return", &[0xff, 0xff, 0xff, 0xff, 0xff, 0x7f]).is_err()
    );

    let ssa_dag = br"module @ssa_dag {
      func.func @main(%arg0: tensor<4xs32>, %arg1: tensor<4xs32>) -> (tensor<4xs32>, tensor<4xs32>) {
        %0 = stablehlo.add %arg0, %arg1 : tensor<4xs32>
        %1 = stablehlo.multiply %0, %arg1 : tensor<4xs32>
        return %0, %1 : tensor<4xs32>, tensor<4xs32>
      }
    }";
    let dag_prog = CompiledProgram::compile("mlir", ssa_dag, b"");
    assert!(dag_prog.is_ok());
    if let Ok(mut dp) = dag_prog {
        assert_eq!(dp.parameter_shapes.len(), 2);
        assert_eq!(dp.output_shapes.len(), 2);
        assert_eq!(dp.instruction_bundles.len(), 2);
        dp.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        dp.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: Vec::new(),
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        dp.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 6,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        dp.run_all_passes();
        assert_eq!(dp.encode_vliw_program().len(), 5);
        let imem = dp.encode_architectural_imem();
        assert_eq!(imem.len(), 5 * 64);
        let decoded_imem = CompiledProgram::decode_architectural_imem(&imem);
        assert_eq!(decoded_imem.len(), 5);
        let roundtrip_imem: Vec<u8> = decoded_imem.iter().flat_map(LloBundle::to_bytes).collect();
        assert_eq!(roundtrip_imem, imem);
    }

    let opts = CompileOptionsProto {
        argument_layouts: vec![],
        parameter_is_tupled_arguments: false,
        executable_build_options: Some(ExecutableBuildOptionsProto {
            device_ordinal: 0,
            result_layout: None,
            num_replicas: 2,
            num_partitions: 4,
            use_spmd_partitioning: true,
            ..ExecutableBuildOptionsProto::default()
        }),
        compile_portable_executable: false,
        env_option_overrides: std::collections::BTreeMap::new(),
        profile_version: 1,
        serialized_multi_slice_config: Vec::new(),
        ..CompileOptionsProto::default()
    };
    let opts_bytes = crate::proto::ProtoSchemaMessage::encode_proto(&opts);

    let sources: [&[u8]; 20] = [
        b"module @m_add { stablehlo.add tensor<4xf32> }",
        b"module @m_bad_tensor { tensor<bad> }",
        b"module @m_s32 { s32_add }",
        b"module @m_mul { mul_f32 }",
        b"module @m_sub { sub_f32 }",
        b"module @m_div { div_f32 }",
        b"module @m_max { max_f32 }",
        b"module @m_min { min_f32 }",
        b"module @m_dot { dot_general }",
        b"module @m_neg { neg_f32 }",
        b"module @m_exp { exp_f32 }",
        b"module @m_tanh { tanh_f32 }",
        b"module @m_red { reduce_sum }",
        b"module @m_all { all_reduce }",
        b"module @m_cc { custom_call }",
        b"module @m_xor { xor_u8 }",
        b"module @ { return }",
        b"HloModule plain_ident
ENTRY main { ROOT r = f32[4] parameter(0) }",
        b"HloModule !
ENTRY main { ROOT r = f32[4] parameter(0) }",
        b"ENTRY main { ROOT r = f32[4] parameter(0) }",
    ];

    for src in sources {
        let prog_res = CompiledProgram::compile("mlir", src, &opts_bytes);
        assert!(prog_res.is_ok());
        if let Ok(prog) = prog_res {
            assert_eq!(prog.num_replicas, 2);
            assert_eq!(prog.num_partitions, 4);
            assert!(prog.generated_code_size().0 >= 256);
            let _ = format!(
                "{:?} {:?} {:?} {:?}",
                prog, prog.instruction_bundles, prog.cost_analysis, prog.memory_stats
            );
            let b_clone = prog.instruction_bundles.clone();
            assert_eq!(prog.instruction_bundles, b_clone);
            for b in &prog.instruction_bundles {
                let word = b.encode_vliw_word();
                assert_eq!(bytemuck::bytes_of(&word).len(), 16);
                assert_ne!(format!("{word:?}"), "");
                let arch_bundle = b.encode_architectural_bundle();
                assert_eq!(arch_bundle.to_bytes().len(), 64);
                assert_ne!(format!("{arch_bundle:?}"), "");
                let disasm = disassemble_llo_bundle(&arch_bundle, b.pc_offset as usize);
                let reassembled = assemble_llo_bundle(&disasm);
                assert!(reassembled.is_ok());
                if let Ok(re_b) = reassembled {
                    assert_eq!(re_b.vector_slot().opcode, arch_bundle.vector_slot().opcode);
                    assert_eq!(re_b.matrix_slot().opcode, arch_bundle.matrix_slot().opcode);
                    assert_eq!(re_b.xunary_slot().opcode, arch_bundle.xunary_slot().opcode);
                    assert_eq!(re_b.dma_slot.dma_opcode, arch_bundle.dma_slot.dma_opcode);
                }
            }
            assert!(assemble_llo_bundle("bad_line").is_err());
            assert!(assemble_llo_bundle("[pc=0 gen=v5 stall=0] { no_s0 }").is_err());
            assert!(
                assemble_llo_bundle(
                    "[pc=0 gen=v5 stall=0] { S0(op=1, $s0 <- $s0, $s0, imm=0) | no_v0 }"
                )
                .is_err()
            );
            assert!(
                assemble_llo_bundle(
                    "[pc=0 gen=v5 stall=0] { S0(op=1, $s0 <- $s0, $s0, imm=0) | V0(NO_COMMA) }"
                )
                .is_err()
            );
            assert!(assemble_llo_bundle("[pc=0 gen=v5 stall=0] { S0(op=1, $s0 <- $s0, $s0, imm=0) | V0(BadOpName, $v0 <- $v0, $v0, $v0) }").is_err());
            let sb_default = VliwScoreboard::default();
            assert_eq!(sb_default, VliwScoreboard::new());
            assert_ne!(format!("{sb_default:?}"), "");
            let mut poly_prog = prog.clone();
            let poly_scheds = poly_prog.compute_polyhedral_tile_schedules();
            assert_ne!(poly_scheds, [] as [PolyhedralTileSchedule; 0]);
            for ps in &poly_scheds {
                assert_eq!(ps.clone(), *ps);
                assert_ne!(format!("{ps:?}"), "");
            }
            poly_prog.output_shapes.clear();
            for ib in &mut poly_prog.instruction_bundles {
                ib.attrs.output_shape = None;
            }
            assert_ne!(
                poly_prog.compute_polyhedral_tile_schedules(),
                [] as [PolyhedralTileSchedule; 0]
            );
            let sh_3d = Shape {
                element_type: ElementType::F32,
                dims: vec![2, 16, 256],
                dynamic_dims: vec![false, false, false],
                layout: crate::types::MemoryLayout::default_tpu_tiled(3),
            };
            let ps_3d =
                PolyhedralTileSchedule::from_shape(&sh_3d, crate::types::TpuGeneration::V6e, 0, 1);
            assert_eq!(ps_3d.batch_tiles, 2);
            let sh_1d = Shape {
                element_type: ElementType::F32,
                dims: vec![128],
                dynamic_dims: vec![false],
                layout: crate::types::MemoryLayout::default_tpu_tiled(1),
            };
            let ps_1d =
                PolyhedralTileSchedule::from_shape(&sh_1d, crate::types::TpuGeneration::V5p, 0, 1);
            assert_eq!(ps_1d.m_tiles, 1);
            let c_clone = prog.cost_analysis;
            let m_clone = prog.memory_stats;
            let p_clone = prog.clone();
            assert_eq!(p_clone.fingerprint, prog.fingerprint);
            assert!(c_clone.optimal_seconds > 0.0);
            assert!(m_clone.generated_code_size_in_bytes >= 256);

            let ser = prog.serialize();
            let deser = CompiledProgram::deserialize(&ser);
            assert!(deser.is_ok());

            let proto = prog.to_executable_proto();
            let proto_bytes = proto.encode();
            let deser_proto = CompiledProgram::deserialize(&proto_bytes);
            assert!(deser_proto.is_ok());

            let tpu_exec_proto = prog.to_tpu_executable_proto();
            let tpu_exec_bytes = crate::proto::ProtoSchemaMessage::encode_proto(&tpu_exec_proto);
            let deser_tpu_exec = CompiledProgram::deserialize(&tpu_exec_bytes);
            assert!(deser_tpu_exec.is_ok());
        }
    }
    let bare_exec = crate::proto::TpuExecutableProto {
        source_uri: String::from("embed://bare_over_eight_bytes"),
        ..crate::proto::TpuExecutableProto::default()
    };
    assert!(CompiledProgram::deserialize(&bare_exec.encode_proto()).is_err());
    let empty_hlo_exec = crate::proto::TpuExecutableProto {
        hlo_module_with_config: Some(HloModuleProtoWithConfig {
            hlo_module: None,
            config: None,
        }),
        source_uri: String::from("embed://empty_hlo_over_eight_bytes"),
        ..crate::proto::TpuExecutableProto::default()
    };
    assert!(CompiledProgram::deserialize(&empty_hlo_exec.encode_proto()).is_err());
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_binary_hlo_module_proto_lowering() {
    let hlo = HloModuleProto {
        name: String::from("binary_hlo_add"),
        entry_computation_name: String::from("main"),
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            name: String::from("main"),
            id: 1,
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    shape: Some(ShapeProto {
                        element_type: 11,
                        dimensions: vec![8],
                        is_dynamic_dimension: vec![false],
                        ..ShapeProto::default()
                    }),
                    id: 1,
                    parameter_number: 0,
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    name: String::from("p1"),
                    opcode: String::from("parameter"),
                    shape: Some(ShapeProto::default()),
                    id: 2,
                    parameter_number: 1,
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    name: String::from("add.3"),
                    opcode: String::from("add"),
                    id: 3,
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        id: 1,
        ..HloModuleProto::default()
    };
    let encoded = crate::proto::ProtoSchemaMessage::encode_proto(&hlo);
    let prog = CompiledProgram::compile("hlo", &encoded, b"");
    assert!(prog.is_ok());
    if let Ok(p) = prog {
        assert_eq!(p.name, "binary_hlo_add");
        assert_eq!(p.opcode, TpuOpCode::AddF32);
        assert_eq!(p.parameter_shapes.len(), 2);
    }

    let with_cfg = HloModuleProtoWithConfig {
        hlo_module: Some(hlo),
        config: None,
    };
    let with_cfg_prog = CompiledProgram::compile(
        "hlo_with_config",
        &crate::proto::ProtoSchemaMessage::encode_proto(&with_cfg),
        b"",
    );
    assert!(with_cfg_prog.is_ok());
    if let Ok(p) = with_cfg_prog {
        assert_eq!(p.name, "binary_hlo_add");
        assert_eq!(p.opcode, TpuOpCode::AddF32);
    }

    for (sub_op_name, parent_op_name) in [
        ("maximum", "reduce"),
        ("minimum", "reduce"),
        ("multiply", "reduce"),
        ("and", "reduce"),
        ("or", "reduce"),
        ("xor", "reduce"),
        ("add", "fusion"),
        ("subtract", "call"),
        ("add", "while"),
        ("negate", "conditional"),
    ] {
        let sub_hlo = HloModuleProto {
            name: String::from("binary_subcomp"),
            entry_computation_name: String::from("main"),
            entry_computation_id: 2,
            computations: vec![
                HloComputationProto {
                    name: String::from("sub"),
                    id: 1,
                    root_id: 3,
                    instructions: vec![
                        HloInstructionProto {
                            name: String::from("sp0"),
                            opcode: String::from("parameter"),
                            id: 1,
                            parameter_number: 0,
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            name: String::from("sp1"),
                            opcode: String::from("parameter"),
                            id: 2,
                            parameter_number: 1,
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            name: String::from("sub_op"),
                            opcode: String::from(sub_op_name),
                            id: 3,
                            operand_ids: vec![1, 2],
                            ..HloInstructionProto::default()
                        },
                    ],
                    ..HloComputationProto::default()
                },
                HloComputationProto {
                    name: String::from("main"),
                    id: 2,
                    root_id: 12,
                    instructions: vec![
                        HloInstructionProto {
                            name: String::from("p0"),
                            opcode: String::from("parameter"),
                            shape: Some(ShapeProto {
                                element_type: 11,
                                dimensions: vec![4],
                                ..ShapeProto::default()
                            }),
                            id: 10,
                            parameter_number: 0,
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            name: String::from("p1"),
                            opcode: String::from("parameter"),
                            shape: Some(ShapeProto {
                                element_type: 11,
                                dimensions: vec![4],
                                ..ShapeProto::default()
                            }),
                            id: 11,
                            parameter_number: 1,
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            name: String::from("root_op"),
                            opcode: String::from(parent_op_name),
                            id: 12,
                            operand_ids: vec![10, 11],
                            called_computation_ids: vec![1, 99],
                            replica_groups: vec![crate::proto::ReplicaGroup {
                                replica_ids: vec![0, 1],
                            }],
                            ..HloInstructionProto::default()
                        },
                    ],
                    ..HloComputationProto::default()
                },
            ],
            id: 1,
            ..HloModuleProto::default()
        };
        let compiled_sub = CompiledProgram::compile(
            "hlo",
            &crate::proto::ProtoSchemaMessage::encode_proto(&sub_hlo),
            b"",
        );
        assert!(compiled_sub.is_ok());
    }

    let mut mlir_bc = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
    mlir_bc.extend_from_slice(b"module @bc_mod { stablehlo.add }");
    let bc_hdr = MlirBytecodeHeader::decode(&mlir_bc);
    assert!(bc_hdr.is_ok());
    if let Ok(hdr) = bc_hdr {
        assert_ne!(format!("{hdr:?}"), "");
        assert_eq!(hdr.clone(), hdr);
        assert_ne!(hdr.to_synthesized_mlir_text(), "");
    }

    // Test encode_mlir_prefix_varint and decode_mlir_prefix_varint across 1-byte, 2-byte, and 9-byte forms
    for v in [0_u64, 1, 42, 127, 128, 1024, 16383, 16384, 0x1234_5678_9ABC] {
        let enc_v = encode_mlir_prefix_varint(v);
        let mut cur: &[u8] = &enc_v;
        assert_eq!(decode_mlir_prefix_varint(&mut cur), Ok(v));
        assert_eq!(cur.len(), 0);
    }
    let mut empty_cur: &[u8] = &[];
    assert!(decode_mlir_prefix_varint(&mut empty_cur).is_err());
    let mut trunc_zero: &[u8] = &[0, 1, 2];
    assert!(decode_mlir_prefix_varint(&mut trunc_zero).is_err());
    let mut trunc_two: &[u8] = &[0x02];
    assert!(decode_mlir_prefix_varint(&mut trunc_two).is_err());

    // Build a structured binary MLIR bytecode container with Sections 0, 1, 2, 3, 4 (aligned), 5, and 6
    let mut structured_bc = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(1)); // version = 1
    structured_bc.extend_from_slice(b"MLIR20.0.0\x00");
    let str_payload =
        b"module\x00@bin_mlir\x00stablehlo.multiply\x00tensor<4xf32>\x00stablehlo\x00";
    structured_bc.push(0); // section_id = 0 (kString), unaligned
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(str_payload.len() as u64));
    structured_bc.extend_from_slice(str_payload);
    // Section 1 (kDialect): index 4 ("stablehlo") and out-of-bounds index 99
    let mut dial_payload = Vec::new();
    dial_payload.extend_from_slice(&encode_mlir_prefix_varint(4));
    dial_payload.extend_from_slice(&encode_mlir_prefix_varint(99));
    structured_bc.push(1);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(dial_payload.len() as u64));
    structured_bc.extend_from_slice(&dial_payload);
    // Section 2 (kAttrType)
    let attr_payload = b"tensor<4xf32>\x00";
    structured_bc.push(2);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(attr_payload.len() as u64));
    structured_bc.extend_from_slice(attr_payload);
    // Section 3 (kAttrTypeOffset)
    let off_payload = encode_mlir_prefix_varint(14);
    structured_bc.push(3);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(off_payload.len() as u64));
    structured_bc.extend_from_slice(&off_payload);
    // Section 4 (kIR), aligned bit set (0x80)
    let ir_payload = encode_mlir_prefix_varint(7);
    structured_bc.push(0x84);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(ir_payload.len() as u64));
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(4)); // alignment = 4
    structured_bc.extend_from_slice(&ir_payload);
    // Section 5 (kResource)
    structured_bc.push(5);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(4));
    structured_bc.extend_from_slice(&[1, 2, 3, 4]);
    // Section 6 (kResourceOffset)
    let res_off_payload = encode_mlir_prefix_varint(4);
    structured_bc.push(6);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(res_off_payload.len() as u64));
    structured_bc.extend_from_slice(&res_off_payload);
    // Section 7 (kProperties)
    let prop_payload = encode_mlir_prefix_varint(42);
    structured_bc.push(7);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(prop_payload.len() as u64));
    structured_bc.extend_from_slice(&prop_payload);
    // Section 8 (kProperties)
    structured_bc.push(8);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(1));
    structured_bc.push(0xFF);
    // Section 9 (unknown future section)
    structured_bc.push(9);
    structured_bc.extend_from_slice(&encode_mlir_prefix_varint(1));
    structured_bc.push(0xAA);

    let parsed_struct_bc = MlirBytecodeHeader::decode(&structured_bc);
    assert!(parsed_struct_bc.is_ok());
    if let Ok(s_hdr) = parsed_struct_bc {
        assert_eq!(s_hdr.sections.len(), 10);
        assert_eq!(s_hdr.dialects.len(), 2);
        assert_eq!(s_hdr.attr_type_entries, vec![String::from("tensor<4xf32>")]);
        assert_eq!(s_hdr.attr_type_offsets, vec![14]);
        assert_eq!(s_hdr.ir_op_records, vec![7]);
        assert_eq!(s_hdr.resources.len(), 1);
        assert_eq!(s_hdr.resource_offsets, vec![4]);
        assert_eq!(s_hdr.properties, vec![42, 127]);
        if let Some(sec0) = s_hdr.sections.first() {
            assert_eq!(sec0.clone(), *sec0);
            assert_ne!(format!("{sec0:?}"), "");
        }
        assert!(
            s_hdr
                .to_synthesized_mlir_text()
                .contains("stablehlo.multiply")
        );
        let op_nodes = s_hdr.decode_ir_operations();
        assert_eq!(op_nodes.len(), 1);
        assert_eq!(op_nodes.first().map(|n| n.name_index), Some(7));
        assert_eq!(op_nodes.first().cloned(), op_nodes.first().cloned());
        assert_ne!(format!("{:?}", op_nodes.first()), "");
        let reencoded = s_hdr.encode();
        assert!(MlirBytecodeHeader::decode(&reencoded).is_ok());
    }
    assert_eq!(
        MlirBytecodeHeader::legalize_vhlo_symbol("vhlo"),
        "stablehlo"
    );
    assert_eq!(
        MlirBytecodeHeader::legalize_vhlo_symbol("vhlo.add_v1"),
        "stablehlo.add"
    );
    assert_eq!(
        MlirBytecodeHeader::legalize_vhlo_symbol("vhlo.reduce_variadic"),
        "stablehlo.reduce_variadic"
    );
    assert_eq!(
        MlirBytecodeHeader::legalize_vhlo_symbol("vhlo.custom"),
        "stablehlo.custom"
    );
    let mut bc_enc = MlirBytecodeEncoder::new("MLIR20.0.0");
    let s_idx0 = bc_enc.intern_string("vhlo.add_v1");
    let s_idx0_dup = bc_enc.intern_string("vhlo.add_v1");
    assert_eq!(s_idx0, s_idx0_dup);
    let _ = bc_enc.intern_string("vhlo");
    bc_enc.dialects.push(String::from("vhlo"));
    bc_enc.attr_types.push(String::from("tensor<4xf32>"));
    let dict_attr_idx = bc_enc.intern_attr_type(r#"{call_target_name = "k"}"#);
    let float_attr_idx = bc_enc.intern_attr_type("2.5");
    let _ = (dict_attr_idx, float_attr_idx);
    bc_enc.properties.push(1);
    bc_enc.operations.push(MlirBytecodeOpNode {
        name_index: s_idx0,
        encoding_mask: 0x80 | 0x01 | 0x08 | 0x10 | 0x40,
        attr_dict_index: Some(0),
        operands: vec![0, 1],
        result_type_indices: vec![0],
        successors: vec![1],
        num_regions: 2,
        properties_index: Some(0),
        inline_regions: vec![vec![MlirBytecodeOpNode {
            name_index: s_idx0,
            encoding_mask: 0x80,
            attr_dict_index: None,
            operands: vec![0],
            result_type_indices: vec![0],
            successors: Vec::new(),
            num_regions: 0,
            properties_index: None,
            inline_regions: Vec::new(),
            region_block_arg_types: Vec::new(),
        }]],
        region_block_arg_types: vec![vec![0]],
    });
    bc_enc.operations.push(MlirBytecodeOpNode {
        name_index: s_idx0,
        encoding_mask: 0x80 | 0x01,
        attr_dict_index: Some(1),
        operands: vec![0],
        result_type_indices: vec![0],
        successors: Vec::new(),
        num_regions: 0,
        properties_index: None,
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    });
    bc_enc.operations.push(MlirBytecodeOpNode {
        name_index: s_idx0,
        encoding_mask: 0x15,
        attr_dict_index: None,
        operands: vec![0],
        result_type_indices: vec![0],
        successors: Vec::new(),
        num_regions: 1,
        properties_index: None,
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    });
    assert_eq!(bc_enc.clone(), bc_enc);
    assert_ne!(format!("{bc_enc:?}"), "");
    let enc_bc_bytes = bc_enc.encode_to_bytes();
    let dec_bc = MlirBytecodeHeader::decode(&enc_bc_bytes);
    assert!(dec_bc.is_ok());
    if let Ok(dh) = dec_bc {
        assert!(dh.to_synthesized_mlir_text().contains("stablehlo.add"));
        let ops = dh.decode_ir_operations();
        assert_ne!(ops.len(), 0);
        assert_eq!(
            dh.resolve_string_at_offset(0),
            Some(String::from("stablehlo.add"))
        );
        assert_eq!(dh.resolve_string_at_offset(11), None);
        assert_eq!(dh.resolve_string_at_offset(9999), None);
        let dial_ops = dh.decode_dialect_op_names();
        assert_eq!(dial_ops.len(), 2);
        let ast_from_bc = dh.to_ast_module();
        assert_eq!(ast_from_bc.functions.len(), 1);
        let mut empty_dh = dh;
        empty_dh.sections.clear();
        empty_dh.attr_type_entries.clear();
        empty_dh.dialects.clear();
        empty_dh.string_table = vec![String::from("add"), String::from("@custom_bc_mod")];
        assert_eq!(
            empty_dh.resolve_string_at_offset(0),
            Some(String::from("add"))
        );
        let _ = empty_dh.decode_dialect_op_names();
        let ast_custom = empty_dh.to_ast_module();
        assert_eq!(ast_custom.name, Some(String::from("custom_bc_mod")));
    }
    let compiled_struct_bc = CompiledProgram::compile("mlir", &structured_bc, b"");
    assert!(compiled_struct_bc.is_ok());
    if let Ok(p) = compiled_struct_bc {
        assert_eq!(p.name, "bin_mlir");
        assert_eq!(p.opcode, TpuOpCode::MulF32);
    }

    // Test truncated section length varint and truncated section payload in MlirBytecodeHeader::decode
    let mut trunc_sec_len = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
    trunc_sec_len.extend_from_slice(b"\x03MLIR\x00\x00\x02");
    assert!(MlirBytecodeHeader::decode(&trunc_sec_len).is_ok());
    let mut trunc_sec_data = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
    trunc_sec_data.extend_from_slice(b"\x03MLIR\x00\x00");
    trunc_sec_data.extend_from_slice(&encode_mlir_prefix_varint(50));
    trunc_sec_data.push(1);
    assert!(MlirBytecodeHeader::decode(&trunc_sec_data).is_ok());

    let mut mlir_bc_nul = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
    mlir_bc_nul.extend_from_slice(b"\x03MLIR20.0.0\x00");
    assert!(MlirBytecodeHeader::decode(&mlir_bc_nul).is_ok());
    assert!(MlirBytecodeHeader::decode(MLIR_BYTECODE_MAGIC).is_ok());
    assert!(MlirBytecodeHeader::decode(b"not_mlir").is_err());
    let bc_prog = CompiledProgram::compile("mlir", &mlir_bc, b"");
    assert!(bc_prog.is_ok());
    if let Ok(p) = bc_prog {
        assert_eq!(p.name, "bc_mod");
        assert_eq!(p.opcode, TpuOpCode::AddF32);
    }
    assert!(CompiledProgram::compile("mlir", b"-5", b"").is_ok());
    assert!(CompiledProgram::compile("mlir", b"%v.1", b"").is_ok());
    assert!(CompiledProgram::compile("mlir", b"1_0", b"").is_ok());

    // Also test HloModuleProto without explicit parameter instructions (binary, unary, and parameter-only fallback)
    for op_str in ["mul_f32", "neg_f32", "parameter"] {
        let hlo_no_params = HloModuleProto {
            name: String::from("no_params"),
            entry_computation_name: String::from("main"),
            entry_computation_id: 1,
            computations: vec![HloComputationProto {
                name: String::from("main"),
                id: 1,
                root_id: 1,
                instructions: vec![HloInstructionProto {
                    name: String::from("op.1"),
                    opcode: String::from(op_str),
                    id: 1,
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            }],
            id: 1,
            ..HloModuleProto::default()
        };
        let enc2 = crate::proto::ProtoSchemaMessage::encode_proto(&hlo_no_params);
        assert!(CompiledProgram::compile("hlo", &enc2, b"").is_ok());
    }

    let bad_et_hlo = HloModuleProto {
        name: String::from("bad_et"),
        entry_computation_name: String::from("main"),
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            name: String::from("main"),
            id: 1,
            root_id: 1,
            instructions: vec![HloInstructionProto {
                name: String::from("p0"),
                opcode: String::from("parameter"),
                shape: Some(ShapeProto {
                    element_type: 99,
                    dimensions: vec![4],
                    ..ShapeProto::default()
                }),
                id: 1,
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        id: 1,
        ..HloModuleProto::default()
    };
    assert!(
        CompiledProgram::compile(
            "hlo",
            &crate::proto::ProtoSchemaMessage::encode_proto(&bad_et_hlo),
            b""
        )
        .is_err()
    );

    // Test TpuSerializedExecutableProto with empty hlo_module_bytes, bad opcode, and SYNTAX_ERROR
    let empty_proto = TpuSerializedExecutableProto {
        name: String::from("long_enough_name"),
        fingerprint: String::new(),
        num_replicas: 1,
        num_partitions: 1,
        instruction_opcodes: vec![],
        output_shapes: vec![],
        compile_options_bytes: vec![],
        hlo_module_bytes: vec![],
    };
    assert!(CompiledProgram::deserialize(&empty_proto.encode()).is_err());

    let bad_op_proto = TpuSerializedExecutableProto {
        name: String::from("long_enough_name"),
        fingerprint: String::new(),
        num_replicas: 1,
        num_partitions: 1,
        instruction_opcodes: vec![250],
        output_shapes: vec![],
        compile_options_bytes: vec![],
        hlo_module_bytes: b"return".to_vec(),
    };
    assert!(CompiledProgram::deserialize(&bad_op_proto.encode()).is_err());

    let bad_src_proto = TpuSerializedExecutableProto {
        name: String::from("long_enough_name"),
        fingerprint: String::new(),
        num_replicas: 1,
        num_partitions: 1,
        instruction_opcodes: vec![0],
        output_shapes: vec![],
        compile_options_bytes: vec![],
        hlo_module_bytes: b"SYNTAX_ERROR".to_vec(),
    };
    assert!(CompiledProgram::deserialize(&bad_src_proto.encode()).is_err());

    if let Ok(prog_ffi) = CompiledProgram::compile("mlir", b"stablehlo.add", b"") {
        let host_offload = prog_ffi.build_host_offloading_executable_proto();
        assert_eq!(host_offload.executable_type, 1);
        let (ffi_st, ffi_attrs) = prog_ffi.build_ffi_state_and_attributes();
        assert!(ffi_st.type_name.contains("xla.ffi.state"));
        assert!(ffi_attrs.attrs.contains_key("module_name"));
    }
}
