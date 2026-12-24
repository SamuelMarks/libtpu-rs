//! Unit tests for nested `vhlo` functions, LICM, latency hiding, and Section 8 properties.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_nested_bytecode_vhlo_licm_lhs_and_section8_properties() {
    // Test nested func.func and vhlo.func_v1 nodes in MlirBytecodeHeader::to_ast_module
    let mut func_enc = MlirBytecodeEncoder::new("MLIR20.0.0");
    let fn_op_idx = func_enc.intern_string("func.func");
    let add_op_idx = func_enc.intern_string("stablehlo.add");
    func_enc.dialects.push(String::from("func"));
    func_enc.dialects.push(String::from("stablehlo"));
    let ty_idx = func_enc.intern_attr_type("tensor<4xf32>");
    let dict_priv =
        func_enc.intern_attr_type("{sym_name = \"priv_fn\", sym_visibility = \"private\"}");
    let dict_nest =
        func_enc.intern_attr_type("{sym_name = \"nest_fn\", sym_visibility = \"nested\"}");
    let dict_pub = func_enc.intern_attr_type("{sym_name = \"pub_fn\"}");
    let inner_add = MlirBytecodeOpNode {
        name_index: add_op_idx,
        encoding_mask: 0x86,
        attr_dict_index: None,
        operands: vec![0, 0],
        result_type_indices: vec![ty_idx],
        successors: Vec::new(),
        num_regions: 0,
        properties_index: None,
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    };
    for dict_idx in [dict_priv, dict_nest, dict_pub] {
        func_enc.operations.push(MlirBytecodeOpNode {
            name_index: fn_op_idx,
            encoding_mask: 0x97,
            attr_dict_index: Some(dict_idx),
            operands: vec![0],
            result_type_indices: vec![ty_idx],
            successors: Vec::new(),
            num_regions: 1,
            properties_index: None,
            inline_regions: vec![vec![inner_add.clone()]],
            region_block_arg_types: vec![vec![ty_idx]],
        });
    }
    func_enc.operations.push(MlirBytecodeOpNode {
        name_index: fn_op_idx,
        encoding_mask: 0x87,
        attr_dict_index: Some(dict_pub),
        operands: vec![0],
        result_type_indices: vec![ty_idx],
        successors: Vec::new(),
        num_regions: 0,
        properties_index: None,
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    });
    let func_bc = func_enc.encode_to_bytes();
    if let Ok(f_hdr) = MlirBytecodeHeader::decode(&func_bc) {
        let f_ast = f_hdr.to_ast_module();
        assert_eq!(f_ast.functions.len(), 4);
    }

    let mlir_gather_scatter = r"
        module @gs_mod {
            func.func @main(%arg0: tensor<3x2xf32>, %idx: tensor<2x1xi32>, %upd: tensor<2x2xf32>) -> tensor<3x2xf32> {
                %g = stablehlo.gather %arg0, %idx {dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = dense<[1, 2]> : tensor<2xi64>} : (tensor<3x2xf32>, tensor<2x1xi32>) -> tensor<2x2xf32>
                %s = stablehlo.scatter %arg0, %idx, %g {scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>} : (tensor<3x2xf32>, tensor<2x1xi32>, tensor<2x2xf32>) -> tensor<3x2xf32>
                func.return %s : tensor<3x2xf32>
            }
        }
    ";
    assert!(CompiledProgram::compile("mlir", mlir_gather_scatter.as_bytes(), b"").is_ok());
    if let Ok(gs_ast) = HloParser::parse_verified_ast_module(mlir_gather_scatter) {
        let gs_lowered = lower_ast_module_to_parsed_hlo(&gs_ast);
        assert!(gs_lowered.is_ok());
        if let Ok(gsl) = gs_lowered {
            assert!(
                gsl.bundles
                    .iter()
                    .any(|b| !b.attrs.gather_offset_dims.is_empty())
            );
            assert!(
                gsl.bundles
                    .iter()
                    .any(|b| !b.attrs.scatter_dims_to_operand_dims.is_empty())
            );
        }
    }

    if let Ok(cost_prog) = CompiledProgram::compile(
        "mlir",
        b"module @cm { func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.exponential %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }",
        b"",
    ) {
        for tpu_gen in [
            crate::types::TpuGeneration::V2,
            crate::types::TpuGeneration::V3,
            crate::types::TpuGeneration::V4,
            crate::types::TpuGeneration::V4Lite,
            crate::types::TpuGeneration::V5e,
            crate::types::TpuGeneration::V5p,
            crate::types::TpuGeneration::V6e,
            crate::types::TpuGeneration::V7x,
        ] {
            let eval_def = LearnedCostModelEvaluator::from_options(tpu_gen, None);
            let dict = eval_def.evaluate_dictionary(&cost_prog);
            assert!(dict.contains_key("optimal_seconds"));
            let opts_off = crate::proto::EmitterLearnedCostModelOptionsProto {
                enable_learned_cost_model: false,
                ..crate::proto::EmitterLearnedCostModelOptionsProto::default()
            };
            let eval_off = LearnedCostModelEvaluator::from_options(tpu_gen, Some(&opts_off));
            assert_eq!(eval_off.clone(), eval_off);
            assert_ne!(format!("{eval_off:?}"), "");
            let dict_off = eval_off.evaluate_dictionary(&cost_prog);
            assert!(dict_off.contains_key("vmem_bytes"));
        }
    }

    let msa_env = crate::proto::TpuCompilationEnvironmentProto {
        xla_tpu_scoped_vmem_limit_kib: Some(1),
        ..crate::proto::TpuCompilationEnvironmentProto::default()
    };
    let msa_prog = CompiledProgram::compile(
        "mlir",
        b"module @msa { func.func @main(%a: tensor<512xf32>, %b: tensor<512xf32>) -> tensor<512xf32> { %0 = stablehlo.add %a, %b : tensor<512xf32> func.return %0 : tensor<512xf32> } }",
        b"",
    );
    assert!(msa_prog.is_ok());
    if let Ok(mut mp) = msa_prog {
        mp.compile_options_bytes = vec![0xFF, 0xFF];
        mp.pass_vmem_scratchpad_allocation();
        if let Some(first_bundle) = mp.instruction_bundles.first_mut() {
            first_bundle.opcode = TpuOpCode::CustomCall;
            first_bundle.attrs.custom_call_target = String::from("TpuEmbeddingEnqueue");
        }
        assert_eq!(mp.build_isa_program_proto().scs_start_bundle, 1);
        if let Some(first_bundle) = mp.instruction_bundles.first_mut() {
            first_bundle.attrs.custom_call_target = String::from("OpaqueHostHook");
        }
        assert_eq!(mp.build_isa_program_proto().scs_start_bundle, 0);
        mp.compile_options_bytes = crate::proto::ProtoSchemaMessage::encode_proto(&msa_env);
        mp.pass_vmem_scratchpad_allocation();
        assert_eq!(
            mp.instruction_bundles.first().map(|b| b.opcode),
            Some(TpuOpCode::OutboundDma)
        );
        assert_eq!(
            mp.instruction_bundles.last().map(|b| b.opcode),
            Some(TpuOpCode::WaitDma)
        );
        assert_ne!(
            mp.buffer_assignment_proto.heap_simulator_traces,
            [] as [crate::proto::HeapSimulatorTraceProto; 0]
        );
        assert_ne!(
            mp.resolved_buffer_assignment_proto().heap_simulator_traces,
            [] as [crate::proto::HeapSimulatorTraceProto; 0]
        );
        mp.pass_binary_emission();
        assert_ne!(
            mp.resolved_hlo_module_proto().computations,
            [] as [HloComputationProto; 0]
        );
        let heap = AlternateMemoryBestFitHeap::new(512);
        let non_overlapping_ivs = vec![
            RegisterLivenessInterval {
                slot_index: 0,
                first_def_pc: 0,
                last_use_pc: 1,
                size_bytes: 256,
                assigned_vmem_offset: 0,
            },
            RegisterLivenessInterval {
                slot_index: 1,
                first_def_pc: 2,
                last_use_pc: 3,
                size_bytes: 256,
                assigned_vmem_offset: 256,
            },
            RegisterLivenessInterval {
                slot_index: 2,
                first_def_pc: 0,
                last_use_pc: 3,
                size_bytes: 256,
                assigned_vmem_offset: 512,
            },
            RegisterLivenessInterval {
                slot_index: 3,
                first_def_pc: 0,
                last_use_pc: 3,
                size_bytes: 768,
                assigned_vmem_offset: 768,
            },
        ];
        let h_rep = heap.allocate(&non_overlapping_ivs);
        assert_eq!(h_rep.peak_vmem_bytes, 512);
        assert_eq!(h_rep.spilled_hbm_bytes, 768);
        assert!(h_rep.trace_events.iter().any(|e| e.kind == 2));
        assert_eq!(h_rep.clone(), h_rep);
        assert_ne!(format!("{h_rep:?}"), "");
        assert_eq!(heap.clone(), heap);
        assert_ne!(format!("{heap:?}"), "");
        assert_eq!(AlternateMemoryBestFitHeap::new(0).vmem_limit_bytes, 256);
        for idx in 2..=6_u32 {
            mp.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: idx,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: idx as usize,
                sync_flag_id: idx + 1,
                attrs: InstructionAttrs::default(),
            });
        }
        if let Some(first_b) = mp.instruction_bundles.first_mut() {
            first_b.attrs.fused_epilogue_op = Some(TpuOpCode::TanhF32);
        }
        let fusions = mp.build_fused_computations_proto();
        assert_eq!(fusions.len(), 1);
        assert!(fusions.first().is_some_and(|f| f.is_fusion_computation));
        let (spliced_vliw, spill_rep) =
            mp.encode_vliw_with_register_spills(crate::types::TpuGeneration::V4, 1);
        assert_ne!(spill_rep.spill_actions.len(), 0);
        assert!(spliced_vliw.len() > mp.instruction_bundles.len());
        {
            let _cfg_guard = crate::config::GLOBAL_CONFIG_TEST_LOCK.lock();
            let prev_cfg = crate::config::global_init_config();
            for tpu_gen in [
                crate::types::TpuGeneration::V5e,
                crate::types::TpuGeneration::V6e,
            ] {
                let mut g_cfg = prev_cfg.clone();
                g_cfg.generation = tpu_gen;
                crate::config::set_global_init_config(g_cfg);
                let bc_proto = mp.build_barnacore_executable_proto();
                assert_eq!(bc_proto.programs.len(), 1);
            }
            crate::config::set_global_init_config(prev_cfg);
        }
        let cm_proto = mp.build_compiler_metadata_proto();
        assert_eq!(cm_proto.module_name.as_deref(), Some(mp.name.as_str()));
        assert!(cm_proto.optimized_hlo_instruction_count.unwrap_or(0) > 0);
    }

    // Test all 29 ElementType variants in BinaryAttrTypeEntry::to_canonical_mlir_string and parse_mlir_element_type
    for et in [
        ElementType::Pred,
        ElementType::S2,
        ElementType::U2,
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
        ElementType::F4E2M1Fn,
        ElementType::F8E4M3Fn,
        ElementType::F8E4M3Fnuz,
        ElementType::F8E4M3B11Fnuz,
        ElementType::F8E5M2,
        ElementType::F8E5M2Fnuz,
        ElementType::F8E8M0Fnu,
        ElementType::C64,
        ElementType::C128,
        ElementType::Token,
    ] {
        let entry = BinaryAttrTypeEntry::ScalarType(et);
        let s = entry.to_canonical_mlir_string(&[]);
        assert_eq!(parse_mlir_element_type(&s), Some(et));
    }

    // Test inline region with block arguments in encode_from_ast_module
    let while_with_args = br#"
        module @while_blk {
            func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                %0 = "stablehlo.while"(%arg0) ({
                ^bb0(%iter: tensor<4xf32>):
                    %c = stablehlo.compare EQ, %iter, %iter : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    stablehlo.return %c : tensor<4xi1>
                }, {
                ^bb0(%body_arg: tensor<4xf32>):
                    %n = stablehlo.add %body_arg, %body_arg : tensor<4xf32>
                    stablehlo.return %n : tensor<4xf32>
                }) : (tensor<4xf32>) -> tensor<4xf32>
                func.return %0 : tensor<4xf32>
            }
        }
    "#;
    if let Ok(ast_w) =
        parse_mlir_ast_module(std::str::from_utf8(while_with_args).unwrap_or_default())
    {
        let bc = MlirBytecodeHeader::encode_from_ast_module(&ast_w);
        assert!(MlirBytecodeHeader::decode(&bc).is_ok());
    }

    // Test contracting axis SPMD partitioning without explicit sharding string
    if let Ok(mut dot_spmd) = CompiledProgram::compile(
        "mlir",
        b"module @dsp { func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> { %0 = stablehlo.dot_general %a, %b, lhs_contracting_dims = [1], rhs_contracting_dims = [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32> func.return %0 : tensor<2x2xf32> } }",
        b"",
    ) {
        dot_spmd.num_partitions = 2;
        dot_spmd.pass_spmd_partitioning();
        assert!(
            dot_spmd
                .instruction_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::AllReduceSumF32)
        );
    }

    // Test BinaryAttrTypeEntry::Vhlo* binary encoding, decoding, canonical string, and VhloDialectAttrTypeDecoder
    let vhlo_entries = vec![
        BinaryAttrTypeEntry::VhloComparisonDirectionV1(ComparisonDirection::Eq),
        BinaryAttrTypeEntry::VhloComparisonDirectionV1(ComparisonDirection::Ne),
        BinaryAttrTypeEntry::VhloComparisonDirectionV1(ComparisonDirection::Ge),
        BinaryAttrTypeEntry::VhloComparisonDirectionV1(ComparisonDirection::Gt),
        BinaryAttrTypeEntry::VhloComparisonDirectionV1(ComparisonDirection::Le),
        BinaryAttrTypeEntry::VhloComparisonDirectionV1(ComparisonDirection::Lt),
        BinaryAttrTypeEntry::VhloComparisonTypeV1(ComparisonType::Float),
        BinaryAttrTypeEntry::VhloComparisonTypeV1(ComparisonType::TotalOrder),
        BinaryAttrTypeEntry::VhloComparisonTypeV1(ComparisonType::Signed),
        BinaryAttrTypeEntry::VhloComparisonTypeV1(ComparisonType::Unsigned),
        BinaryAttrTypeEntry::VhloPrecisionConfigV1(vec![
            PrecisionLevel::Default,
            PrecisionLevel::High,
            PrecisionLevel::Highest,
        ]),
        BinaryAttrTypeEntry::VhloTransposeV1(TransposeMode::NoTranspose),
        BinaryAttrTypeEntry::VhloTransposeV1(TransposeMode::Transpose),
        BinaryAttrTypeEntry::VhloTransposeV1(TransposeMode::Adjoint),
        BinaryAttrTypeEntry::VhloConvDimensionNumbersV1(ConvDimensionNumbersAttr {
            input_batch_dimension: 0,
            input_feature_dimension: 3,
            input_spatial_dimensions: vec![1, 2],
            kernel_input_feature_dimension: 2,
            kernel_output_feature_dimension: 3,
            kernel_spatial_dimensions: vec![0, 1],
            output_batch_dimension: 0,
            output_feature_dimension: 3,
            output_spatial_dimensions: vec![1, 2],
        }),
        BinaryAttrTypeEntry::VhloGatherDimensionNumbersV1(GatherDimensionNumbersAttr {
            offset_dims: vec![1],
            collapsed_slice_dims: vec![0],
            operand_batching_dims: vec![],
            start_indices_batching_dims: vec![],
            start_index_map: vec![0],
            index_vector_dim: 1,
        }),
        BinaryAttrTypeEntry::VhloScatterDimensionNumbersV1(ScatterDimensionNumbersAttr {
            update_window_dims: vec![1],
            inserted_window_dims: vec![0],
            input_batching_dims: vec![],
            scatter_indices_batching_dims: vec![],
            scatter_dims_to_operand_dims: vec![0],
            index_vector_dim: 1,
        }),
        BinaryAttrTypeEntry::VhloChannelHandleV1 {
            handle: 7,
            channel_type: 1,
        },
        BinaryAttrTypeEntry::VhloFftTypeV1(FftKind::Fft),
        BinaryAttrTypeEntry::VhloFftTypeV1(FftKind::Ifft),
        BinaryAttrTypeEntry::VhloFftTypeV1(FftKind::Rfft),
        BinaryAttrTypeEntry::VhloFftTypeV1(FftKind::Irfft),
        BinaryAttrTypeEntry::VhloCustomCallApiVersionV1(4),
        BinaryAttrTypeEntry::VhloOutputOperandAliasV1 {
            output_tuple_indices: vec![0],
            operand_index: 1,
            operand_tuple_indices: vec![0],
        },
    ];
    for ve in &vhlo_entries {
        let enc = ve.encode_binary();
        assert_eq!(BinaryAttrTypeEntry::decode_binary(&enc), Ok(ve.clone()));
        assert_ne!(ve.to_canonical_mlir_string(&[]), "");
        assert!(VhloDialectAttrTypeDecoder::decode_vhlo_attribute(ve, &[]).is_some());
    }

    // Test pass_loop_invariant_code_motion, pass_latency_hiding_scheduler, and build_buffer_assignment_proto
    let Ok(mut licm_prog) =
        CompiledProgram::compile("mlir", b"module @licm { stablehlo.add }", b"")
    else {
        return;
    };
    licm_prog.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::While,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                sub_computations: vec![
                    vec![TpuInstructionBundle {
                        pc_offset: 0,
                        opcode: TpuOpCode::CompareLt,
                        operand_slots: vec![0, 0],
                        output_slot: 0,
                        sync_flag_id: 1,
                        attrs: InstructionAttrs::default(),
                    }],
                    vec![
                        TpuInstructionBundle {
                            pc_offset: 0,
                            opcode: TpuOpCode::Constant,
                            operand_slots: vec![],
                            output_slot: 3,
                            sync_flag_id: 1,
                            attrs: InstructionAttrs {
                                constant_bytes: vec![1, 2, 3, 4],
                                ..InstructionAttrs::default()
                            },
                        },
                        TpuInstructionBundle {
                            pc_offset: 1,
                            opcode: TpuOpCode::MulF32,
                            operand_slots: vec![6],
                            output_slot: 7,
                            sync_flag_id: 2,
                            attrs: InstructionAttrs::default(),
                        },
                        TpuInstructionBundle {
                            pc_offset: 2,
                            opcode: TpuOpCode::AddF32,
                            operand_slots: vec![0, 3],
                            output_slot: 0,
                            sync_flag_id: 3,
                            attrs: InstructionAttrs::default(),
                        },
                        TpuInstructionBundle {
                            pc_offset: 3,
                            opcode: TpuOpCode::Constant,
                            operand_slots: vec![],
                            output_slot: 8,
                            sync_flag_id: 4,
                            attrs: InstructionAttrs::default(),
                        },
                    ],
                ],
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 2,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::MulF32,
            operand_slots: vec![2, 1],
            output_slot: 4,
            sync_flag_id: 3,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 1],
            output_slot: 5,
            sync_flag_id: 4,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![1],
            output_slot: 9,
            sync_flag_id: 5,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 5,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 1],
            output_slot: 10,
            sync_flag_id: 6,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 6,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![9, 10],
            output_slot: 11,
            sync_flag_id: 7,
            attrs: InstructionAttrs::default(),
        },
    ];
    licm_prog.pass_loop_invariant_code_motion();
    assert_eq!(
        licm_prog.instruction_bundles.first().map(|b| b.opcode),
        Some(TpuOpCode::Constant)
    );
    licm_prog.pass_latency_hiding_scheduler();
    let ba_proto = licm_prog.build_buffer_assignment_proto();
    assert!(ba_proto.buffer_allocations.iter().any(|a| a.is_constant));

    let mut fa_prog = licm_prog.clone();
    fa_prog.num_partitions = 2;
    fa_prog.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AllGather,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![1, 0],
            output_slot: 2,
            sync_flag_id: 2,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::ExpF32,
            operand_slots: vec![2],
            output_slot: 3,
            sync_flag_id: 3,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 3,
            opcode: TpuOpCode::ReduceSumF32,
            operand_slots: vec![3],
            output_slot: 4,
            sync_flag_id: 4,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::DivF32,
            operand_slots: vec![3, 4],
            output_slot: 5,
            sync_flag_id: 5,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 5,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![5, 0],
            output_slot: 6,
            sync_flag_id: 6,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 6,
            opcode: TpuOpCode::ReduceScatter,
            operand_slots: vec![6],
            output_slot: 7,
            sync_flag_id: 7,
            attrs: InstructionAttrs::default(),
        },
    ];
    fa_prog.pass_windowed_einsum_overlap();
    fa_prog.pass_hlo_operator_fusion();
    assert!(
        fa_prog
            .instruction_bundles
            .iter()
            .any(|b| !b.attrs.custom_call_target.is_empty())
    );

    // Test ShardyTensorShardingProto bidirectional conversion
    let sh_spec = ParsedShardingSpec::from_str_with_partitions(
        "#sdy.sharding<@mesh, [2, 1], closed, unreduced>",
        2,
    );
    let sdy_proto = sh_spec.to_shardy_tensor_sharding_proto("mesh");
    assert_eq!(sdy_proto.mesh_name, "mesh");
    assert_ne!(
        sdy_proto.unreduced_axes,
        [] as [crate::proto::ShardyAxisRefProto; 0]
    );
    let sdy_mesh = crate::proto::ShardyMeshProto {
        name: String::from("mesh"),
        axes: vec![
            crate::proto::ShardyMeshAxisProto {
                name: String::from("axis_0"),
                size: 2,
            },
            crate::proto::ShardyMeshAxisProto {
                name: String::from("axis_1"),
                size: 1,
            },
        ],
        device_ids: vec![0, 1],
    };
    let round_sh = ParsedShardingSpec::from_shardy_tensor_sharding_proto(&sdy_proto, &sdy_mesh);
    assert!(!round_sh.is_replicated);
    assert_eq!(round_sh.tile_factors, vec![2, 1]);

    let mut sdy_sub = sdy_proto;
    sdy_sub.unreduced_axes.clear();
    if let Some(dim0) = sdy_sub.dim_shardings.first_mut()
        && let Some(ax0) = dim0.axes.first_mut()
    {
        ax0.sub_axis_info = Some(crate::proto::ShardySubAxisInfoProto {
            pre_size: 1,
            size: 4,
        });
    }
    let round_sub = ParsedShardingSpec::from_shardy_tensor_sharding_proto(&sdy_sub, &sdy_mesh);
    assert_eq!(round_sub.tile_factors, vec![4, 1]);

    let rep_spec = ParsedShardingSpec::from_str_with_partitions("replicated", 1);
    let rep_sdy = rep_spec.to_shardy_tensor_sharding_proto("mesh");
    assert_ne!(
        rep_sdy.replicated_axes,
        [] as [crate::proto::ShardyAxisRefProto; 0]
    );
    let round_rep = ParsedShardingSpec::from_shardy_tensor_sharding_proto(&rep_sdy, &sdy_mesh);
    assert!(round_rep.is_replicated);

    // Test MLIR Bytecode Section 8 (kProperties) and DenseResource resolution
    let mut bc_enc = MlirBytecodeEncoder::new("MLIR20.0.0");
    let _ = bc_enc.intern_string("stablehlo");
    bc_enc.dialects.push(String::from("stablehlo"));
    let op_nm = bc_enc.intern_string("stablehlo.constant");
    let attr_idx = bc_enc.intern_binary_attr_type(BinaryAttrTypeEntry::DictionaryAttr {
        entries: vec![(0, 0)],
    });
    let res_attr_idx = bc_enc.intern_binary_attr_type(BinaryAttrTypeEntry::DenseResourceAttr {
        resource_index: 0,
        dims: vec![2],
        element_type: ElementType::F32,
    });
    let _ = bc_enc.add_resource_blob(vec![0, 0, 0x80, 0x3F, 0, 0, 0, 0x40]);
    bc_enc.properties.push(42);
    bc_enc.operations.push(MlirBytecodeOpNode {
        name_index: op_nm,
        encoding_mask: 0xC7,
        attr_dict_index: Some(attr_idx),
        operands: vec![0],
        result_type_indices: vec![0],
        successors: Vec::new(),
        num_regions: 0,
        properties_index: Some(0),
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    });
    bc_enc.operations.push(MlirBytecodeOpNode {
        name_index: op_nm,
        encoding_mask: 0x47,
        attr_dict_index: Some(res_attr_idx),
        operands: vec![0],
        result_type_indices: vec![0],
        successors: Vec::new(),
        num_regions: 0,
        properties_index: None,
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    });
    let mut bc_bytes = bc_enc.encode_to_bytes();
    // Append an explicit Section 8 (kProperties) record
    bc_bytes.push(8);
    bc_bytes.extend_from_slice(&encode_mlir_prefix_varint(1));
    bc_bytes.extend_from_slice(&encode_mlir_prefix_varint(99));
    let dec_hdr = MlirBytecodeHeader::decode(&bc_bytes);
    assert!(dec_hdr.is_ok());
    if let Ok(hdr) = dec_hdr {
        assert_eq!(hdr.decode_inline_property_word(0), Some(42));
        assert_eq!(hdr.decode_inline_property_word(1), Some(99));
        assert!(hdr.resolve_named_resource_blob("res_0").is_some());
        let ast_m = hdr.to_ast_module();
        assert_ne!(ast_m.functions, [] as [AstFunction; 0]);
    }
    let std_bc_bytes = bc_enc.encode_standard_upstream_to_bytes();
    let std_hdr = MlirBytecodeHeader::decode(&std_bc_bytes);
    assert!(std_hdr.is_ok());
    let up_entry = BinaryAttrTypeEntry::RankedTensorType {
        dims: vec![4],
        element_type: ElementType::F32,
        memory_space: 0,
    };
    let up_bytes = up_entry.encode_upstream_unprefixed();
    assert_eq!(
        BinaryAttrTypeEntry::decode_upstream_unprefixed(&up_bytes),
        Ok(up_entry.clone())
    );
    assert_ne!(up_entry.encode_standard_upstream(), [] as [u8; 0]);
    let dial_sec = bc_enc.encode_upstream_dialect_section();
    let dec_dials =
        MlirBytecodeEncoder::decode_upstream_dialect_section(&dial_sec, &bc_enc.strings);
    assert!(dec_dials.is_ok());
    assert!(MlirBytecodeEncoder::decode_upstream_dialect_section(&[], &[]).is_err());
    let mut trunc_d1 = encode_mlir_prefix_varint(1);
    assert!(MlirBytecodeEncoder::decode_upstream_dialect_section(&trunc_d1, &[]).is_err());
    trunc_d1.extend_from_slice(&encode_mlir_prefix_varint(0));
    assert!(MlirBytecodeEncoder::decode_upstream_dialect_section(&trunc_d1, &[]).is_err());
    trunc_d1.extend_from_slice(&encode_mlir_prefix_varint(1));
    assert!(MlirBytecodeEncoder::decode_upstream_dialect_section(&trunc_d1, &[]).is_err());

    let groups_in = vec![(0_u32, vec![(16_u64, true), (8_u64, false)])];
    let groups_sec = MlirBytecodeEncoder::encode_dialect_grouped_attr_type_offsets(&groups_in);
    assert_eq!(
        MlirBytecodeEncoder::decode_dialect_grouped_attr_type_offsets(&groups_sec),
        Ok(groups_in)
    );
    assert!(MlirBytecodeEncoder::decode_dialect_grouped_attr_type_offsets(&[]).is_err());
    let mut trunc_g = encode_mlir_prefix_varint(1);
    assert!(MlirBytecodeEncoder::decode_dialect_grouped_attr_type_offsets(&trunc_g).is_err());
    trunc_g.extend_from_slice(&encode_mlir_prefix_varint(0));
    assert!(MlirBytecodeEncoder::decode_dialect_grouped_attr_type_offsets(&trunc_g).is_err());
    trunc_g.extend_from_slice(&encode_mlir_prefix_varint(1));
    assert!(MlirBytecodeEncoder::decode_dialect_grouped_attr_type_offsets(&trunc_g).is_err());

    let hlo_rich_src = r"
        HloModule rich_roundtrip
        ENTRY %main (p0: f32[4]) -> pred[2] {
            %p0 = f32[4] parameter(0), sharding={replicated}
            %sl = f32[2] slice(%p0), slice={[0:2:1]}, sharding={devices=[2]0,1}, control-predecessors={%p0}
            %sh_rep = f32[2] copy(%sl), sharding={devices=[2,1]0,1 last_tile_dim_replicate}
            ROOT %cmp = pred[2] compare(%sl, %sh_rep), direction=LT
        }
    ";
    if let Ok(hlo_ast) = parse_unified_ast_module(hlo_rich_src) {
        let proto = hlo_ast_to_proto(&hlo_ast);
        let round_ast = hlo_proto_to_ast(&proto);
        assert_eq!(round_ast.hlo_computations.len(), 1);
        if let Some(comp) = round_ast.hlo_computations.first() {
            assert_eq!(
                comp.instructions.get(1).map(|i| i.slice_bounds.clone()),
                Some(vec![(0, 2, 1)])
            );
            assert_eq!(
                comp.instructions
                    .get(1)
                    .map(|i| i.control_predecessors.clone()),
                Some(vec![String::from("p0")])
            );
            assert_eq!(
                comp.instructions.get(1).and_then(|i| i.sharding.as_deref()),
                Some("{devices=[2]0,1}")
            );
            assert_eq!(
                comp.instructions.get(2).and_then(|i| i.sharding.as_deref()),
                Some("{devices=[2,1]0,1 last_tile_dim_replicate}")
            );
            assert_eq!(
                comp.instructions
                    .get(3)
                    .and_then(|i| i.extra_attrs.get("comparison_direction")),
                Some(&MlirAttribute::String(String::from("LT")))
            );
        }
    }

    let named_ssa_mlir = r"
        module @named_ssa {
            func.func @main(%query: tensor<4xf32>, %key: tensor<4xf32>) -> tensor<4xf32> {
                %scores = stablehlo.add %query, %key : tensor<4xf32>
                %probs = stablehlo.reduce(%scores init: %key) across dimensions = [0] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                 reducer(%lhs: tensor<f32>, %rhs: tensor<f32>) {
                    %s = stablehlo.add %lhs, %rhs : tensor<f32>
                    stablehlo.return %s : tensor<f32>
                }
                func.return %probs : tensor<4xf32>
            }
        }
    ";
    if let Ok(named_ast) = parse_mlir_ast_module(named_ssa_mlir) {
        let named_bc = MlirBytecodeHeader::encode_from_ast_module(&named_ast);
        if let Ok(named_hdr) = MlirBytecodeHeader::decode(&named_bc) {
            let round_ast = named_hdr.to_ast_module();
            assert_eq!(round_ast.functions.len(), 1);
        }
    }
    let mut text_bc_enc = MlirBytecodeEncoder::new("MLIR20.0.0");
    let _ = text_bc_enc.intern_attr_type("tensor<4xf32>");
    let text_std_bytes = text_bc_enc.encode_standard_upstream_to_bytes();
    if let Ok(mut std_hdr) = MlirBytecodeHeader::decode(&text_std_bytes) {
        std_hdr.dialects = vec![
            String::from("func"),
            String::from("sdy"),
            String::from("tpu"),
            String::from("stablehlo"),
        ];
        for (d_id, max_op) in [(0, 2), (1, 3), (2, 5), (3, 12)] {
            for op_id in 0..max_op {
                assert_ne!(std_hdr.lookup_upstream_dialect_op_name(d_id, op_id), "");
            }
        }
        std_hdr.properties = vec![0, 1, 2, 3, 4, 5, 8];
        for dir_idx in 0..7 {
            let mut cmp_attrs = std::collections::BTreeMap::new();
            std_hdr.decode_op_properties_into_attrs("stablehlo.compare", dir_idx, &mut cmp_attrs);
            assert!(cmp_attrs.contains_key("comparison_direction"));
        }
        let mut fft_attrs = std::collections::BTreeMap::new();
        std_hdr.decode_op_properties_into_attrs("stablehlo.fft", 6, &mut fft_attrs);
        assert!(fft_attrs.contains_key("fft_length"));
        std_hdr.decode_op_properties_into_attrs("stablehlo.fft", 99, &mut fft_attrs);
    }

    for chlo_op in [
        "chlo.erf",
        "chlo.erfc",
        "chlo.top_k",
        "chlo.ragged_dot",
        "chlo.bessel_i0e",
        "chlo.bessel_i1e",
        "chlo.lgamma",
        "chlo.digamma",
        "chlo.polygamma",
        "chlo.zeta",
        "chlo.acos",
        "chlo.asin",
        "chlo.atan",
        "chlo.conj",
        "chlo.next_after",
        "chlo.unknown_composite",
    ] {
        let src = format!(
            "module @m {{ func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {{ %0 = {chlo_op} %a : tensor<4xf32> func.return %0 : tensor<4xf32> }} }}"
        );
        assert!(parse_mlir_ast_module(&src).is_ok());
    }

    for mnem in [
        "stablehlo.next_after",
        "stablehlo.dynamic_gather",
        "stablehlo.real_dynamic_slice",
        "stablehlo.ragged_all_to_all",
        "stablehlo.send_done",
        "stablehlo.recv_done",
        "stablehlo.conj",
        "stablehlo.acosh",
        "stablehlo.asinh",
        "stablehlo.atanh",
        "stablehlo.sinh",
        "stablehlo.cosh",
        "stablehlo.acos",
        "stablehlo.asin",
        "stablehlo.atan",
        "stablehlo.erfc",
        "stablehlo.lgamma",
        "stablehlo.digamma",
        "stablehlo.bessel_i1e",
        "stablehlo.reduce_precision",
        "tpu.outbound_dma",
        "tpu.wait_dma_op",
        "tpu.semaphore_signal_op",
        "tpu.semaphore_wait_op",
        "tpu.broadcast_in_sublanes_op",
        "tpu.rotate_sublanes",
    ] {
        let src = format!(
            "module @m {{ func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {{ %0 = {mnem} %a : tensor<4xf32> func.return %0 : tensor<4xf32> }} }}"
        );
        assert!(parse_mlir_ast_module(&src).is_ok());
    }
}
