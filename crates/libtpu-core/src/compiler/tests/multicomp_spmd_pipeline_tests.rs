//! Unit tests for multi-computation control-flow lowering and SPMD collective synthesis.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

#[test]
#[allow(clippy::too_many_lines)]
fn test_multi_computation_hlo_and_spmd_sharding_synthesis() {
    use crate::compiler::parser::TokenCursor;
    let _ = TokenCursor::new(&[]);
    // Test Section 2: Multi-computation HLO & MLIR control flow lowering
    let multi_comp_hlo = r"
        HloModule multi_comp_mod
        %max_reducer (x: f32[], y: f32[]) -> f32[] {
            %x = f32[] parameter(0)
            %y = f32[] parameter(1)
            ROOT %m = f32[] maximum(%x, %y)
        }
        %min_reducer (x: f32[], y: f32[]) -> f32[] {
            %x = f32[] parameter(0)
            %y = f32[] parameter(1)
            ROOT %m = f32[] minimum(%x, %y)
        }
        %mul_reducer (x: f32[], y: f32[]) -> f32[] {
            %x = f32[] parameter(0)
            %y = f32[] parameter(1)
            ROOT %m = f32[] multiply(%x, %y)
        }
        %and_reducer (x: f32[], y: f32[]) -> f32[] {
            %x = f32[] parameter(0)
            %y = f32[] parameter(1)
            ROOT %m = f32[] and(%x, %y)
        }
        %or_reducer (x: f32[], y: f32[]) -> f32[] {
            %x = f32[] parameter(0)
            %y = f32[] parameter(1)
            ROOT %m = f32[] or(%x, %y)
        }
        %xor_reducer (x: f32[], y: f32[]) -> f32[] {
            %x = f32[] parameter(0)
            %y = f32[] parameter(1)
            ROOT %m = f32[] xor(%x, %y)
        }
        %fused_sub (p0: f32[4], p1: f32[4]) -> f32[4] {
            %p0 = f32[4] parameter(0)
            %p1 = f32[4] parameter(1)
            %c = f32[4] constant(2.0)
            %s = f32[4] add(%p0, %p1)
            ROOT %prod = f32[4] multiply(%s, %c)
        }
        %while_cond (state: f32[4]) -> pred[] {
            %state = f32[4] parameter(0)
            ROOT %ok = pred[] compare(%state, %state), direction=EQ
        }
        %while_body (state: f32[4]) -> f32[4] {
            %state = f32[4] parameter(0)
            ROOT %next = f32[4] add(%state, %state)
        }
        %true_branch (x: f32[4]) -> f32[4] {
            %x = f32[4] parameter(0)
            ROOT %t_out = f32[4] exponential(%x)
        }
        %false_branch (x: f32[4]) -> f32[4] {
            %x = f32[4] parameter(0)
            ROOT %f_out = f32[4] negate(%x)
        }
        ENTRY %main (arg0: f32[4], arg1: f32[4]) -> f32[4] {
            %arg0 = f32[4] parameter(0)
            %arg1 = f32[4] parameter(1)
            %r_max = f32[4] reduce(%arg0, %arg1), dimensions={0}, to_apply=%max_reducer
            %r_min = f32[4] reduce(%r_max, %arg1), dimensions={0}, to_apply=%min_reducer
            %r_mul = f32[4] reduce(%r_min, %arg1), dimensions={0}, to_apply=%mul_reducer
            %r_and = f32[4] reduce(%r_mul, %arg1), dimensions={0}, to_apply=%and_reducer
            %r_or = f32[4] reduce(%r_and, %arg1), dimensions={0}, to_apply=%or_reducer
            %r_xor = f32[4] reduce(%r_or, %arg1), dimensions={0}, to_apply=%xor_reducer
            %fus = f32[4] fusion(%r_xor, %arg1), kind=kLoop, calls=%fused_sub
            %called = f32[4] call(%fus, %arg1), to_apply=%fused_sub
            %wh = f32[4] while(%called), condition=%while_cond, body=%while_body
            %cv = f32[4] convolution(%wh, %arg1), window={size=3x3 stride=1x1 pad=1_1x1_1 lhs_dilate=1x1 rhs_dilate=1x1}, dim_labels=b01f_01io->b01f
            %dt = f32[4] dot(%cv, %arg1), lhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}
            %pd = f32[4] pad(%dt, %arg1), padding=1_1_0x0_2_1
            %ar = f32[4] all-reduce(%pd), channel_id=5, replica_groups={{0,1},{2,3}}, to_apply=%max_reducer, backend_config=opaquecfg
            ROOT %cond = f32[4] conditional(%arg0, %ar, %arg1), true_computation=%true_branch, false_computation=%false_branch
        }
    ";
    let parsed_mc = HloParser::parse_verified_ast_module(multi_comp_hlo);
    assert!(parsed_mc.is_ok());
    if let Ok(mc_ast) = parsed_mc {
        let proto = hlo_ast_to_proto(&mc_ast);
        let roundtrip_ast = hlo_proto_to_ast(&proto);
        let lowered_mc = lower_ast_module_to_parsed_hlo(&roundtrip_ast);
        assert!(lowered_mc.is_ok());
        if let Ok(pm) = lowered_mc {
            assert!(pm.bundles.iter().any(|b| b.opcode == TpuOpCode::ReduceMax));
            assert!(pm.bundles.iter().any(|b| b.opcode == TpuOpCode::ReduceMin));
            assert!(
                pm.bundles
                    .iter()
                    .any(|b| b.opcode == TpuOpCode::While && !b.attrs.sub_computations.is_empty())
            );
            assert!(pm.bundles.iter().any(
                |b| b.opcode == TpuOpCode::Conditional && !b.attrs.sub_computations.is_empty()
            ));
        }
    }
    let root_fusion_hlo = r"
        HloModule root_fus
        %sub (p0: f32[4]) -> f32[4] {
            %p0 = f32[4] parameter(0)
            %tup = (f32[4]) tuple(%p0)
            ROOT %out = f32[4] add(%p0, %p0)
        }
        ENTRY %main (a: f32[4]) -> f32[4] {
            %a = f32[4] parameter(0)
            ROOT %f = f32[4] fusion(%a), kind=kLoop, calls=%sub
        }
    ";
    assert!(CompiledProgram::compile("hlo", root_fusion_hlo.as_bytes(), b"").is_ok());
    let mlir_call_src = r"
        module @call_inlining {
            func.func @helper(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
                %sum = stablehlo.add %x, %y : tensor<4xf32>
                func.return %sum : tensor<4xf32>
            }
            func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                %0 = func.call @helper(%arg0, %arg1) {callee = @helper} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                func.return %0 : tensor<4xf32>
            }
        }
    ";
    let compiled_call = CompiledProgram::compile("mlir", mlir_call_src.as_bytes(), b"");
    assert!(compiled_call.is_ok());
    if let Ok(cp) = compiled_call {
        assert!(
            cp.instruction_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::AddF32)
        );
        let vliw_prog = cp.encode_vliw_program();
        assert_ne!(vliw_prog, [] as [LloBundle; 0]);
        assert!(vliw_prog.iter().all(|v| v.dma_slot.dma_opcode != 0));
        let isa_proto = cp.build_isa_program_proto();
        assert_ne!(
            isa_proto.relocations,
            [] as [crate::proto::ProgramRelocationProto; 0]
        );
        assert!(isa_proto.abi.is_some());
        let mut imem = cp.encode_architectural_imem();
        let patched_count = CompiledProgram::apply_isa_relocations(
            &mut imem,
            &isa_proto.relocations,
            &[
                crate::types::DeviceAddress(0x1000_0000),
                crate::types::DeviceAddress(0x1000_1000),
            ],
            &[crate::types::DeviceAddress(0x2000_0000)],
        );
        assert_eq!(patched_count, isa_proto.relocations.len());
    }

    let empty_bc_hdr = MlirBytecodeHeader {
        version: 1,
        producer: String::new(),
        section_count: 0,
        sections: Vec::new(),
        string_table: Vec::new(),
        dialects: Vec::new(),
        attr_type_offsets: Vec::new(),
        attr_type_entries: Vec::new(),
        ir_op_records: Vec::new(),
        resources: Vec::new(),
        resource_offsets: Vec::new(),
        properties: Vec::new(),
    };
    assert!(empty_bc_hdr.decode_to_ast().is_err());
    let sample_ast = AstModule {
        name: Some(String::from("sample_bc")),
        ..AstModule::default()
    };
    let v6_bytes = MlirBytecodeHeader::encode_from_ast(&sample_ast, 6);
    let v6_dec = MlirBytecodeHeader::decode(&v6_bytes);
    assert!(v6_dec.is_ok());
    if let Ok(v6_hdr) = v6_dec {
        assert_eq!(v6_hdr.version, 6);
        assert!(v6_hdr.decode_to_ast().is_ok());
    }
    let v1_bytes = MlirBytecodeHeader::encode_from_ast(&sample_ast, 1);
    assert_ne!(v1_bytes, [] as [u8; 0]);
    let sched = LloVliwScheduler::new(crate::types::TpuGeneration::V5e);
    let packed_coissued = sched.pack_independent_bundles(&[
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
        TpuInstructionBundle {
            pc_offset: 4,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 1],
            output_slot: 6,
            sync_flag_id: 5,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 5,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![0],
            output_slot: 7,
            sync_flag_id: 6,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 6,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![7, 1],
            output_slot: 8,
            sync_flag_id: 7,
            attrs: InstructionAttrs {
                output_shape: Some(Shape {
                    element_type: ElementType::F32,
                    dims: vec![4],
                    dynamic_dims: vec![false],
                    layout: crate::types::MemoryLayout::default_tpu_tiled(1),
                }),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 7,
            opcode: TpuOpCode::ExpF32,
            operand_slots: vec![8],
            output_slot: 9,
            sync_flag_id: 8,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 8,
            opcode: TpuOpCode::SubF32,
            operand_slots: vec![0, 1],
            output_slot: 10,
            sync_flag_id: 9,
            attrs: InstructionAttrs::default(),
        },
    ]);
    assert!(packed_coissued.len() <= 7);
    if let Ok(mut hdr_with_attrs) = MlirBytecodeHeader::decode(&v6_bytes) {
        let mut ast_with_attrs = hdr_with_attrs.to_ast_module();
        if let Some(f0) = ast_with_attrs.functions.first_mut()
            && let Some(b0) = f0.body.blocks.first_mut()
            && let Some(op0) = b0.operations.first_mut()
        {
            op0.attributes
                .insert(String::from("k"), MlirAttribute::String(String::from("v")));
        }
        let re_enc = MlirBytecodeHeader::encode_from_ast_module(&ast_with_attrs);
        assert_ne!(re_enc, [] as [u8; 0]);
        hdr_with_attrs
            .attr_type_entries
            .push(String::from("{a = 1}"));
        let _ = hdr_with_attrs.to_ast_module();
    }
    for mut arch_b in packed_coissued {
        assert!(arch_b.to_ir_bundle(0).is_ok());
        arch_b.vector_slots[0].opcode = 0;
        arch_b.vector_slots[0].dst_vreg = 0;
        arch_b.vector_slots[0].src0_vreg = 0;
        if arch_b.matrix_slots[0].opcode != 0
            || arch_b.xlu_slots[0].opcode != 0
            || arch_b.dma_slot.collective_op != 0
        {
            assert!(arch_b.to_ir_bundle(0).is_ok());
        }
    }

    // Test SPMD sharding propagation and contraction collective synthesis (AllReduce, ReduceScatter, AllGather, AllToAll)
    for sharding_mode in [
        "{devices=[2,2]0,1,2,3}",
        "#sdy.sharding<@mesh, [{\"x\"}, {}]>",
        "{replicated}",
        "reduce_scatter_x",
        "all_gather_x",
        "all_to_all_x",
    ] {
        let spec = ParsedShardingSpec::from_str_with_partitions(sharding_mode, 4);
        assert_eq!(spec.clone(), spec);
        assert_ne!(format!("{spec:?}"), "");
        let global_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![8, 8],
            dynamic_dims: vec![false, false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(2),
        };
        let local_sh = spec.partition_shape(&global_sh);
        assert!(local_sh.dims.first().copied().unwrap_or(0) <= 8);

        let spmd_mlir = format!(
            r#"module @spmd_dot attributes {{mhlo.sharding = "{sharding_mode}", num_partitions = 4}} {{
                func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> tensor<4x4xf32> {{
                    %0 = stablehlo.dot_general %arg0, %arg1 : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
                    func.return %0 : tensor<4x4xf32>
                }}
            }}"#
        );
        let spmd_prog = CompiledProgram::compile("mlir", spmd_mlir.as_bytes(), b"");
        assert!(spmd_prog.is_ok());
        if let Ok(mut p) = spmd_prog {
            assert_eq!(p.num_partitions, 4);
            assert!(p.instruction_bundles.len() >= 2);
            // Test resharding edge transition and DotGeneral/Convolution/Gather shape inference
            p.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: 10,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0],
                output_slot: 10,
                sync_flag_id: 11,
                attrs: InstructionAttrs {
                    sharding_spec: String::from("{devices=[2,1]0,1}"),
                    ..InstructionAttrs::default()
                },
            });
            p.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: 11,
                opcode: TpuOpCode::ExpF32,
                operand_slots: vec![10],
                output_slot: 11,
                sync_flag_id: 12,
                attrs: InstructionAttrs {
                    sharding_spec: String::from("{devices=[1,2]0,1}"),
                    ..InstructionAttrs::default()
                },
            });
            p.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: 12,
                opcode: TpuOpCode::Convolution,
                operand_slots: vec![0, 1],
                output_slot: 12,
                sync_flag_id: 13,
                attrs: InstructionAttrs {
                    window_strides: vec![1],
                    ..InstructionAttrs::default()
                },
            });
            p.instruction_bundles.push(TpuInstructionBundle {
                pc_offset: 13,
                opcode: TpuOpCode::Gather,
                operand_slots: vec![0, 1],
                output_slot: 13,
                sync_flag_id: 14,
                attrs: InstructionAttrs {
                    gather_slice_sizes: vec![1, 2],
                    collapsed_slice_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            });
            p.parameter_shapes = vec![
                Shape {
                    element_type: ElementType::F32,
                    dims: vec![1, 4, 2],
                    dynamic_dims: vec![false; 3],
                    layout: crate::types::MemoryLayout::default_tpu_tiled(3),
                },
                Shape {
                    element_type: ElementType::F32,
                    dims: vec![2, 2, 2],
                    dynamic_dims: vec![false; 3],
                    layout: crate::types::MemoryLayout::default_tpu_tiled(3),
                },
            ];
            p.pass_hlo_verification_and_shape_inference();
            p.pass_spmd_partitioning();
            p.pass_spmd_sharding_propagation();
            assert!(
                p.instruction_bundles
                    .iter()
                    .any(|b| b.opcode == TpuOpCode::CollectivePermute)
            );
        }
    }

    let multi_fn_mlir = r#"
    module @multi_call {
        func.func private @helper(%x: tensor<4xf32>) -> tensor<4xf32> {
            %0 = stablehlo.exponential %x : tensor<4xf32>
            func.return %0 : tensor<4xf32>
        }
        func.func nested @nested_helper(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
            %0 = stablehlo.cosine %x : tensor<4xf32>
            func.return %0, %x : tensor<4xf32>, tensor<4xf32>
        }
        func.func public @main(%a: tensor<4xf32>) -> tensor<4xf32> {
            %c = func.call @helper(%a) { mhlo.sharding = "{replicated}" } : (tensor<4xf32>) -> tensor<4xf32>
            %n:2 = func.call @nested_helper(%c) : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
            func.return %n#0 : tensor<4xf32>
        }
    }
    "#;
    let parsed_multi = HloParser::parse_verified_ast_module(multi_fn_mlir);
    assert!(parsed_multi.is_ok());
    if let Ok(ast_m) = parsed_multi {
        let lowered_m = lower_ast_module_to_parsed_hlo(&ast_m);
        assert!(lowered_m.is_ok());
        let bc_bytes = MlirBytecodeHeader::encode_from_ast_module(&ast_m);
        if let Ok(bc_hdr) = MlirBytecodeHeader::decode(&bc_bytes) {
            let roundtrip_ast = bc_hdr.to_ast_module();
            assert_eq!(roundtrip_ast.functions.len(), 3);
        }
    }

    for attr_val in [
        MlirAttribute::Bool(true),
        MlirAttribute::Integer {
            value: 42,
            ty: None,
        },
        MlirAttribute::Float {
            value: 1.5,
            ty: None,
        },
        MlirAttribute::String(String::from("s")),
        MlirAttribute::SymbolRef(vec![String::from("sym")]),
        MlirAttribute::Array(vec![MlirAttribute::Bool(false)]),
        MlirAttribute::DenseI64Array(vec![1, 2]),
        MlirAttribute::DenseBoolArray(vec![true, false]),
        MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64: vec![1.0],
            raw_bytes: None,
            is_splat: true,
            tensor_type: None,
        }),
        MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64: vec![1.0, 2.0],
            raw_bytes: None,
            is_splat: false,
            tensor_type: None,
        }),
        MlirAttribute::ComparisonDirection(ComparisonDirection::Gt),
        MlirAttribute::DotDimensionNumbers(DotDimensionNumbersAttr {
            lhs_batching_dimensions: vec![0],
            rhs_batching_dimensions: vec![0],
            lhs_contracting_dimensions: vec![1],
            rhs_contracting_dimensions: vec![1],
        }),
        MlirAttribute::SdyTensorSharding(SdyTensorShardingAttr {
            mesh_name: String::from("mesh"),
            dim_shardings: vec![SdyDimensionSharding {
                axes: vec![String::from("x")],
                is_open: false,
                priority: None,
            }],
            replicated_axes: Vec::new(),
            unreduced_axes: Vec::new(),
        }),
        MlirAttribute::DenseResource(String::from("res")),
    ] {
        assert_ne!(attr_val.to_mlir_string(), "");
    }

    assert!(BinaryAttrTypeEntry::decode_binary(&[]).is_err());
    let encoded_scalar = BinaryAttrTypeEntry::ScalarType(ElementType::F32).encode_binary();
    assert_eq!(
        encoded_scalar,
        BinaryAttrTypeEntry::ScalarType(ElementType::F32).encode_upstream_unprefixed()
    );
    assert_eq!(
        BinaryAttrTypeEntry::decode_binary(&encoded_scalar),
        Ok(BinaryAttrTypeEntry::ScalarType(ElementType::F32))
    );
    let std_op_node = MlirBytecodeOpNode {
        name_index: 0,
        encoding_mask: 0x06,
        attr_dict_index: None,
        operands: vec![0, 1],
        result_type_indices: vec![0],
        successors: Vec::new(),
        num_regions: 0,
        properties_index: None,
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    };
    let mut std_enc = MlirBytecodeEncoder::new("libtpu-rs");
    let _ = std_enc.intern_string("stablehlo.add");
    std_enc.dialects.push(String::from("stablehlo"));
    let _ = std_enc.intern_attr_type("tensor<4xf32>");
    std_enc.operations.push(std_op_node);
    let std_bc = std_enc.encode_to_bytes();
    if let Ok(std_hdr) = MlirBytecodeHeader::decode(&std_bc) {
        assert_eq!(std_hdr.decode_ir_operations().len(), 1);
        assert!(UpstreamMlirIrSectionReader::read_ast_module(&std_hdr).is_ok());
    }
    let empty_hdr = MlirBytecodeHeader {
        version: 1,
        producer: String::new(),
        section_count: 0,
        sections: Vec::new(),
        string_table: Vec::new(),
        dialects: Vec::new(),
        attr_type_offsets: Vec::new(),
        attr_type_entries: Vec::new(),
        ir_op_records: Vec::new(),
        resources: Vec::new(),
        resource_offsets: Vec::new(),
        properties: Vec::new(),
    };
    assert!(UpstreamMlirIrSectionReader::read_ast_module(&empty_hdr).is_err());

    for (w, s) in [
        (1, 0),
        (2, 2),
        (2, 1),
        (4, 2),
        (4, 1),
        (8, 2),
        (8, 1),
        (16, 2),
        (16, 1),
        (32, 2),
        (32, 1),
        (64, 2),
        (64, 1),
    ] {
        let entry = BinaryAttrTypeEntry::IntegerType {
            width: w,
            signedness: s,
        };
        assert!(BuiltinDialectAttrTypeDecoder::decode_type(&entry, &[]).is_some());
    }
    assert!(
        BuiltinDialectAttrTypeDecoder::decode_type(
            &BinaryAttrTypeEntry::ScalarType(ElementType::Bf16),
            &[],
        )
        .is_some()
    );
    for space in 0..=4 {
        assert!(
            BuiltinDialectAttrTypeDecoder::decode_type(
                &BinaryAttrTypeEntry::RankedTensorType {
                    dims: vec![-1, 8],
                    element_type: ElementType::F32,
                    memory_space: space,
                },
                &[],
            )
            .is_some()
        );
    }
    let base_ty = MlirType::Scalar(ElementType::F32);
    assert!(
        BuiltinDialectAttrTypeDecoder::decode_type(
            &BinaryAttrTypeEntry::FunctionType {
                input_type_indices: vec![0],
                result_type_indices: vec![0],
            },
            &[base_ty],
        )
        .is_some()
    );
    assert!(
        BuiltinDialectAttrTypeDecoder::decode_type(&BinaryAttrTypeEntry::UnknownLocAttr, &[],)
            .is_none()
    );

    let str_tbl = vec![
        String::from("k0"),
        String::from("#vhlo.comparison_direction_v1<LT>"),
        String::from("#vhlo.comparison_type_v1<FLOAT>"),
        String::from("#vhlo.precision_v1<HIGH>"),
        String::from("#vhlo.precision_v1<HIGHEST>"),
        String::from("#vhlo.precision_v1<DEFAULT>"),
        String::from("#vhlo.fft_type_v1<IFFT>"),
        String::from("#vhlo.fft_type_v1<RFFT>"),
        String::from("#vhlo.fft_type_v1<IRFFT>"),
        String::from("#vhlo.fft_type_v1<FFT>"),
        String::from("#vhlo.transpose_v1<TRANSPOSE>"),
        String::from("#vhlo.transpose_v1<ADJOINT>"),
        String::from("#vhlo.transpose_v1<NO_TRANSPOSE>"),
    ];
    let mut resolved_attrs = Vec::new();
    for b_entry in [
        BinaryAttrTypeEntry::IntegerAttr {
            value: 1,
            element_type: ElementType::Pred,
        },
        BinaryAttrTypeEntry::IntegerAttr {
            value: 7,
            element_type: ElementType::S32,
        },
        BinaryAttrTypeEntry::FloatAttr {
            bits: 1.0_f64.to_bits(),
            element_type: ElementType::F32,
        },
        BinaryAttrTypeEntry::StringAttr { string_index: 0 },
        BinaryAttrTypeEntry::StringAttr { string_index: 99 },
        BinaryAttrTypeEntry::UnknownLocAttr,
        BinaryAttrTypeEntry::FileLineColLocAttr {
            file_string_index: 0,
            line: 1,
            column: 1,
        },
        BinaryAttrTypeEntry::FileLineColLocAttr {
            file_string_index: 99,
            line: 2,
            column: 3,
        },
        BinaryAttrTypeEntry::DenseElementsAttr {
            dims: vec![1],
            element_type: ElementType::F32,
            is_splat: true,
            raw_bytes: vec![0, 0, 0x80, 0x3F],
        },
        BinaryAttrTypeEntry::DenseElementsAttr {
            dims: vec![1],
            element_type: ElementType::F32,
            is_splat: false,
            raw_bytes: Vec::new(),
        },
        BinaryAttrTypeEntry::DenseResourceAttr {
            dims: vec![4],
            element_type: ElementType::F32,
            resource_index: 0,
        },
    ] {
        if let Some(a) =
            BuiltinDialectAttrTypeDecoder::decode_attribute(&b_entry, &str_tbl, &resolved_attrs)
        {
            resolved_attrs.push(a);
        }
    }
    for loc_entry in [
        BinaryAttrTypeEntry::DictionaryAttr {
            entries: vec![(0, 0), (99, 99)],
        },
        BinaryAttrTypeEntry::CallSiteLocAttr {
            callee_loc_index: 5,
            caller_loc_index: 99,
        },
        BinaryAttrTypeEntry::FusedLocAttr {
            loc_indices: vec![5, 99],
        },
        BinaryAttrTypeEntry::NameLocAttr {
            name_string_index: 0,
            child_loc_index: 5,
        },
        BinaryAttrTypeEntry::NameLocAttr {
            name_string_index: 99,
            child_loc_index: 99,
        },
    ] {
        assert!(
            BuiltinDialectAttrTypeDecoder::decode_attribute(&loc_entry, &str_tbl, &resolved_attrs,)
                .is_some()
        );
    }
    assert!(
        BuiltinDialectAttrTypeDecoder::decode_attribute(
            &BinaryAttrTypeEntry::ScalarType(ElementType::F32),
            &str_tbl,
            &resolved_attrs,
        )
        .is_none()
    );
    assert!(
        VhloDialectAttrTypeDecoder::decode_vhlo_attribute(
            &BinaryAttrTypeEntry::DotDimensionNumbersAttr {
                lhs_batching: vec![0],
                rhs_batching: vec![0],
                lhs_contracting: vec![1],
                rhs_contracting: vec![1],
            },
            &str_tbl,
        )
        .is_some()
    );
    for s_idx in 1..=12_u32 {
        assert!(
            VhloDialectAttrTypeDecoder::decode_vhlo_attribute(
                &BinaryAttrTypeEntry::StringAttr {
                    string_index: s_idx
                },
                &str_tbl,
            )
            .is_some()
        );
    }
    assert!(
        VhloDialectAttrTypeDecoder::decode_vhlo_attribute(
            &BinaryAttrTypeEntry::StringAttr { string_index: 0 },
            &str_tbl,
        )
        .is_none()
    );
    assert!(
        VhloDialectAttrTypeDecoder::decode_vhlo_attribute(
            &BinaryAttrTypeEntry::UnknownLocAttr,
            &str_tbl,
        )
        .is_none()
    );
    assert!(
        SdyAndMosaicAttrTypeDecoder::decode_attribute(
            &BinaryAttrTypeEntry::SdyMeshAttr {
                axes: vec![(0, 2), (99, 4)],
            },
            &str_tbl,
        )
        .is_some()
    );
    assert!(
        SdyAndMosaicAttrTypeDecoder::decode_attribute(
            &BinaryAttrTypeEntry::SdyShardingAttr {
                mesh_name_index: 0,
                dim_axis_indices: vec![vec![0, 99]],
            },
            &str_tbl,
        )
        .is_some()
    );
    assert!(
        SdyAndMosaicAttrTypeDecoder::decode_attribute(
            &BinaryAttrTypeEntry::SdyShardingAttr {
                mesh_name_index: 99,
                dim_axis_indices: Vec::new(),
            },
            &str_tbl,
        )
        .is_some()
    );
    for sp in 0..=4 {
        assert!(
            SdyAndMosaicAttrTypeDecoder::decode_attribute(
                &BinaryAttrTypeEntry::TpuTiledLayoutAttr {
                    tile_dims: vec![8, 128],
                    memory_space: sp,
                },
                &str_tbl,
            )
            .is_some()
        );
    }
    assert!(
        SdyAndMosaicAttrTypeDecoder::decode_attribute(
            &BinaryAttrTypeEntry::UnknownLocAttr,
            &str_tbl,
        )
        .is_none()
    );

    let mut bin_enc = MlirBytecodeEncoder::new("MLIR20.0.0");
    let _ = bin_enc.intern_string("stablehlo.add");
    bin_enc.dialects.push(String::from("stablehlo"));
    let _ = bin_enc.intern_binary_attr_type(BinaryAttrTypeEntry::RankedTensorType {
        dims: vec![4],
        element_type: ElementType::F32,
        memory_space: 0,
    });
    let _ =
        bin_enc.intern_binary_attr_type(BinaryAttrTypeEntry::SdyMeshAttr { axes: vec![(0, 2)] });
    let _ = bin_enc.intern_binary_attr_type(BinaryAttrTypeEntry::DotDimensionNumbersAttr {
        lhs_batching: Vec::new(),
        rhs_batching: Vec::new(),
        lhs_contracting: vec![1],
        rhs_contracting: vec![0],
    });
    let _ = bin_enc.intern_binary_attr_type(BinaryAttrTypeEntry::UnknownLocAttr);
    bin_enc.operations.push(MlirBytecodeOpNode {
        name_index: 0,
        encoding_mask: 0x06,
        attr_dict_index: None,
        operands: vec![0, 1],
        result_type_indices: vec![0],
        successors: Vec::new(),
        num_regions: 0,
        properties_index: None,
        inline_regions: Vec::new(),
        region_block_arg_types: Vec::new(),
    });
    let bin_bc_bytes = bin_enc.encode_to_bytes();
    if let Ok(bin_hdr) = MlirBytecodeHeader::decode(&bin_bc_bytes) {
        if let Ok(read_mod) = UpstreamMlirIrSectionReader::read_ast_module(&bin_hdr) {
            assert!(!read_mod.sdy_meshes.is_empty());
            let written = UpstreamMlirIrSectionWriter::write_ast_module(&read_mod, 2);
            assert!(written.starts_with(MLIR_BYTECODE_MAGIC));
        }
    }
}
