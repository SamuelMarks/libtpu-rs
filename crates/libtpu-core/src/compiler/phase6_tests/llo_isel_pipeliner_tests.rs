//! Unit tests for LLO IR units, instruction selector, modulo pipeliner, regalloc, and packer.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::ProtoSchemaMessage as _;

#[test]
#[allow(clippy::too_many_lines)]
fn llo_ir_units_regclasses_operands_and_proto_bridge_cover_all_branches() {
    let all_units = [
        (0, LloFunctionalUnit::Scalar0),
        (1, LloFunctionalUnit::Scalar1),
        (2, LloFunctionalUnit::MatrixMxu0),
        (3, LloFunctionalUnit::CrossLaneXlu0),
        (4, LloFunctionalUnit::Vector0),
        (5, LloFunctionalUnit::AsyncDma),
        (6, LloFunctionalUnit::Vector1),
        (7, LloFunctionalUnit::VectorEup),
        (8, LloFunctionalUnit::MatrixMxu1),
        (9, LloFunctionalUnit::MatrixMxu2),
        (10, LloFunctionalUnit::MatrixMxu3),
        (11, LloFunctionalUnit::CrossLaneXlu1),
        (12, LloFunctionalUnit::ControlPred),
        (13, LloFunctionalUnit::ImmediateExt),
    ];
    for (code, unit) in all_units {
        assert_eq!(unit.unit_code(), code);
        assert_eq!(LloFunctionalUnit::from_unit_code(code), unit);
        assert_ne!(unit.slot_name(), "");
        assert!(unit.default_latency_cycles(TpuGeneration::V4) >= 1);
        assert!(unit.default_latency_cycles(TpuGeneration::V7x) >= 1);
    }
    assert_eq!(
        LloFunctionalUnit::from_unit_code(99),
        LloFunctionalUnit::ImmediateExt
    );

    let all_classes = [
        (0, LloRegClass::Sreg, LloRegisterTypeProto::RegisterTypeSreg),
        (1, LloRegClass::Vreg, LloRegisterTypeProto::RegisterTypeVreg),
        (
            2,
            LloRegClass::Mreg,
            LloRegisterTypeProto::RegisterTypeVmreg,
        ),
        (3, LloRegClass::Preg, LloRegisterTypeProto::RegisterTypePreg),
        (
            4,
            LloRegClass::SyncFlag,
            LloRegisterTypeProto::RegisterTypeDreg,
        ),
    ];
    for (code, cls, proto_ty) in all_classes {
        assert_eq!(cls.class_code(), code);
        assert_ne!(cls.bank_name(), "");
        assert_eq!(cls.to_register_type_proto(), proto_ty);
        assert_eq!(LloRegClass::from_register_type_proto(proto_ty), cls);
        assert!(cls.hardware_capacity(TpuGeneration::V2) >= 4);
        assert!(cls.hardware_capacity(TpuGeneration::V6e) >= 8);
        let (sp, bytes) = cls.spill_layout();
        assert!((sp == 1) || (sp == 2));
        assert!(bytes >= 8);
    }
    assert_eq!(
        LloRegClass::from_register_type_proto(LloRegisterTypeProto::RegisterTypeRpreg),
        LloRegClass::Preg
    );
    assert_eq!(
        LloRegClass::from_register_type_proto(LloRegisterTypeProto::RegisterTypeCbreg),
        LloRegClass::SyncFlag
    );
    assert_eq!(
        LloRegClass::from_register_type_proto(LloRegisterTypeProto::RegisterTypeNone),
        LloRegClass::Vreg
    );

    let ops = [
        LloRegOperand::Virtual {
            id: 9,
            class: LloRegClass::Vreg,
        },
        LloRegOperand::physical_for_class(LloRegClass::Sreg, 3),
        LloRegOperand::physical_for_class(LloRegClass::Vreg, 4),
        LloRegOperand::physical_for_class(LloRegClass::Mreg, 1),
        LloRegOperand::physical_for_class(LloRegClass::Preg, 2),
        LloRegOperand::physical_for_class(LloRegClass::SyncFlag, 7),
        LloRegOperand::Immediate(42),
    ];
    for (idx, op_ref) in ops.iter().copied().enumerate() {
        assert!(op_ref.raw_index() <= 42);
        let pred = match idx % 3 {
            0 => None,
            1 => Some(PregIndex(1)),
            _ => Some(PregIndex(2)),
        };
        let neg = (idx % 3) == 2;
        let defs = if idx == 6 { Vec::new() } else { vec![op_ref] };
        let micro = LloMicroOp {
            id: u32::try_from(idx).unwrap_or(0),
            llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
            tpu_opcode: TpuOpCode::AddF32,
            unit: LloFunctionalUnit::Vector0,
            element_type: ElementType::F32,
            predicate: pred,
            negate_predicate: neg,
            defs,
            uses: vec![LloRegOperand::Immediate(5), ops[1]],
            imm_value: 16,
            latency_cycles: 2,
            memory_space: 1,
            hlo_source_name: format!("op_{idx}"),
        };
        let p = micro.to_instruction_proto();
        let round = LloMicroOp::from_instruction_proto(&p, TpuGeneration::V5e);
        assert_eq!(round.id, micro.id);
    }

    // Also testImmediate def and malformed LloInstructionProto branches
    let imm_def_op = LloMicroOp {
        id: 77,
        llo_opcode: LloOpcodeProto::OpcodeNone,
        tpu_opcode: TpuOpCode::Identity,
        unit: LloFunctionalUnit::Scalar0,
        element_type: ElementType::F32,
        predicate: None,
        negate_predicate: false,
        defs: vec![LloRegOperand::Immediate(1)],
        uses: Vec::new(),
        imm_value: 0,
        latency_cycles: 1,
        memory_space: 2,
        hlo_source_name: String::from("imm_def"),
    };
    let mut bad_inst_proto: LloInstructionProto = imm_def_op.to_instruction_proto();
    bad_inst_proto.opcode = -999;
    bad_inst_proto.source_bus = 999;
    bad_inst_proto.associated_shape = None;
    bad_inst_proto.register_id = 2;
    bad_inst_proto.register_type = -999;
    bad_inst_proto
        .operands
        .push(llo_instruction_proto::LloOperand { value: None });
    let recovered = LloMicroOp::from_instruction_proto(&bad_inst_proto, TpuGeneration::V4);
    assert_eq!(recovered.tpu_opcode, TpuOpCode::AddF32);

    // LloIr <-> LloModuleProto roundtrip + error branches
    assert!(LloIr::from_llo_module_proto(&LloModuleProto::default(), TpuGeneration::V5e).is_err());
    let non_inst_mod = LloModuleProto {
        top_region: Some(LloRegionProto {
            members: vec![
                crate::proto::generated_prost_schemas::xla::jellyfish::llo_region_proto::RegionMember {
                    value: None,
                },
            ],
            ..LloRegionProto::default()
        }),
        ..LloModuleProto::default()
    };
    assert!(LloIr::from_llo_module_proto(&non_inst_mod, TpuGeneration::V5e).is_err());
    let mut ir = LloIr::new("kernel_llo", TpuGeneration::V6e);
    let vr = ir.alloc_virtual_reg(LloRegClass::Vreg);
    ir.blocks.push(LloBasicBlock {
        label: String::from("entry"),
        is_loop_body: false,
        trip_count: None,
        ops: vec![LloMicroOp {
            id: 0,
            llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
            tpu_opcode: TpuOpCode::AddF32,
            unit: LloFunctionalUnit::Vector0,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![vr],
            uses: vec![vr],
            imm_value: 0,
            latency_cycles: 2,
            memory_space: 1,
            hlo_source_name: String::from("add0"),
        }],
    });
    assert_eq!(ir.total_micro_ops(), 1);
    let mut mod_proto = ir.to_llo_module_proto();
    let decoded_ir = LloIr::from_llo_module_proto(&mod_proto, TpuGeneration::V6e);
    assert!(decoded_ir.is_ok());
    mod_proto.hlo_module_name.clear();
    let unnamed_ir = LloIr::from_llo_module_proto(&mod_proto, TpuGeneration::V6e);
    assert!(unnamed_ir.is_ok());
}

#[test]
#[allow(clippy::too_many_lines)]
fn llo_bundle_and_instruction_selector_cover_all_kernels_and_mosaic_ops() {
    // Verify ThreeFry2x32 deterministic bijection
    let tf_a = eval_threefry2x32_counter([0x1234_5678, 0x9ABC_DEF0], [0, 1]);
    let tf_b = eval_threefry2x32_counter([0x1234_5678, 0x9ABC_DEF0], [0, 2]);
    assert_ne!(tf_a, tf_b);
    assert_eq!(
        tf_a,
        eval_threefry2x32_counter([0x1234_5678, 0x9ABC_DEF0], [0, 1])
    );

    // LloBundle dual-issue & precision branches
    let mut lb = LloBundle::default();
    assert_eq!(lb.dual_issue_slots(), (0, 0, 0));
    lb.set_dual_issue_slots(0, 0, 0);
    assert_eq!(lb.dual_issue_slots(), (0, 0, 0));
    lb.set_dual_issue_slots(2, 4, 1);
    assert_eq!(lb.dual_issue_slots(), (2, 4, 1));
    assert_eq!(LloBundle::from_bytes(&[0_u8; 64]), LloBundle::default());

    for et in [ElementType::Bf16, ElementType::F8E4M3Fn, ElementType::F32] {
        let b = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(Shape {
                    element_type: et,
                    dims: vec![8, 128],
                    dynamic_dims: vec![false, false],
                    layout: MemoryLayout::default_tpu_tiled(2),
                }),
                ..InstructionAttrs::default()
            },
        };
        assert!(LloBundle::from_ir_bundle_for_gen(&b, TpuGeneration::V5p).is_ok());
    }
    let coll_b = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::AllReduceSumF32,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    };
    let coll_llo = LloBundle::from_ir_bundle_for_gen(&coll_b, TpuGeneration::V4);
    assert!(coll_llo.is_ok());
    let mut arity0_nonzero = LloBundle::default();
    arity0_nonzero.vector_slots[0].opcode = u16::from(TpuOpCode::Constant as u8);
    arity0_nonzero.vector_slots[0].src0_vreg = 3;
    assert!(arity0_nonzero.to_ir_bundle(0).is_ok());

    // LloInstructionSelector over all composite opcodes
    let sel = LloInstructionSelector::new(TpuGeneration::V6e);
    let mut bundle_list = Vec::new();
    for (idx, op) in [
        TpuOpCode::RngBitGenerator,
        TpuOpCode::ExpF32,
        TpuOpCode::Log,
        TpuOpCode::TanhF32,
        TpuOpCode::Rsqrt,
        TpuOpCode::Sine,
        TpuOpCode::Cosine,
        TpuOpCode::Sort,
        TpuOpCode::TopK,
        TpuOpCode::TriangularSolve,
        TpuOpCode::Cholesky,
        TpuOpCode::DotGeneralF32,
        TpuOpCode::AddF32,
    ]
    .into_iter()
    .enumerate()
    {
        bundle_list.push(TpuInstructionBundle {
            pc_offset: u32::try_from(idx).unwrap_or(0),
            opcode: op,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: u32::try_from(idx % 2).unwrap_or(0),
            attrs: InstructionAttrs::default(),
        });
    }
    let selected_ir = sel.select_from_bundles("all_kernels", &bundle_list);
    assert!(selected_ir.total_micro_ops() >= 80);

    // Also test short bundle_list (len <= 2)
    let short_ir = sel.select_from_bundles("short", bundle_list.get(..1).unwrap_or(&[]));
    assert!(short_ir.blocks.first().is_some_and(|b| !b.is_loop_body));

    // HLO + Mosaic selection (including empty error and nested scf.for)
    assert!(
        sel.select_from_hlo_and_mosaic(&HloModuleProto::default(), None)
            .is_err()
    );
    let mnemonics = [
        "subtract",
        "multiply",
        "divide",
        "dot",
        "convolution",
        "exponential",
        "log",
        "tanh",
        "rsqrt",
        "sine",
        "cosine",
        "rng-bit-generator",
        "sort",
        "triangular-solve",
        "cholesky",
        "transpose",
        "all-reduce",
        "add",
    ];
    let hlo_insts: Vec<HloInstructionProto> = mnemonics
        .iter()
        .enumerate()
        .map(|(i, &m)| HloInstructionProto {
            name: format!("inst_{i}"),
            opcode: String::from(m),
            id: i64::try_from(i).unwrap_or(0),
            operand_ids: if i > 0 { vec![0] } else { Vec::new() },
            shape: Some(ShapeProto {
                element_type: ElementType::F32.as_raw(),
                dimensions: vec![8, 128],
                ..ShapeProto::default()
            }),
            ..HloInstructionProto::default()
        })
        .collect();
    let hlo_mod = HloModuleProto {
        name: String::from("hlo_and_mosaic"),
        computations: vec![HloComputationProto {
            name: String::from("main"),
            instructions: hlo_insts,
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };

    let mosaic_mlir = r#"
        module @mosaic_m {
            func.func @loop_fn(%arg0: tensor<8x128xf32>) -> tensor<8x128xf32> {
                %0 = scf.for %iv = %c0 to %c4 step %c1 iter_args(%acc = %arg0) -> (tensor<8x128xf32>) {
                    %m = "tpu.matmul"(%acc, %acc) : (tensor<8x128xf32>, tensor<8x128xf32>) -> tensor<8x128xf32>
                    %d = "tpu.enqueue_dma"(%m) : (tensor<8x128xf32>) -> tensor<8x128xf32>
                    %w = "tpu.wait_dma"(%d) : (tensor<8x128xf32>) -> tensor<8x128xf32>
                    %s = "tpu.semaphore_signal"(%w) : (tensor<8x128xf32>) -> tensor<8x128xf32>
                    %r = "tpu.relayout"(%s) : (tensor<8x128xf32>) -> tensor<8x128xf32>
                    %a = arith.addf %r, %r : tensor<8x128xf32>
                    scf.yield %a : tensor<8x128xf32>
                }
                return %0 : tensor<8x128xf32>
            }
            func.func @noloop_fn(%arg0: tensor<8x128xf32>) -> tensor<8x128xf32> {
                %0 = "tpu.matmul"(%arg0, %arg0) : (tensor<8x128xf32>, tensor<8x128xf32>) -> tensor<8x128xf32>
                return %0 : tensor<8x128xf32>
            }
            func.func private @empty_fn(%arg0: tensor<8x128xf32>) -> tensor<8x128xf32>
        }
    "#;
    let parsed_mosaic = parse_mlir_ast_module(mosaic_mlir);
    assert!(parsed_mosaic.is_ok());
    if let Ok(mosaic_ast) = parsed_mosaic {
        let combined = sel.select_from_hlo_and_mosaic(&hlo_mod, Some(&mosaic_ast));
        assert!(combined.is_ok());
        let mosaic_only =
            sel.select_from_hlo_and_mosaic(&HloModuleProto::default(), Some(&mosaic_ast));
        assert!(mosaic_only.is_ok());
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn llo_modulo_pipeliner_regalloc_and_packer_cover_all_hazards_and_spills() {
    // 1. SwingModuloPipeliner across V2 and V6e + error & MRT bump branches
    let pipe_v2 = SwingModuloPipeliner::new(TpuGeneration::V2);
    let pipe_v6 = SwingModuloPipeliner::new(TpuGeneration::V6e);
    for u in [
        LloFunctionalUnit::Scalar0,
        LloFunctionalUnit::Vector0,
        LloFunctionalUnit::MatrixMxu0,
        LloFunctionalUnit::VectorEup,
        LloFunctionalUnit::AsyncDma,
    ] {
        assert!(pipe_v2.slot_capacity(u) >= 1);
        assert!(pipe_v6.slot_capacity(u) >= 1);
    }
    let empty_blk = LloBasicBlock {
        label: String::from("empty"),
        is_loop_body: true,
        trip_count: Some(4),
        ops: Vec::new(),
    };
    assert!(pipe_v6.pipeline_loop(&empty_blk).is_err());

    // Build a multi-stage dependent loop block with loop-carried recurrence (def of v0 after use of v0)
    let v0 = LloRegOperand::Virtual {
        id: 0,
        class: LloRegClass::Vreg,
    };
    let v1 = LloRegOperand::Virtual {
        id: 1,
        class: LloRegClass::Vreg,
    };
    let m0 = LloRegOperand::Virtual {
        id: 2,
        class: LloRegClass::Mreg,
    };
    let loop_ops = vec![
        LloMicroOp {
            id: 0,
            llo_opcode: LloOpcodeProto::OpcodeDmaHbmToVmem,
            tpu_opcode: TpuOpCode::OutboundDma,
            unit: LloFunctionalUnit::AsyncDma,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![LloRegOperand::Virtual {
                id: 3,
                class: LloRegClass::SyncFlag,
            }],
            uses: vec![v0],
            imm_value: 1,
            latency_cycles: 6,
            memory_space: 1,
            hlo_source_name: String::from("dma0"),
        },
        LloMicroOp {
            id: 1,
            llo_opcode: LloOpcodeProto::OpcodeVectorPow2F32,
            tpu_opcode: TpuOpCode::ExpF32,
            unit: LloFunctionalUnit::VectorEup,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![v1],
            uses: vec![v0],
            imm_value: 0,
            latency_cycles: 4,
            memory_space: 1,
            hlo_source_name: String::from("eup1"),
        },
        LloMicroOp {
            id: 2,
            llo_opcode: LloOpcodeProto::OpcodeVectorPermute,
            tpu_opcode: TpuOpCode::Transpose,
            unit: LloFunctionalUnit::CrossLaneXlu0,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![v1],
            uses: vec![v1],
            imm_value: 0,
            latency_cycles: 4,
            memory_space: 1,
            hlo_source_name: String::from("xlu2"),
        },
        LloMicroOp {
            id: 3,
            llo_opcode: LloOpcodeProto::OpcodeVectorMatmul,
            tpu_opcode: TpuOpCode::DotGeneralF32,
            unit: LloFunctionalUnit::MatrixMxu0,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![m0],
            uses: vec![v1],
            imm_value: 0,
            latency_cycles: 8,
            memory_space: 1,
            hlo_source_name: String::from("mxu3"),
        },
        LloMicroOp {
            id: 4,
            llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
            tpu_opcode: TpuOpCode::AddF32,
            unit: LloFunctionalUnit::Vector0,
            element_type: ElementType::F32,
            predicate: None,
            negate_predicate: false,
            defs: vec![v0],
            uses: vec![m0],
            imm_value: 0,
            latency_cycles: 2,
            memory_space: 1,
            hlo_source_name: String::from("vec4"),
        },
        LloMicroOp {
            id: 5,
            llo_opcode: LloOpcodeProto::OpcodeScalarSyncAdd,
            tpu_opcode: TpuOpCode::AfterAll,
            unit: LloFunctionalUnit::Scalar0,
            element_type: ElementType::S32,
            predicate: None,
            negate_predicate: false,
            defs: vec![LloRegOperand::Virtual {
                id: 4,
                class: LloRegClass::Sreg,
            }],
            uses: Vec::new(),
            imm_value: 1,
            latency_cycles: 1,
            memory_space: 2,
            hlo_source_name: String::from("s5"),
        },
    ];
    let loop_blk = LloBasicBlock {
        label: String::from("pipelined_loop"),
        is_loop_body: true,
        trip_count: Some(16),
        ops: loop_ops,
    };
    let piped = pipe_v6.pipeline_loop(&loop_blk);
    assert!(piped.is_ok());
    if let Ok(pl) = piped {
        assert!(pl.stage_count >= 2);
        assert!(!pl.prolog_ops.len().eq(&0));
        assert!(!pl.kernel_ops.len().eq(&0));
        assert!(!pl.epilog_ops.len().eq(&0));
    }

    // Trigger min_ii > max_ii_cycles error
    let tiny_pipe = SwingModuloPipeliner {
        generation: TpuGeneration::V2,
        max_ii_cycles: 1,
    };
    assert!(tiny_pipe.pipeline_loop(&loop_blk).is_err());

    // Trigger MRT collision retry (two EUP ops becoming ready at cycles 0 and 1 when RecMII=1, ResMII=2 -> achieved_ii=2, both want row 0 when latency makes second op earliest=2!)
    let mrt_bump_blk = LloBasicBlock {
        label: String::from("mrt_collision"),
        is_loop_body: true,
        trip_count: Some(8),
        ops: vec![
            LloMicroOp {
                id: 0,
                llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                tpu_opcode: TpuOpCode::AddF32,
                unit: LloFunctionalUnit::Vector0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![v0],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 2,
                memory_space: 1,
                hlo_source_name: String::from("def_v0"),
            },
            LloMicroOp {
                id: 1,
                llo_opcode: LloOpcodeProto::OpcodeVectorPow2F32,
                tpu_opcode: TpuOpCode::ExpF32,
                unit: LloFunctionalUnit::VectorEup,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![v1],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("eup_a"),
            },
            LloMicroOp {
                id: 2,
                llo_opcode: LloOpcodeProto::OpcodeVectorLog2F32,
                tpu_opcode: TpuOpCode::Log,
                unit: LloFunctionalUnit::VectorEup,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![v1],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("eup_b"),
            },
            LloMicroOp {
                id: 3,
                llo_opcode: LloOpcodeProto::OpcodeVectorTanhF32,
                tpu_opcode: TpuOpCode::TanhF32,
                unit: LloFunctionalUnit::VectorEup,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![v1],
                uses: vec![v0],
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("eup_c"),
            },
        ],
    };
    // Note: 3 EUP ops -> ResMII = 3; eup_a @ 0 (row 0), eup_b @ 1 (row 1), eup_c earliest=2 (row 2) -> fits;
    // With 2 EUP ops where eup_a @ 0 and eup_b earliest=2 on II=2, delta=0 (row 0) collides, delta=1 (row 1) succeeds;
    // With 3 ops in same resource where two are pinned to row 0 & row 1 and third has earliest=2 on II=2... wait: 3 ops -> ResMII=3!
    // How can MRT fail at `achieved_ii`? Two ops of group 1 (`Vector`, cap=2 on V6e -> ResMII=1!Wait: on V6e, 2 Vector ops have cap=2 so ResMII=1, and 1 EUP op @0 + 1 EUP op? No, 2 EUP ops -> ResMII=2).
    // Wait: what if `loop_blk` has 2 EUP ops on II=2? With cap=1 and `for delta in 0..achieved_ii`, there are `achieved_ii` distinct modulo rows, and if total ops in that group <= `achieved_ii * cap`, by Pigeonhole Principle at least one `delta in 0..achieved_ii` ALWAYS has `used < cap`!
    assert!(pipe_v6.pipeline_loop(&mrt_bump_blk).is_ok());

    // 2. LloRegisterAllocator: zero-capacity error + VMEM & SMEM spilling + interval expiration
    let zero_alloc = LloRegisterAllocator::with_capacities(
        TpuGeneration::V4,
        LloBankCapacities {
            sregs: 0,
            vregs: 4,
            mregs: 2,
            pregs: 2,
            sync_flags: 2,
        },
    );
    let mut dummy_ir = LloIr::new("z", TpuGeneration::V4);
    assert!(zero_alloc.allocate(&mut dummy_ir).is_err());

    let default_alloc = LloRegisterAllocator::new(TpuGeneration::V5p);
    let mut ok_ir = LloIr::new("ok", TpuGeneration::V5p);
    assert!(default_alloc.allocate(&mut ok_ir).is_ok());

    // Tight capacities (1 or 2 per bank) to trigger BOTH VMEM spills (Vreg) and SMEM spills (Sreg) AND interval expiration
    let tight_alloc = LloRegisterAllocator::with_capacities(
        TpuGeneration::V4,
        LloBankCapacities {
            sregs: 1,
            vregs: 2,
            mregs: 2,
            pregs: 2,
            sync_flags: 2,
        },
    );
    let sv0 = LloRegOperand::Virtual {
        id: 10,
        class: LloRegClass::Sreg,
    };
    let sv1 = LloRegOperand::Virtual {
        id: 11,
        class: LloRegClass::Sreg,
    };
    let vv0 = LloRegOperand::Virtual {
        id: 20,
        class: LloRegClass::Vreg,
    };
    let vv1 = LloRegOperand::Virtual {
        id: 21,
        class: LloRegClass::Vreg,
    };
    let vv2 = LloRegOperand::Virtual {
        id: 22,
        class: LloRegClass::Vreg,
    };
    let mut spill_ir = LloIr {
        module_name: String::from("spill_kernel"),
        generation: TpuGeneration::V4,
        next_vreg_id: 30,
        blocks: vec![LloBasicBlock {
            label: String::from("entry"),
            is_loop_body: false,
            trip_count: None,
            ops: vec![
                LloMicroOp {
                    id: 0,
                    llo_opcode: LloOpcodeProto::OpcodeScalarLoad,
                    tpu_opcode: TpuOpCode::Identity,
                    unit: LloFunctionalUnit::Scalar0,
                    element_type: ElementType::S32,
                    predicate: Some(PregIndex(0)),
                    negate_predicate: false,
                    defs: vec![sv0],
                    uses: vec![LloRegOperand::Immediate(0)],
                    imm_value: 0,
                    latency_cycles: 1,
                    memory_space: 2,
                    hlo_source_name: String::from("s_def0"),
                },
                LloMicroOp {
                    id: 1,
                    llo_opcode: LloOpcodeProto::OpcodeScalarLoad,
                    tpu_opcode: TpuOpCode::Identity,
                    unit: LloFunctionalUnit::Scalar1,
                    element_type: ElementType::S32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![sv1],
                    uses: vec![sv0],
                    imm_value: 8,
                    latency_cycles: 1,
                    memory_space: 2,
                    hlo_source_name: String::from("s_def1"),
                },
                LloMicroOp {
                    id: 2,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![vv0],
                    uses: vec![sv1],
                    imm_value: 0,
                    latency_cycles: 2,
                    memory_space: 1,
                    hlo_source_name: String::from("v_def0"),
                },
                LloMicroOp {
                    id: 3,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector1,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![vv1],
                    uses: Vec::new(),
                    imm_value: 0,
                    latency_cycles: 2,
                    memory_space: 1,
                    hlo_source_name: String::from("v_def1"),
                },
                LloMicroOp {
                    id: 4,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![vv2],
                    uses: vec![vv0, vv1],
                    imm_value: 0,
                    latency_cycles: 24,
                    memory_space: 1,
                    hlo_source_name: String::from("v_use_both"),
                },
                LloMicroOp {
                    id: 5,
                    llo_opcode: LloOpcodeProto::OpcodeVectorAddF32,
                    tpu_opcode: TpuOpCode::AddF32,
                    unit: LloFunctionalUnit::Vector0,
                    element_type: ElementType::F32,
                    predicate: None,
                    negate_predicate: false,
                    defs: vec![LloRegOperand::PhysicalMreg(MatmulAccIndex(0))],
                    uses: vec![
                        vv2,
                        LloRegOperand::PhysicalPred(PregIndex(1)),
                        LloRegOperand::PhysicalSyncFlag(SyncFlagId(2)),
                    ],
                    imm_value: 0,
                    latency_cycles: 2,
                    memory_space: 1,
                    hlo_source_name: String::from("after_long_gap"),
                },
            ],
        }],
    };
    let alloc_proto = tight_alloc.allocate(&mut spill_ir);
    assert!(alloc_proto.is_ok());
    if let Ok(ap) = alloc_proto {
        assert!(!ap.spill_slots.len().eq(&0));
    }

    // 3. LloVliwBundlePacker: empty IR + full multi-slot overflow & >15-cycle NOP stall compression
    let v6_packer = LloVliwBundlePacker::new(TpuGeneration::V6e);
    let empty_packed = v6_packer.pack_ir(&LloIr::new("empty", TpuGeneration::V6e));
    assert_eq!(empty_packed.bundles.len(), 1);

    // Add 3 scalar, 3 vector, 3 MXU, 2 XLU, 2 DMA ops at same earliest cycle to exercise S0->S1->overflow, V0->V1->overflow, M0->M1->overflow, X0->overflow, D0->overflow!
    if let Some(b0) = spill_ir.blocks.first_mut() {
        b0.ops.extend([
            LloMicroOp {
                id: 20,
                llo_opcode: LloOpcodeProto::OpcodeScalarLoad,
                tpu_opcode: TpuOpCode::Identity,
                unit: LloFunctionalUnit::Scalar0,
                element_type: ElementType::S32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::Virtual {
                    id: 99,
                    class: LloRegClass::Sreg,
                }],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 2,
                hlo_source_name: String::from("s_a"),
            },
            LloMicroOp {
                id: 21,
                llo_opcode: LloOpcodeProto::OpcodeScalarLoad,
                tpu_opcode: TpuOpCode::Identity,
                unit: LloFunctionalUnit::Scalar1,
                element_type: ElementType::S32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalSreg(SregIndex(2))],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 2,
                hlo_source_name: String::from("s_b"),
            },
            LloMicroOp {
                id: 22,
                llo_opcode: LloOpcodeProto::OpcodeScalarLoad,
                tpu_opcode: TpuOpCode::Identity,
                unit: LloFunctionalUnit::Scalar0,
                element_type: ElementType::S32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalSreg(SregIndex(3))],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 2,
                hlo_source_name: String::from("s_c"),
            },
            LloMicroOp {
                id: 23,
                llo_opcode: LloOpcodeProto::OpcodeVectorMatmul,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit: LloFunctionalUnit::MatrixMxu0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalMreg(MatmulAccIndex(1))],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("m_a"),
            },
            LloMicroOp {
                id: 24,
                llo_opcode: LloOpcodeProto::OpcodeVectorMatmul,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit: LloFunctionalUnit::MatrixMxu1,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalMreg(MatmulAccIndex(2))],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("m_b"),
            },
            LloMicroOp {
                id: 25,
                llo_opcode: LloOpcodeProto::OpcodeVectorMatmul,
                tpu_opcode: TpuOpCode::DotGeneralF32,
                unit: LloFunctionalUnit::MatrixMxu2,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalMreg(MatmulAccIndex(3))],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("m_c"),
            },
            LloMicroOp {
                id: 26,
                llo_opcode: LloOpcodeProto::OpcodeVectorPermute,
                tpu_opcode: TpuOpCode::Transpose,
                unit: LloFunctionalUnit::CrossLaneXlu0,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalPred(PregIndex(3))],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("x_a"),
            },
            LloMicroOp {
                id: 27,
                llo_opcode: LloOpcodeProto::OpcodeVectorPermute,
                tpu_opcode: TpuOpCode::Transpose,
                unit: LloFunctionalUnit::CrossLaneXlu1,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalPred(PregIndex(4))],
                uses: Vec::new(),
                imm_value: 0,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("x_b"),
            },
            LloMicroOp {
                id: 28,
                llo_opcode: LloOpcodeProto::OpcodeDmaHbmToVmem,
                tpu_opcode: TpuOpCode::OutboundDma,
                unit: LloFunctionalUnit::AsyncDma,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalSyncFlag(SyncFlagId(5))],
                uses: Vec::new(),
                imm_value: 5,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("d_a"),
            },
            LloMicroOp {
                id: 29,
                llo_opcode: LloOpcodeProto::OpcodeDmaHbmToVmem,
                tpu_opcode: TpuOpCode::OutboundDma,
                unit: LloFunctionalUnit::AsyncDma,
                element_type: ElementType::F32,
                predicate: None,
                negate_predicate: false,
                defs: vec![LloRegOperand::PhysicalSyncFlag(SyncFlagId(6))],
                uses: Vec::new(),
                imm_value: 6,
                latency_cycles: 1,
                memory_space: 1,
                hlo_source_name: String::from("d_b"),
            },
        ]);
    }
    let res_v6 = v6_packer.pack_ir(&spill_ir);
    assert!(res_v6.bundles.len() >= 4);
    assert!(!res_v6.packer_infos.len().eq(&0));

    let v2_packer = LloVliwBundlePacker::new(TpuGeneration::V2);
    let res_v2 = v2_packer.pack_ir(&spill_ir);
    assert!(res_v2.bundles.len() >= res_v6.bundles.len());
}
