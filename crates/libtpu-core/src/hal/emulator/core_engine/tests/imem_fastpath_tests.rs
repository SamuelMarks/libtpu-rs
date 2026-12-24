//! `PeriodicHbmSlab` windowing, periodic elementwise fast-path, and `SparseCore` bitstream tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::compiler::isa::encode_bundle_for_generation;
use crate::compiler::sparsecore::{SparseCoreSubcoreKind, SparseCoreV3Instruction};

/// Exercises [`PeriodicHbmSlab`] (`byte_len`, `fill_byte_window`, `materialize_vec`) and [`SparseHbmStore`] periodic slab eviction, materialization, `exact_periodic_slab`,
///
/// `read_bytes`, and `read_into` boundary-crossing paths.
#[test]
#[allow(clippy::too_many_lines)]
fn test_periodic_hbm_slab_and_store_windows() {
    let empty_slab = PeriodicHbmSlab {
        elem_count: 0,
        elem_bytes: 4,
        period_elems: 0,
        root_is_f32: false,
        period_bytes: Vec::new(),
    };
    assert_eq!(empty_slab.byte_len(), 0);
    assert_eq!(empty_slab.materialize_vec(), Vec::<u8>::new());

    let mut empty_dst: [u8; 0] = [];
    empty_slab.fill_byte_window(0, &mut empty_dst);

    // Tiled `period_elems = 3, elem_bytes = 4` (`tile_len = 12`) across `4 MiB` (`2` worker stripes, `2_097_152 % 12 == 8 > 0`)
    let tiled_slab = PeriodicHbmSlab {
        elem_count: 1_048_576,
        elem_bytes: 4,
        period_elems: 3,
        root_is_f32: false,
        period_bytes: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    };
    let mut win = [0_u8; 16];
    tiled_slab.fill_byte_window(5, &mut win);
    assert_eq!(win.first().copied(), Some(6));
    let mat_tiled = tiled_slab.materialize_vec();
    assert_eq!(mat_tiled.len(), 4_194_304);
    assert_eq!(mat_tiled.get(2_097_152).copied(), Some(9));

    // `period_elems > 0` with empty `period_bytes` (`root_is_f32 = false`) + `period_elems == 0` (`root_is_f32 = true`)
    let s32_iota_deg = PeriodicHbmSlab {
        elem_count: 8,
        elem_bytes: 4,
        period_elems: 1,
        root_is_f32: false,
        period_bytes: Vec::new(),
    };
    let mut deg_win = [0_u8; 8];
    s32_iota_deg.fill_byte_window(0, &mut deg_win);
    assert_eq!(deg_win, [0, 0, 0, 0, 1, 0, 0, 0]);
    assert_eq!(s32_iota_deg.materialize_vec().len(), 32);

    let f32_iota_slab = PeriodicHbmSlab {
        elem_count: 8,
        elem_bytes: 4,
        period_elems: 0,
        root_is_f32: true,
        period_bytes: Vec::new(),
    };
    let mut f32_win = [0_u8; 8];
    f32_iota_slab.fill_byte_window(0, &mut f32_win);
    assert_eq!(f32_win.get(4..8), Some(&1.0_f32.to_le_bytes()[..]));
    assert_eq!(f32_iota_slab.materialize_vec().len(), 32);

    // `SparseHbmStore` periodic slab insertion, page cleanup, exact/partial eviction, and boundary reads
    let mut store = SparseHbmStore::new();
    store.insert_periodic_slab(0x1000_0000, empty_slab);
    store.write_bytes(0x1000_1000, &[0xEE_u8; 16]);
    let p64k = PeriodicHbmSlab {
        elem_count: 16_384,
        elem_bytes: 4,
        period_elems: 1,
        root_is_f32: false,
        period_bytes: vec![0xAA, 0xBB, 0xCC, 0xDD],
    };
    store.insert_periodic_slab(0x1000_0000, p64k.clone());
    store.insert_periodic_slab(0x2000_0000, p64k.clone());

    // `exact_periodic_slab` miss vs hit + `read_bytes` exact hit
    assert!(store.exact_periodic_slab(0x1000_0000, 16).is_none());
    assert_eq!(store.read_bytes(0x1000_0000, 65_536).len(), 65_536);

    // `read_into`: inside periodic slab, crossing end of predecessor, after predecessor, and before first crossing into it
    let mut inside = [0_u8; 4];
    store.read_into(0x1000_0004, &mut inside);
    assert_eq!(inside, [0xAA, 0xBB, 0xCC, 0xDD]);

    let mut cross_end = vec![0_u8; 65_536];
    store.read_into(0x1000_8000, &mut cross_end);
    assert_eq!(cross_end.first().copied(), Some(0xAA));
    assert_eq!(cross_end.last().copied(), Some(0));

    let mut gap_buf = [0_u8; 16];
    store.read_into(0x1500_0000, &mut gap_buf);
    assert_eq!(gap_buf, [0_u8; 16]);

    let mut cross_start = vec![0_u8; 8192];
    store.read_into(0x0FFF_F000, &mut cross_start);
    assert_eq!(cross_start.first().copied(), Some(0));
    assert_eq!(cross_start.get(4096).copied(), Some(0xAA));

    // `evict_covered_periodic_slabs` (`range_start >= range_end` + exact covered eviction) & `materialize_*`
    store.evict_covered_periodic_slabs(0x1000_0000, 0x1000_0000);
    let p128k = PeriodicHbmSlab {
        elem_count: 32_768,
        ..p64k
    };
    store.insert_periodic_slab(0x1000_0000, p128k);

    store.materialize_overlapping_periodic_slabs(0x1000_0000, 0x1000_0000);
    store.materialize_overlapping_periodic_slabs(0x0800_0000, 0x0900_0000);
    store.materialize_overlapping_periodic_slabs(0x1500_0000, 0x1501_0000);
    store.materialize_overlapping_periodic_slabs(0x1001_0000, 0x1003_0000);
    store.materialize_periodic_inputs(&[(0, 16), (0x2000_0000, 0), (0x2000_0000, 4096)]);
    assert!(store.periodic_slabs.is_empty());
}

/// Exercises `is_pure_periodic_elementwise_program`, `resize_periodic_program`, `decode_positive_divisor_scalar`, `trace_positive_constant_divisor`,
///
/// and `extract_positive_rem_divisor` across all branch arms.
#[test]
#[allow(clippy::too_many_lines)]
fn test_periodic_elementwise_classifiers_and_divisor_tracers() -> LibTpuResult<()> {
    use crate::compiler::{
        FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction, FusedOperandSource,
        InstructionAttrs, TpuInstructionBundle, TpuOpCode,
    };
    use crate::types::{FusionKind, FusionRegionId, Shape};

    let base = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<16xf32>) -> tensor<16xf32> { return %x : tensor<16xf32> } }",
            &[],
        )?;
    let sh_1 = Shape::new(ElementType::F32, vec![1], None, None)?;
    let sh_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
    let sh_16 = Shape::new(ElementType::F32, vec![16], None, None)?;
    let sh_1_s32 = Shape::new(ElementType::S32, vec![1], None, None)?;

    let mk_b = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
        pc_offset: 0,
        opcode,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs,
    };

    // 1. `is_pure_periodic_elementwise_program`
    let mut p_empty = base.clone();
    p_empty.instruction_bundles.clear();
    assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_empty, 16));

    let mut p_two_outs = base.clone();
    p_two_outs.output_shapes = vec![sh_16.clone(), sh_16.clone()];
    assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_two_outs, 16));

    for bad_attrs in [
        InstructionAttrs {
            extra_output_shapes: vec![sh_1.clone()],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            sub_computations: vec![Vec::new()],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            reduce_dims: vec![0],
            ..InstructionAttrs::default()
        },
        InstructionAttrs {
            input_shapes: vec![sh_2],
            ..InstructionAttrs::default()
        },
    ] {
        let mut p = base.clone();
        p.instruction_bundles = vec![mk_b(TpuOpCode::AddF32, bad_attrs)];
        assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p, 16));
    }

    let mut p_bcast_bad_dims = base.clone();
    p_bcast_bad_dims.instruction_bundles = vec![mk_b(
        TpuOpCode::BroadcastInDim,
        InstructionAttrs {
            broadcast_dims: vec![0],
            input_shapes: vec![sh_1.clone()],
            output_shape: Some(sh_16.clone()),
            ..InstructionAttrs::default()
        },
    )];
    assert!(
        !ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_bcast_bad_dims, 16)
    );

    let mut p_bcast_bad_in = base.clone();
    p_bcast_bad_in.instruction_bundles = vec![mk_b(
        TpuOpCode::BroadcastInDim,
        InstructionAttrs {
            input_shapes: vec![sh_16.clone()],
            output_shape: Some(sh_16.clone()),
            ..InstructionAttrs::default()
        },
    )];
    assert!(
        !ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_bcast_bad_in, 16)
    );

    let mk_dag = |out_elems: usize, strides: Vec<FusedExternalInputStride>| {
        Some(FusedElementwiseDag {
            kind: FusionKind::LoopElementwise,
            region_id: FusionRegionId(0),
            output_elems: out_elems,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: strides,
            ops: Vec::new(),
        })
    };
    for bad_dag in [
        mk_dag(8, vec![FusedExternalInputStride::contiguous(16)]),
        mk_dag(
            16,
            vec![FusedExternalInputStride {
                repeat_inner: 2,
                mod_len: 2,
            }],
        ),
        mk_dag(
            16,
            vec![FusedExternalInputStride {
                repeat_inner: 1,
                mod_len: 2,
            }],
        ),
    ] {
        let mut p = base.clone();
        p.instruction_bundles = vec![mk_b(
            TpuOpCode::FusedElementwise,
            InstructionAttrs {
                fused_dag: bad_dag,
                ..InstructionAttrs::default()
            },
        )];
        assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p, 16));
    }

    let mut p_dot = base.clone();
    p_dot.instruction_bundles = vec![mk_b(TpuOpCode::DotGeneralF32, InstructionAttrs::default())];
    assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_dot, 16));

    let mut p_good = base.clone();
    p_good.parameter_shapes = vec![sh_16.clone(), sh_1.clone()];
    p_good.instruction_bundles = vec![
        mk_b(TpuOpCode::OutboundDma, InstructionAttrs::default()),
        mk_b(
            TpuOpCode::Clamp,
            InstructionAttrs {
                input_shapes: vec![sh_1.clone(), sh_16.clone()],
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                input_shapes: vec![sh_1],
                output_shape: Some(sh_16.clone()),
                ..InstructionAttrs::default()
            },
        ),
        mk_b(
            TpuOpCode::FusedElementwise,
            InstructionAttrs {
                output_shape: Some(sh_16.clone()),
                fused_dag: mk_dag(
                    16,
                    vec![
                        FusedExternalInputStride {
                            repeat_inner: 16,
                            mod_len: 1,
                        },
                        FusedExternalInputStride {
                            repeat_inner: 1,
                            mod_len: 16,
                        },
                    ],
                ),
                ..InstructionAttrs::default()
            },
        ),
    ];
    assert!(ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_good, 16));

    // 2. `resize_periodic_program` across all 4 `external_strides` branches
    let mut p_resize = p_good;
    p_resize.instruction_bundles.push(mk_b(
        TpuOpCode::FusedElementwise,
        InstructionAttrs {
            fused_dag: mk_dag(
                16,
                vec![
                    FusedExternalInputStride {
                        repeat_inner: 1,
                        mod_len: 16,
                    },
                    FusedExternalInputStride {
                        repeat_inner: 1,
                        mod_len: 1,
                    },
                    FusedExternalInputStride {
                        repeat_inner: 16,
                        mod_len: 1,
                    },
                    FusedExternalInputStride {
                        repeat_inner: 2,
                        mod_len: 2,
                    },
                ],
            ),
            ..InstructionAttrs::default()
        },
    ));
    let mini = ArchitecturalBitStreamEngine::resize_periodic_program(&p_resize, 16, 4);
    assert_eq!(
        mini.output_shapes.first().map(Shape::element_count),
        Some(4)
    );

    // 3. `decode_positive_divisor_scalar`
    assert_eq!(
        ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(ElementType::S32, &[1, 2]),
        None
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
            ElementType::S32,
            &0_i32.to_le_bytes()
        ),
        None
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
            ElementType::S32,
            &16_i32.to_le_bytes()
        ),
        Some(16)
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
            ElementType::Bf16,
            &[0, 0, 0, 0]
        ),
        None
    );
    for bad_f in [f32::NAN, 0.0_f32, 2.5_f32] {
        assert_eq!(
            ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
                ElementType::F32,
                &bad_f.to_le_bytes()
            ),
            None
        );
    }
    assert_eq!(
        ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
            ElementType::F32,
            &64.0_f32.to_le_bytes()
        ),
        Some(64)
    );

    // 4. `trace_positive_constant_divisor`
    let mut p_trace = base;
    p_trace.parameter_shapes = vec![sh_1_s32.clone(), sh_16];
    p_trace.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::OutboundDma,
            operand_slots: vec![0],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Constant,
            operand_slots: Vec::new(),
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                constant_bytes: 32_i32.to_le_bytes().to_vec(),
                output_shape: Some(sh_1_s32),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Select,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Select,
            operand_slots: vec![0, 1],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![6],
            output_slot: 6,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        },
    ];
    assert_eq!(
        ArchitecturalBitStreamEngine::trace_positive_constant_divisor(&p_trace, 0, &[]),
        None
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::trace_positive_constant_divisor(
            &p_trace,
            0,
            &[Vec::new(), Vec::new()]
        ),
        None
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::trace_positive_constant_divisor(
            &p_trace,
            1,
            &[Vec::new(), vec![1, 0, 0, 0]]
        ),
        None
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::trace_positive_constant_divisor(
            &p_trace,
            0,
            &[12_i32.to_le_bytes().to_vec(), Vec::new()]
        ),
        Some(12)
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::trace_positive_constant_divisor(&p_trace, 4, &[]),
        Some(32)
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::trace_positive_constant_divisor(&p_trace, 5, &[]),
        None
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::trace_positive_constant_divisor(&p_trace, 6, &[]),
        None
    );

    // 5. `extract_positive_rem_divisor`
    let mk_micro = |opcode: TpuOpCode, src0: FusedOperandSource, src1: FusedOperandSource| {
        FusedMicroInstruction {
            opcode,
            dst_reg: 0,
            src0,
            src1,
            src2: FusedOperandSource::LocalReg(0),
            cmp_dir: 0,
        }
    };
    let mut p_rem = p_trace.clone();
    p_rem.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Rem,
        operand_slots: vec![99, 2],
        output_slot: 7,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    });
    p_rem.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::FusedElementwise,
        operand_slots: vec![0, 2],
        output_slot: 8,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    });
    p_rem.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::FusedElementwise,
        operand_slots: vec![0, 2],
        output_slot: 9,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            fused_dag: Some(FusedElementwiseDag {
                kind: FusionKind::LoopElementwise,
                region_id: FusionRegionId(1),
                output_elems: 16,
                num_local_regs: 1,
                output_reg: 0,
                external_strides: Vec::new(),
                ops: vec![
                    mk_micro(
                        TpuOpCode::AddF32,
                        FusedOperandSource::ExternalInput(0),
                        FusedOperandSource::LocalReg(0),
                    ),
                    mk_micro(
                        TpuOpCode::Rem,
                        FusedOperandSource::LocalReg(0),
                        FusedOperandSource::LocalReg(0),
                    ),
                    mk_micro(
                        TpuOpCode::Rem,
                        FusedOperandSource::ExternalInput(1),
                        FusedOperandSource::LocalReg(0),
                    ),
                    mk_micro(
                        TpuOpCode::Rem,
                        FusedOperandSource::ExternalInput(0),
                        FusedOperandSource::LocalReg(0),
                    ),
                    mk_micro(
                        TpuOpCode::Rem,
                        FusedOperandSource::ExternalInput(0),
                        FusedOperandSource::from_const_f32(f32::NAN),
                    ),
                    mk_micro(
                        TpuOpCode::Rem,
                        FusedOperandSource::ExternalInput(0),
                        FusedOperandSource::from_const_f32(0.0),
                    ),
                    mk_micro(
                        TpuOpCode::Rem,
                        FusedOperandSource::ExternalInput(0),
                        FusedOperandSource::from_const_f32(3.5),
                    ),
                    mk_micro(
                        TpuOpCode::Rem,
                        FusedOperandSource::ExternalInput(0),
                        FusedOperandSource::from_const_f32(16.0),
                    ),
                ],
            }),
            ..InstructionAttrs::default()
        },
    });
    assert_eq!(
        ArchitecturalBitStreamEngine::extract_positive_rem_divisor(&p_rem, 0, &[]),
        Some(16)
    );

    let mut p_rem_ext = p_trace.clone();
    p_rem_ext.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::FusedElementwise,
        operand_slots: vec![0, 2],
        output_slot: 7,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            fused_dag: Some(FusedElementwiseDag {
                kind: FusionKind::LoopElementwise,
                region_id: FusionRegionId(2),
                output_elems: 16,
                num_local_regs: 1,
                output_reg: 0,
                external_strides: Vec::new(),
                ops: vec![mk_micro(
                    TpuOpCode::Rem,
                    FusedOperandSource::ExternalInput(0),
                    FusedOperandSource::ExternalInput(1),
                )],
            }),
            ..InstructionAttrs::default()
        },
    });
    assert_eq!(
        ArchitecturalBitStreamEngine::extract_positive_rem_divisor(&p_rem_ext, 0, &[]),
        Some(32)
    );
    assert_eq!(
        ArchitecturalBitStreamEngine::extract_positive_rem_divisor(&p_trace, 0, &[]),
        None
    );

    let mut p_rem_direct = p_trace;
    p_rem_direct.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Rem,
        operand_slots: vec![0, 2],
        output_slot: 7,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    });
    assert_eq!(
        ArchitecturalBitStreamEngine::extract_positive_rem_divisor(&p_rem_direct, 0, &[]),
        Some(32)
    );
    Ok(())
}

/// Exercises `try_step_periodic_hbm_slab` across all 0-input (`Iota` + scalar splat) and periodic-input (`Rem` + elementwise follow-ups) branches,
///
/// plus `execute_from_hbm` periodic fast-return and `TpuGeneration::V6e` `SparseCore` `.rodata` branches.
#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_try_step_periodic_hbm_slab_and_v6e_sparsecore_branches() -> LibTpuResult<()> {
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
    use crate::types::Shape;

    let base = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main() -> tensor<4194304xi32> { %0 = stablehlo.iota dim = 0 : tensor<4194304xi32> return %0 : tensor<4194304xi32> } }",
            &[],
        )?;
    let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
    let sh_4m_s32 = Shape::new(ElementType::S32, vec![4_194_304], None, None)?;
    let sh_4m_f32 = Shape::new(ElementType::F32, vec![4_194_304], None, None)?;
    let sh_8m_bf16 = Shape::new(ElementType::Bf16, vec![8_388_608], None, None)?;
    let sh_1_f32 = Shape::new(ElementType::F32, vec![1], None, None)?;
    let sh_1_bf16 = Shape::new(ElementType::Bf16, vec![1], None, None)?;
    let sh_2_f32 = Shape::new(ElementType::F32, vec![2], None, None)?;

    // 1. Output descriptor & shape guards
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &base,
        &[],
        &[]
    ));
    let mut p_no_out_sh = base.clone();
    p_no_out_sh.output_shapes.clear();
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_no_out_sh,
        &[],
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));
    for bad_out in [
        (0_u64, MIN_PERIODIC_SLAB_BYTES),
        (0x1000_0000, 4096),
        (0x1000_0001, MIN_PERIODIC_SLAB_BYTES),
        (0x1000_0000, MIN_PERIODIC_SLAB_BYTES + 16),
    ] {
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &base,
            &[],
            &[bad_out]
        ));
    }
    for bad_sh in [
        Shape::new(ElementType::F64, vec![2_097_152], None, None)?,
        Shape::new(ElementType::F32, vec![0], None, None)?,
        Shape::new(ElementType::F32, vec![4], None, None)?,
    ] {
        let mut p = base.clone();
        p.output_shapes = vec![bad_sh];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p,
            &[],
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));
    }

    // 2. 0-input `Iota` guards (`>1` compute bundles, `Bf16` iota, `> i32::MAX` elems, 2D `iota_dim = 0` & `1`)
    let mut p_two_b = base.clone();
    p_two_b.instruction_bundles.push(TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: Vec::new(),
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    });
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_two_b,
        &[],
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let mut p_bf16_iota = base.clone();
    p_bf16_iota.output_shapes = vec![sh_8m_bf16.clone()];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_bf16_iota,
        &[],
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let huge_elems = 2_147_483_648_usize;
    let mut p_i32_overflow = base.clone();
    p_i32_overflow.output_shapes = vec![Shape::new(
        ElementType::S32,
        vec![2_147_483_648],
        None,
        None,
    )?];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_i32_overflow,
        &[],
        &[(0x1000_0000, huge_elems * 4)]
    ));

    for dim in [0_usize, 1_usize] {
        let mut p_2d_iota = base.clone();
        p_2d_iota.output_shapes = vec![Shape::new(
            ElementType::S32,
            vec![2, 2_097_152],
            None,
            None,
        )?];
        p_2d_iota.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::OutboundDma,
                operand_slots: Vec::new(),
                output_slot: 0,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Iota,
                operand_slots: Vec::new(),
                output_slot: 0,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    iota_dim: dim,
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_2d_iota,
            &[],
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));
    }

    // Valid 0-input `F32` `Iota` + 0-input `[OutboundDma]` (`tile.len() != out_elem_bytes`) + `F32` & `Bf16` scalar splats
    let mut p_f32_iota = base.clone();
    p_f32_iota.output_shapes = vec![sh_4m_f32.clone()];
    assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_f32_iota,
        &[],
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let mut p_dma_only = base.clone();
    p_dma_only.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::OutboundDma,
        operand_slots: Vec::new(),
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    }];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_dma_only,
        &[],
        &[(0x1100_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let mut p_single_non_iota = base.clone();
    p_single_non_iota.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: Vec::new(),
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    }];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_single_non_iota,
        &[],
        &[(0x1100_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    for (out_addr, c_bytes, sh_1, sh_full) in [
        (
            0x1100_0000_u64,
            3.25_f32.to_le_bytes().to_vec(),
            sh_1_f32.clone(),
            sh_4m_f32.clone(),
        ),
        (
            0x1300_0000_u64,
            vec![0x00, 0x40],
            sh_1_bf16,
            sh_8m_bf16.clone(),
        ),
    ] {
        let mut p_splat = base.clone();
        p_splat.parameter_shapes.clear();
        p_splat.output_shapes = vec![sh_full.clone()];
        p_splat.output_slots = vec![1];
        p_splat.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 0,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: c_bytes,
                    output_shape: Some(sh_1.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_1],
                    output_shape: Some(sh_full),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_splat,
            &[],
            &[(out_addr, MIN_PERIODIC_SLAB_BYTES)]
        ));
    }

    // 3. Periodic-input guards and end-to-end `Rem` + `Convert(F32 -> Bf16)` steps
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &base,
        &[(0x1000_0000, 4); 9],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &base,
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let mut p_non_ew = base.clone();
    p_non_ew.parameter_shapes = vec![sh_4m_s32.clone()];
    p_non_ew.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::DotGeneralF32,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    }];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_non_ew,
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let mut p_id = base.clone();
    p_id.parameter_shapes = vec![sh_4m_f32.clone()];
    p_id.output_shapes = vec![sh_4m_f32.clone()];
    p_id.output_slots = vec![1];
    p_id.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Identity,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    }];
    // Missing periodic slab, wrong `in_len`, wrong `ps.elem_count`, and unreduced `period_elems == 0` without `Rem`
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_id,
        &[(0x7777_0000, MIN_PERIODIC_SLAB_BYTES)],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_id,
        &[(0x1000_0000, 4096)],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));
    hbm.lock().insert_periodic_slab(
        0x1500_0000,
        PeriodicHbmSlab {
            elem_count: 8_388_608,
            elem_bytes: 2,
            period_elems: 1,
            root_is_f32: false,
            period_bytes: vec![0, 0],
        },
    );
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_id,
        &[(0x1500_0000, MIN_PERIODIC_SLAB_BYTES)],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_id,
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    // Duplicate periodic inputs, `p_elems == 2`, scalar `in_addr == 0` / `in_len == 0`, and scalar-only parameter
    let mut p_two_per = p_id.clone();
    p_two_per.parameter_shapes = vec![sh_4m_f32.clone(), sh_4m_f32.clone()];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_two_per,
        &[
            (0x1000_0000, MIN_PERIODIC_SLAB_BYTES),
            (0x1000_0000, MIN_PERIODIC_SLAB_BYTES)
        ],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let mut p_bad_p2 = p_id.clone();
    p_bad_p2.parameter_shapes = vec![sh_4m_f32.clone(), sh_2_f32];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_bad_p2,
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES), (0x1200_0000, 8)],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let mut p_with_scalar = p_id.clone();
    p_with_scalar.parameter_shapes = vec![sh_4m_f32.clone(), sh_1_f32.clone()];
    for bad_sc in [(0_u64, 4_usize), (0x1200_0000, 0)] {
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_with_scalar,
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES), bad_sc],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));
    }

    let mut p_scalar_only = p_id.clone();
    p_scalar_only.parameter_shapes = vec![sh_1_f32.clone()];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_scalar_only,
        &[(0x1200_0000, 4)],
        &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    // `in_slab.root_is_f32 && elem_count > 16_777_216` precision guard (zero heap allocation)
    let over_f32_elems = 16_778_240_usize;
    let sh_over_f32 = Shape::new(ElementType::F32, vec![16_778_240], None, None)?;
    hbm.lock().insert_periodic_slab(
        0x1600_0000,
        PeriodicHbmSlab {
            elem_count: over_f32_elems,
            elem_bytes: 4,
            period_elems: 0,
            root_is_f32: true,
            period_bytes: Vec::new(),
        },
    );
    let mut p_over_f32 = p_id.clone();
    p_over_f32.parameter_shapes = vec![sh_over_f32.clone()];
    p_over_f32.output_shapes = vec![sh_over_f32];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_over_f32,
        &[(0x1600_0000, over_f32_elems * 4)],
        &[(0x2000_0000, over_f32_elems * 4)]
    ));

    // Valid `F32` `Iota + Rem % 8.0` with 1-element scalar param (`root_is_f32 == true`)
    hbm.lock().write_bytes(0x1200_0000, &8.0_f32.to_le_bytes());
    let mut p_f32_rem = base.clone();
    p_f32_rem.parameter_shapes = vec![sh_4m_f32.clone(), sh_1_f32.clone()];
    p_f32_rem.output_shapes = vec![sh_4m_f32.clone()];
    p_f32_rem.output_slots = vec![3];
    p_f32_rem.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_1_f32],
                output_shape: Some(sh_4m_f32.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Rem,
            operand_slots: vec![0, 2],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_4m_f32.clone(), sh_4m_f32.clone()],
                output_shape: Some(sh_4m_f32),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_f32_rem,
        &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES), (0x1200_0000, 4)],
        &[(0x1700_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    // Valid `execute_from_hbm` `.rodata` `S32` `Iota` (`2669:24(T=0)`) + `S32` `Rem % 8` (`root_is_f32 == false`)
    let iota_cmem = base.serialize();
    let iota_imem = base.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
    {
        let mut g = hbm.lock();
        g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &iota_imem);
        g.write_bytes(HBM_CMEM_RODATA_BASE, &iota_cmem);
    }
    ArchitecturalBitStreamEngine::clear_program_cache();
    let mut tc = 0_u32;
    let iota_sum = {
        let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
        ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            iota_imem.len(),
            iota_cmem.len(),
            0,
            &[],
            &[(0x1800_0000, MIN_PERIODIC_SLAB_BYTES)],
            0,
            &mut tc,
        )?
    };
    assert_eq!(iota_sum.trace_records_emitted, 0);

    let sh_1_s32 = Shape::new(ElementType::S32, vec![1], None, None)?;
    hbm.lock().write_bytes(0x1200_0100, &8_i32.to_le_bytes());
    let mut p_s32_rem = base;
    p_s32_rem.parameter_shapes = vec![sh_4m_s32.clone(), sh_1_s32.clone()];
    p_s32_rem.output_shapes = vec![sh_4m_s32.clone()];
    p_s32_rem.output_slots = vec![3];
    p_s32_rem.instruction_bundles = vec![
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::BroadcastInDim,
            operand_slots: vec![1],
            output_slot: 2,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_1_s32],
                output_shape: Some(sh_4m_s32.clone()),
                ..InstructionAttrs::default()
            },
        },
        TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Rem,
            operand_slots: vec![0, 2],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_4m_s32.clone(), sh_4m_s32.clone()],
                output_shape: Some(sh_4m_s32),
                ..InstructionAttrs::default()
            },
        },
    ];
    assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_s32_rem,
        &[(0x1800_0000, MIN_PERIODIC_SLAB_BYTES), (0x1200_0100, 4)],
        &[(0x1900_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    // `period_elems > 0` (`8`): mismatched output byte width (`new_tile.len() != period * 2`) vs `Convert(F32 -> Bf16)` (`out_elem_bytes <= 2`)
    let sh_8m_f32 = Shape::new(ElementType::F32, vec![8_388_608], None, None)?;
    hbm.lock().insert_periodic_slab(
        0x1A00_0000,
        PeriodicHbmSlab {
            elem_count: 8_388_608,
            elem_bytes: 4,
            period_elems: 8,
            root_is_f32: false,
            period_bytes: vec![0_u8; 32],
        },
    );
    let mut p_mismatch_len = p_id;
    p_mismatch_len.parameter_shapes = vec![sh_8m_f32.clone()];
    p_mismatch_len.output_shapes = vec![sh_8m_bf16.clone()];
    assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_mismatch_len,
        &[(0x1A00_0000, 33_554_432)],
        &[(0x1C00_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    let mut p_conv_bf16 = p_mismatch_len;
    p_conv_bf16.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Convert,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![sh_8m_f32],
            output_shape: Some(sh_8m_bf16),
            ..InstructionAttrs::default()
        },
    }];
    assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
        &hbm,
        &p_conv_bf16,
        &[(0x1A00_0000, 33_554_432)],
        &[(0x1C00_0000, MIN_PERIODIC_SLAB_BYTES)]
    ));

    // 4. `TpuGeneration::V6e` `.rodata` + `SparseCore` (`2866:24(F=0)` fast-slot 16B V2 & `2891:28(F=0)` non-fast-slot 24B V3)
    let small_rodata = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            &[],
        )?;
    let small_cmem = small_rodata.serialize();
    let v6e_imem = encode_bundle_for_generation(TpuGeneration::V6e, &LloBundle::default());
    let sc3_inst = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tec,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        quant_mode: 0,
        vector_lanes: 16,
        spmem_offset: 0,
        hbm3e_byte_address: 0x1000_0000,
        sync_flag_id: 5,
    });
    let fast_v6e_slot = HBM_IMEM_TENSORCORE_BASE + 0x50000;
    register_resident_imem_slot_entry(fast_v6e_slot, TpuGeneration::V6e, &v6e_imem, &small_rodata);
    {
        let mut g = hbm.lock();
        g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &v6e_imem);
        g.write_bytes(HBM_CMEM_RODATA_BASE, &small_cmem);
        g.write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc3_inst);
        g.write_bytes(0x2200_0000, &[0_u8; 16]);
    }
    ArchitecturalBitStreamEngine::clear_program_cache();
    let fast_sc16 = {
        let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
        ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V6e,
            DeviceId(0),
            &hbm,
            None,
            fast_v6e_slot,
            v6e_imem.len(),
            0,
            SparseCoreV2Codec::BUNDLE_BYTES,
            &[(0x2200_0000, 16)],
            &[(0x2200_1000, 16)],
            0,
            &mut tc,
        )?
    };
    assert_eq!(fast_sc16.sc_instructions_retired, 1);

    let rodata_sc24 = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V6e,
        DeviceId(0),
        &hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        v6e_imem.len(),
        small_cmem.len(),
        SparseCoreV3Codec::BUNDLE_BYTES,
        &[(0x2200_0000, 16)],
        &[(0x2200_1000, 16)],
        0,
        &mut tc,
    )?;
    assert_eq!(rodata_sc24.sc_instructions_retired, 1);

    // Cover all `execute_from_hbm_with_cached_outputs` branches (`< HBM_SLAB_MIN_BYTES`, `>= HBM_SLAB_MIN_BYTES`,
    // `out_len > max_cached_bytes`, `out_addr == 0`, and `in_place_mask == true`)
    let (_, cached_small_hit) = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
        TpuGeneration::V6e,
        DeviceId(0),
        &hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        v6e_imem.len(),
        small_cmem.len(),
        0,
        &[(0x2200_0000, 16)],
        &[(0x2200_1000, 16), (0, 16)],
        0,
        &mut tc,
        64,
    )?;
    assert!(cached_small_hit.is_some_and(|v| {
        v.len() == 2
            && v.first().is_some_and(Option::is_some)
            && v.get(1).is_some_and(Option::is_none)
    }));

    let (_, cached_small_too_big) =
        ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
            TpuGeneration::V6e,
            DeviceId(0),
            &hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            v6e_imem.len(),
            small_cmem.len(),
            0,
            &[(0x2200_0000, 16)],
            &[(0x2200_1000, 16)],
            0,
            &mut tc,
            8,
        )?;
    assert!(cached_small_too_big.is_none());

    let slab_rodata = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<16384xf32>) -> tensor<16384xf32> { return %x : tensor<16384xf32> } }",
            &[],
        )?;
    let slab_imem = slab_rodata.relocate_generation_bitstream(
        TpuGeneration::V6e,
        &[DeviceAddress(0x2300_0000)],
        &[DeviceAddress(0x2310_0000)],
    );
    let slab_slot = HBM_IMEM_TENSORCORE_BASE + 0x9000;
    register_resident_imem_slot_entry(slab_slot, TpuGeneration::V6e, &slab_imem, &slab_rodata);
    hbm.lock()
        .write_owned_bytes(0x2300_0000, vec![0_u8; HBM_SLAB_MIN_BYTES]);
    let (_, cached_slab_hit) = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
        TpuGeneration::V6e,
        DeviceId(0),
        &hbm,
        None,
        slab_slot,
        slab_imem.len(),
        0,
        0,
        &[(0x2300_0000, HBM_SLAB_MIN_BYTES)],
        &[(0x2310_0000, HBM_SLAB_MIN_BYTES)],
        0,
        &mut tc,
        HBM_SLAB_MIN_BYTES,
    )?;
    assert!(
        cached_slab_hit.is_some_and(|v| v.len() == 1 && v.first().is_some_and(Option::is_some))
    );

    let (_, cached_slab_skip) = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
        TpuGeneration::V6e,
        DeviceId(0),
        &hbm,
        None,
        slab_slot,
        slab_imem.len(),
        0,
        0,
        &[(0x2300_0000, HBM_SLAB_MIN_BYTES)],
        &[(0x2310_0000, HBM_SLAB_MIN_BYTES)],
        0,
        &mut tc,
        16,
    )?;
    assert!(cached_slab_skip.is_none());

    // `in_place_mask == true` with `max_cached_bytes > 0`
    let mut sc_don_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%t: tensor<1024x16xf32>, %i: tensor<1xi32>, %u: tensor<1x16xf32>) -> (tensor<1024x16xf32>, tensor<1x16xf32>) { return %t, %u : tensor<1024x16xf32>, tensor<1x16xf32> } }",
            &[],
        )?;
    let tbl_sh = Shape::new(ElementType::F32, vec![1024, 16], None, None)?;
    let idx_sh = Shape::new(ElementType::S32, vec![1], None, None)?;
    let upd_sh = Shape::new(ElementType::F32, vec![1, 16], None, None)?;
    sc_don_prog.instruction_bundles = vec![TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
        operand_slots: vec![0, 1, 2],
        output_slot: 3,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            input_shapes: vec![tbl_sh.clone(), idx_sh, upd_sh.clone()],
            output_shape: Some(tbl_sh.clone()),
            sparsecore_embedding_update: Some(Box::new(
                crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr {
                    table_rows: 1024,
                    feature_width: 16,
                    scatter_overwrite: true,
                    has_probe_gather: false,
                    probe_col_start: 0,
                    probe_col_limit: 16,
                    probe_col_stride: 1,
                },
            )),
            ..InstructionAttrs::default()
        },
    }];
    sc_don_prog.output_slots = vec![3, 2];
    sc_don_prog.output_shapes = vec![tbl_sh, upd_sh];
    let sc_don_imem = sc_don_prog.relocate_generation_bitstream(TpuGeneration::V6e, &[], &[]);
    let sc_don_slot = HBM_IMEM_TENSORCORE_BASE + 0xA000;
    register_resident_imem_slot_entry(sc_don_slot, TpuGeneration::V6e, &sc_don_imem, &sc_don_prog);
    {
        let mut g = hbm.lock();
        g.write_owned_bytes(0x2400_0000, vec![0_u8; HBM_SLAB_MIN_BYTES]);
        g.write_bytes(0x2410_0000, &[0_u8; 4]);
        g.write_bytes(0x2420_0000, &[0_u8; 64]);
    }
    let (_, cached_don) = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
        TpuGeneration::V6e,
        DeviceId(0),
        &hbm,
        None,
        sc_don_slot,
        sc_don_imem.len(),
        0,
        0,
        &[
            (0x2400_0000, HBM_SLAB_MIN_BYTES),
            (0x2410_0000, 4),
            (0x2420_0000, 64),
        ],
        &[(0x2400_0000, HBM_SLAB_MIN_BYTES), (0x2430_0000, 64)],
        0,
        &mut tc,
        256,
    )?;
    assert!(cached_don.is_some_and(|v| {
        v.len() == 2
            && v.first().is_some_and(Option::is_none)
            && v.get(1).is_some_and(Option::is_some)
    }));
    let probe_cap = LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES + 4096;
    for _ in 0..8 {
        recycled_large_slab_pool().lock().clear();
        let mut seeded = Vec::with_capacity(probe_cap);
        seeded.push(0x7F_u8);
        recycle_large_hbm_slab(seeded);
        let popped = take_uninit_large_hbm_slab_capacity(probe_cap);
        assert!(popped.capacity() >= probe_cap);
        assert_eq!(popped.len(), 0);
    }
    // Exercise queried-slab epoch invalidation (`refresh` overwrite + `remove`) and medium TLS recycler:
    let med_buf = vec![0x11_u8; HBM_SLAB_MIN_BYTES * 2];
    refresh_slab_token(&med_buf);
    let ep_before = current_immutable_slab_epoch();
    refresh_slab_token(&med_buf);
    assert_eq!(current_immutable_slab_epoch(), ep_before);
    assert!(lookup_immutable_hbm_slab_token(&med_buf).is_some());
    refresh_slab_token(&med_buf);
    assert!(current_immutable_slab_epoch() > ep_before);
    let _ = lookup_immutable_hbm_slab_token(&med_buf);
    let ep_mid = current_immutable_slab_epoch();
    remove_slab_token(&med_buf);
    assert!(current_immutable_slab_epoch() > ep_mid);
    TLS_MEDIUM_HBM_SLABS.with(|c| c.borrow_mut().clear());
    let mut med_shrunk = Vec::with_capacity(HBM_SLAB_MIN_BYTES * 2);
    med_shrunk.resize(HBM_SLAB_MIN_BYTES, 0x22_u8);
    recycle_large_hbm_slab(med_shrunk);
    let grown = take_large_hbm_slab_for_overwrite(HBM_SLAB_MIN_BYTES * 2);
    assert_eq!(grown.len(), HBM_SLAB_MIN_BYTES * 2);
    recycle_large_hbm_slab(grown);
    let shrunk = take_large_hbm_slab_for_overwrite(HBM_SLAB_MIN_BYTES + 4096);
    assert_eq!(shrunk.len(), HBM_SLAB_MIN_BYTES + 4096);
    recycle_large_hbm_slab(shrunk);
    let uninit_med = take_uninit_large_hbm_slab_capacity(HBM_SLAB_MIN_BYTES + 4096);
    assert_eq!(uninit_med.len(), 0);
    for _ in 0..5 {
        recycle_large_hbm_slab(Vec::with_capacity(HBM_SLAB_MIN_BYTES * 2));
    }
    let _ = take_large_hbm_slab_for_overwrite(HBM_SLAB_MIN_BYTES * 8);
    let _ = take_uninit_large_hbm_slab_capacity(HBM_SLAB_MIN_BYTES * 8);
    Ok(())
}
