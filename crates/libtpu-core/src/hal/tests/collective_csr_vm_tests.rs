//! SPMD collective rendezvous, complex arithmetic, CSR catalog bitfields, and VLIW tile tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_spmd_collectives_complex_and_csr_catalog_semantics() {
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle};
    use crate::types::{CollectiveReductionOp, MemoryLayout};

    // Test SpmdCollectiveRendezvousEngine across AllReduce, AllGather, ReduceScatter, AllToAll, CollectivePermute
    assert_eq!(
        SpmdCollectiveRendezvousEngine::execute_rendezvous(
            TpuOpCode::AllReduceSumF32,
            ElementType::F32,
            &[],
            &InstructionAttrs::default(),
        ),
        [] as [Vec<u8>; 0]
    );
    let rep0 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let rep1 = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]);
    for red_kind in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Product,
    ] {
        for col_op in [
            TpuOpCode::AllReduceSumF32,
            TpuOpCode::AllGather,
            TpuOpCode::ReduceScatter,
            TpuOpCode::AllToAll,
            TpuOpCode::CollectivePermute,
        ] {
            let attrs = InstructionAttrs {
                reduce_op_kind: red_kind,
                replica_groups: if matches!(red_kind, CollectiveReductionOp::Sum) {
                    Vec::new()
                } else {
                    vec![vec![0, 1], vec![99]]
                },
                ..InstructionAttrs::default()
            };
            let outs = SpmdCollectiveRendezvousEngine::execute_rendezvous(
                col_op,
                ElementType::F32,
                &[rep0.clone(), rep1.clone()],
                &attrs,
            );
            assert_eq!(outs.len(), 2);
        }
    }
    let perm_attrs = InstructionAttrs {
        source_target_pairs: vec![(0, 1), (1, 0), (99, 0), (0, 99)],
        ..InstructionAttrs::default()
    };
    let perm_outs = SpmdCollectiveRendezvousEngine::execute_rendezvous(
        TpuOpCode::CollectivePermute,
        ElementType::F32,
        &[rep0, rep1],
        &perm_attrs,
    );
    assert_eq!(
        perm_outs.first(),
        Some(&ElementType::F32.pack_from_f64_slice(&[10.0, 20.0, 30.0, 40.0]))
    );
    assert_eq!(
        SpmdCollectiveRendezvousEngine::eval_device_coordinate_id(ElementType::U32, 3),
        vec![3, 0, 0, 0]
    );
    assert_eq!(
        SpmdCollectiveRendezvousEngine::eval_device_coordinate_id(ElementType::F32, 2).len(),
        4
    );

    let mut sc_vm = SparseCoreVmState::new(0, 8, 4, 1.0);
    for opt_code in 0..=4 {
        let sc_prog = crate::proto::SparseCoreProgramProto {
            sparse_core_id: 0,
            instruction_stream: vec![1, 2, 3, 4],
            spmem_scratchpad_bytes: 1024,
            dma_descriptors: vec![crate::proto::SparseCoreDmaDescriptorProto {
                descriptor_id: 0,
                hbm_base_offset: 0,
                spmem_offset: 0,
                transfer_bytes: 64,
                sync_flag_id: 1,
                is_scatter_write: true,
            }],
            optimizer_opcode: opt_code,
            ..crate::proto::SparseCoreProgramProto::default()
        };
        let out_emb = sc_vm.execute_sparse_program(&sc_prog, &[3, 1, 3, 0], None);
        assert_eq!(out_emb.len(), 12);
        let mut hbm_tbl = vec![0_u8; 32];
        sc_vm.execute_sparse_core_program(&sc_prog, &mut hbm_tbl);
        let mut empty_desc_prog = sc_prog.clone();
        empty_desc_prog.dma_descriptors.clear();
        sc_vm.execute_sparse_core_program(&empty_desc_prog, &mut hbm_tbl);
    }
    for opt_variant in [
        SparseCoreOptimizer::Adadelta {
            learning_rate: 0.1,
            rho: 0.95,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::AdagradMomentum {
            learning_rate: 0.05,
            momentum: 0.9,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::BoundedAdagrad {
            learning_rate: 0.05,
            max_accumulator: 10.0,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::CenteredRmsProp {
            learning_rate: 0.01,
            rho: 0.9,
            momentum: 0.9,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::FrequencyAwareAdagrad {
            learning_rate: 0.05,
            frequency_exponent: 0.5,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::MdlAdagradLight {
            learning_rate: 0.05,
            mdl_regularization: 0.01,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::OnlineYogi {
            learning_rate: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::ProximalAdagrad {
            learning_rate: 0.05,
            l1_regularization: 0.01,
            l2_regularization: 0.01,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::ProximalYogi {
            learning_rate: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            l1_regularization: 0.01,
            l2_regularization: 0.01,
            epsilon: 1e-6,
        },
        SparseCoreOptimizer::Assign,
        SparseCoreOptimizer::UserDefinedProgram {
            gradient_scale: 0.5,
            weight_decay: 0.01,
        },
    ] {
        sc_vm.sparse_scatter_update(&[0, 1], &[0.5_f32; 8], opt_variant);
    }

    // Test apply_vreg_2d_lane_permute across all perm_modes (0..=4) and MxuPrecisionMode (0..=6)
    let mut perm_vm = TpuCoreVmState::new();
    perm_vm.vreg_tiles.insert(0, vec![1_u8; 8 * 128 * 4]);
    for pmode in 0_u8..=4 {
        perm_vm.apply_vreg_2d_lane_permute(0, 1, pmode);
    }
    for pmode_mxu in 0_u8..=6 {
        let mut mxu_b = crate::compiler::LloBundle::default();
        mxu_b.matrix_slots[0].opcode = 1;
        mxu_b.matrix_slots[0].lhs_vreg = 0;
        mxu_b.matrix_slots[0].rhs_vreg = 0;
        mxu_b.matrix_slots[0].acc_vreg = 2;
        mxu_b.matrix_slots[0].precision_mode = pmode_mxu;
        mxu_b.matrix_slots[0].flags = (2 << 8) | 2;
        mxu_b.matrix_slots[0].k_tiles = (1 << 8) | 2;
        perm_vm.step_vliw_bundle(&mxu_b);
    }

    // Test BAR2 mmap and multi-queue MSI-X eventfd registration on Gasket and VFIO
    if let Ok(gasket_hal) = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        EmulatedKernelDriverBackend::default(),
        &TpuInitConfig::default(),
    ) {
        assert!(gasket_hal.write_bar2_u64(0, 42).is_err());
        assert!(gasket_hal.read_bar2_u64(0).is_err());
        assert!(gasket_hal.detach_bar2_mmap().is_ok());
        if gasket_hal.attach_bar2_mmap(ByteSize(4096)).is_ok() {
            assert!(gasket_hal.write_bar2_u64(0, 0xCAFE_BABE).is_ok());
            assert_eq!(gasket_hal.read_bar2_u64(0), Ok(0xCAFE_BABE));
            assert!(gasket_hal.detach_bar2_mmap().is_ok());
        }
        assert!(gasket_hal.register_queue_interrupt_eventfd(0, -1).is_err());
        assert!(gasket_hal.register_queue_interrupt_eventfd(2, 11).is_ok());
    }
    if let Ok(vfio_hal) = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        EmulatedKernelDriverBackend::default(),
        &TpuInitConfig::default(),
    ) {
        assert!(vfio_hal.register_queue_interrupt_eventfd(3, 12).is_ok());
    }

    // Test synthesize_coredump_proto and synthesize_stall_summary_proto on TpuCoreVmState
    let cd_proto = perm_vm.synthesize_coredump_proto("TEST_SNAPSHOT");
    assert_eq!(
        cd_proto.generic_results.as_ref().map(|r| r.anomalies.len()),
        Some(1)
    );
    let ss_proto = perm_vm.synthesize_stall_summary_proto();
    assert_eq!(ss_proto.core_states.len(), 1);

    // Test complex unary and binary ops (C64, C128)
    let c64_in0 = ElementType::C64.pack_from_complex_slice(&[(1.0, 2.0), (3.0, -1.0)]);
    let c64_in1 = ElementType::C64.pack_from_complex_slice(&[(0.5, -0.5), (2.0, 1.0)]);
    for c_uop in [
        TpuOpCode::NegF32,
        TpuOpCode::Abs,
        TpuOpCode::ExpF32,
        TpuOpCode::Log,
        TpuOpCode::Sqrt,
        TpuOpCode::Sine,
        TpuOpCode::Cosine,
        TpuOpCode::TanhF32,
        TpuOpCode::Floor,
    ] {
        let out_c = SimulatedTpuHal::eval_unary_op(c_uop, ElementType::C64, &c64_in0);
        assert_ne!(out_c.len(), 0);
    }
    for c_bop in [
        TpuOpCode::AddF32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::DivF32,
        TpuOpCode::Pow,
    ] {
        let out_cb = SimulatedTpuHal::eval_binary_op(c_bop, ElementType::C64, &c64_in0, &c64_in1);
        assert_ne!(out_cb.len(), 0);
    }

    // Test exact S64/U64 unary, binary, Convert, Transpose, BroadcastInDim, Slice, and Call sub-computations
    let u64_b0 = ElementType::U64.pack_from_i128_slice(&[
        i128::from(u64::MAX - 2),
        0x0020_0000_0000_0005_i128,
        7,
        3,
    ]);
    let u64_b1 = ElementType::U64.pack_from_i128_slice(&[1, 2, 0, 1]);
    for u_op in [
        TpuOpCode::NegF32,
        TpuOpCode::Abs,
        TpuOpCode::Sign,
        TpuOpCode::Not,
        TpuOpCode::PopulationCount,
        TpuOpCode::CountLeadingZeros,
        TpuOpCode::Sort,
        TpuOpCode::TopK,
        TpuOpCode::Reverse,
        TpuOpCode::Iota,
        TpuOpCode::ReduceMax,
        TpuOpCode::ReduceMin,
        TpuOpCode::ReduceSumF32,
    ] {
        let out_u = SimulatedTpuHal::eval_unary_op(u_op, ElementType::U64, &u64_b0);
        assert_eq!(out_u.len(), u64_b0.len());
    }
    let pred_not =
        SimulatedTpuHal::eval_integer_unary_op(TpuOpCode::Not, ElementType::Pred, &[0, 1]);
    assert_eq!(pred_not, vec![1, 0]);
    for b_op in [
        TpuOpCode::Concatenate,
        TpuOpCode::Gather,
        TpuOpCode::DynamicSlice,
        TpuOpCode::Pow,
        TpuOpCode::AddF32,
        TpuOpCode::SubF32,
        TpuOpCode::DivF32,
        TpuOpCode::Rem,
        TpuOpCode::MaxF32,
        TpuOpCode::MinF32,
        TpuOpCode::And,
        TpuOpCode::Or,
        TpuOpCode::ShiftLeft,
        TpuOpCode::ShiftRightArithmetic,
        TpuOpCode::ShiftRightLogical,
        TpuOpCode::CompareEq,
        TpuOpCode::CompareLt,
        TpuOpCode::CompareGt,
        TpuOpCode::MulF32,
    ] {
        let out_b = SimulatedTpuHal::eval_binary_op(b_op, ElementType::U64, &u64_b0, &u64_b1);
        assert_ne!(out_b.len(), 0);
    }
    let sh_2x2_u64 = Shape {
        element_type: ElementType::U64,
        dims: vec![2, 2],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    for dm_op in [
        TpuOpCode::Convert,
        TpuOpCode::Transpose,
        TpuOpCode::BroadcastInDim,
        TpuOpCode::Slice,
        TpuOpCode::Call,
    ] {
        let dm_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: dm_op,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_2x2_u64.clone()],
                output_shape: Some(sh_2x2_u64.clone()),
                permutation: vec![1, 0],
                broadcast_dims: vec![0, 1],
                slice_starts: vec![0, 0],
                slice_limits: vec![2, 2],
                slice_strides: vec![1, 1],
                sub_computations: vec![vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::Abs,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs::default(),
                }]],
                ..InstructionAttrs::default()
            },
        };
        let out_dm =
            SimulatedTpuHal::eval_bundle_with_attrs(&dm_bundle, ElementType::U64, &[&u64_b0]);
        assert_ne!(out_dm.len(), 0);
    }

    // Test ChipRegisterMap::to_register_translator_proto across all generations
    for generation in [
        TpuGeneration::V2,
        TpuGeneration::V3,
        TpuGeneration::V4,
        TpuGeneration::V4Lite,
        TpuGeneration::V5e,
        TpuGeneration::V5p,
        TpuGeneration::V6e,
        TpuGeneration::V7x,
    ] {
        let rmap = ChipRegisterMap::for_generation(generation);
        let proto = rmap.to_register_translator_proto();
        assert_eq!(
            proto.nodes.first().map(|n| n.mnemonic.as_str()),
            Some(rmap.chip_codename)
        );
        assert!(proto.nodes.first().is_some_and(|n| n.registers.len() >= 25));
    }

    // Test TpuCoreVmState::step_vliw_bundle V0 reduction/sort/linalg opcodes directly
    let mut vm_v0 = TpuCoreVmState::new();
    vm_v0.vreg_tiles.insert(
        0,
        ElementType::F32.pack_from_f64_slice(&[4.0, 1.0, 9.0, 16.0]),
    );
    for v0_op in [TpuOpCode::Sort, TpuOpCode::TopK, TpuOpCode::Cholesky] {
        let mut v0_bundle = crate::compiler::LloBundle::default();
        v0_bundle.vector_slots[0] = crate::compiler::VectorAluSlot {
            opcode: u16::from(v0_op as u8),
            element_type: u8::try_from(ElementType::F32.as_raw()).unwrap_or(11),
            lane_mask: 0xFF,
            dst_vreg: 1,
            src0_vreg: 0,
            src1_vreg: 0,
            src2_vreg: 0,
        };
        vm_v0.step_vliw_bundle(&v0_bundle);
    }
    let sub_b = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::While,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            sub_computations: vec![vec![TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::NegF32,
                operand_slots: vec![0],
                output_slot: 0,
                sync_flag_id: 1,
                attrs: InstructionAttrs::default(),
            }]],
            ..InstructionAttrs::default()
        },
    };
    let stepped = vm_v0.step_bundle_with_attrs(&sub_b, ElementType::F32, &[&[0_u8; 16]]);
    assert_eq!(stepped.len(), 16);

    // Test GasketTwoLevelPageTable::export_dmabuf, LinuxDeviceHal::export_dmabuf_fd / map_dmabuf_fd_entry, and VFIO BAR mmap
    let mut gpt = GasketTwoLevelPageTable::new(0, 128, 64);
    let _ = gpt.map_pages(0x1000, 0x2000, 4096, GasketPageTableMode::SimpleLinear);
    assert!(gpt.export_dmabuf(0x9999, 5).is_none());
    let exp_entry = gpt.export_dmabuf(0x1000, 5);
    assert!(exp_entry.is_some());
    if let Some(ee) = exp_entry {
        assert_eq!(ee.ref_count, 2);
        assert_eq!(ee.dmabuf_fd, Some(5));
    }

    let vfio_hal = LinuxDeviceHal::open(
        KernelDriverMode::Vfio,
        EmulatedKernelDriverBackend::default(),
        &TpuInitConfig::default(),
    );
    assert!(vfio_hal.is_ok());
    if let Ok(vh) = vfio_hal {
        assert!(vh.attach_bar0_mmap(ByteSize(4096)).is_ok());
        assert!(vh.detach_bar0_mmap().is_ok());
        assert!(vh.attach_bar2_mmap(ByteSize(4096)).is_ok());
        assert!(vh.detach_bar2_mmap().is_ok());
        let dmabuf_fd =
            vh.export_dmabuf_fd(DeviceId(0), DeviceAddress(0x1000_0000), ByteSize(4096));
        assert!(dmabuf_fd.is_ok());
        assert!(
            vh.map_dmabuf_fd_entry(DeviceId(0), -1, 0x1000_0000, ByteSize(4096))
                .is_err()
        );
        let imp = vh.map_dmabuf_fd_entry(DeviceId(0), 7, 0x1000_0000, ByteSize(4096));
        assert!(imp.is_ok());
        if let Ok(ie) = imp {
            assert_eq!(ie.dmabuf_fd, Some(7));
        }
        let (sync_val, efd_cnt) = vh.trigger_and_dispatch_interrupt_eventfd(0, 42);
        assert_eq!(sync_val, 42);
        assert!(efd_cnt >= 1);
        assert_eq!(vh.await_queue_interrupt(0, 100), Ok(42));
        let _ = vh.register_queue_interrupt_eventfd(1, 55);
        assert_eq!(vh.await_queue_interrupt(1, 100), Ok(42));
        assert!(vh.await_queue_interrupt(0, 0).is_err());
        assert!(vh.await_queue_interrupt(99, 100).is_err());
        let reg_info = VfioRegionInfoIoctl::default();
        assert_eq!(reg_info.clone(), reg_info);
        assert_ne!(format!("{reg_info:?}"), "");
    }

    // Test eval_dot_general_with_algorithm (ALG_DOT_BF16_BF16_F32_X3 = 8, ALG_DOT_BF16_BF16_F32_X6 = 9, default = 0)
    let dot_attrs = InstructionAttrs::default();
    let dot_x3 = SimulatedTpuHal::eval_dot_general_with_algorithm(
        ElementType::F32,
        &[1.001, 2.002, 3.003, 4.004],
        &[1.0, 0.0, 0.0, 1.0],
        &dot_attrs,
        8,
    );
    assert_eq!(dot_x3.len(), 16);
    let dot_x6 = SimulatedTpuHal::eval_dot_general_with_algorithm(
        ElementType::F32,
        &[1.001, 2.002, 3.003, 4.004],
        &[1.0, 0.0, 0.0, 1.0],
        &dot_attrs,
        9,
    );
    assert_eq!(dot_x6.len(), 16);
    let dot_std = SimulatedTpuHal::eval_dot_general_with_algorithm(
        ElementType::F32,
        &[1.0, 2.0, 3.0, 4.0],
        &[1.0, 0.0, 0.0, 1.0],
        &dot_attrs,
        0,
    );
    assert_eq!(dot_std.len(), 16);

    // Test full XLA GatherDimensionNumbers, ScatterDimensionNumbers, 3x3 Jacobi Eigh, While feature_index, and multi-operand Call
    let g_op_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![3, 2],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let g_idx_sh = Shape {
        element_type: ElementType::S32,
        dims: vec![2, 1],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let g_op_bytes = ElementType::F32.pack_from_f64_slice(&[10.0, 11.0, 20.0, 21.0, 30.0, 31.0]);
    let g_idx_bytes = ElementType::S32.pack_from_f64_slice(&[2.0, 0.0]);
    let g_attrs = InstructionAttrs {
        input_shapes: vec![g_op_sh.clone(), g_idx_sh.clone()],
        gather_offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        gather_start_index_map: vec![0],
        gather_slice_sizes: vec![1, 2],
        ..InstructionAttrs::default()
    };
    let g_res = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&g_op_bytes, &g_idx_bytes],
        &g_attrs,
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&g_res),
        vec![30.0, 31.0, 10.0, 11.0]
    );
    let g_attrs_empty_map = InstructionAttrs {
        input_shapes: vec![g_op_sh.clone(), g_idx_sh.clone()],
        gather_offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        ..InstructionAttrs::default()
    };
    let g_res2 = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&g_op_bytes, &g_idx_bytes],
        &g_attrs_empty_map,
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&g_res2),
        vec![30.0, 31.0, 10.0, 11.0]
    );

    let sc_upd_bytes = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    for red_kind in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Product,
    ] {
        let sc_attrs = InstructionAttrs {
            input_shapes: vec![g_op_sh.clone(), g_idx_sh.clone()],
            scatter_dims_to_operand_dims: vec![0],
            scatter_inserted_window_dims: vec![0],
            scatter_update_window_dims: vec![1],
            reduce_op_kind: red_kind,
            ..InstructionAttrs::default()
        };
        let sc_res = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&g_op_bytes, &g_idx_bytes, &sc_upd_bytes],
            &sc_attrs,
        );
        assert_eq!(sc_res.len(), 24);
    }

    // Test 3x3 symmetric Jacobi Eigh (covering tau >= 0 and tau < 0 and off-diagonal updates)
    let sym_3x3 = ElementType::F32.pack_from_f64_slice(&[
        5.0, 2.0, 1.0, //
        2.0, 1.0, -3.0, //
        1.0, -3.0, 6.0,
    ]);
    let eigh_3x3 = SimulatedTpuHal::eval_linalg_custom_call("Eigh", ElementType::F32, &sym_3x3);
    let eigh_vals = ElementType::F32.unpack_to_f64_vec(&eigh_3x3);
    assert_eq!(eigh_vals.len(), 9);
    assert!(
        eigh_vals.first().copied().unwrap_or(0.0) <= eigh_vals.get(4).copied().unwrap_or(0.0)
            && eigh_vals.get(4).copied().unwrap_or(0.0) <= eigh_vals.get(8).copied().unwrap_or(0.0)
    );

    // Test While with feature_index > 1 and Call with 2 operands
    let while_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::While,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            feature_index: 10,
            sub_computations: vec![
                vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::Constant,
                    operand_slots: vec![],
                    output_slot: 0,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs {
                        constant_bytes: vec![0, 0, 0, 0],
                        ..InstructionAttrs::default()
                    },
                }],
                vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::NegF32,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs::default(),
                }],
            ],
            ..InstructionAttrs::default()
        },
    };
    let w_out =
        SimulatedTpuHal::eval_bundle_with_attrs(&while_bundle, ElementType::F32, &[&g_op_bytes]);
    assert_eq!(w_out, g_op_bytes);

    let call_2op = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Call,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            sub_computations: vec![vec![TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: 0,
                sync_flag_id: 1,
                attrs: InstructionAttrs::default(),
            }]],
            ..InstructionAttrs::default()
        },
    };
    let call_two_op_result = SimulatedTpuHal::eval_bundle_with_attrs(
        &call_2op,
        ElementType::F32,
        &[&g_op_bytes, &g_op_bytes],
    );
    assert_eq!(call_two_op_result.len(), g_op_bytes.len());

    // Test ChipRegisterMap::resolve_hierarchical_csr_path across all branches
    let rmap_v6 = ChipRegisterMap::for_generation(TpuGeneration::V6e);
    for path in [
        "tc_0.tcs_core_state.RUN_STATUS",
        "tile0.tensor_core0.pxc.run_status",
        "tile0.tensor_core1.pxc.run_status",
        "tile0.tensor_core1.pxc.pc",
        "tile0.tensor_core1.pxc.program_location",
        "sparse_core0.scs.status",
        "sparse_core0.scs.pc",
        "ici.router.link_status_0",
        "hbm.mc0.ecc_corr_count",
        "hbm.mc0.ecc_uncorr_count",
        "chip.thermal.sensor",
        "chip.power.sensor",
    ] {
        assert!(
            rmap_v6.resolve_hierarchical_csr_path(path).is_some(),
            "Failed to resolve CSR path: {path}"
        );
    }
    assert!(
        rmap_v6
            .resolve_hierarchical_csr_path("unknown.nonexistent.reg")
            .is_none()
    );
    let csr_cat = global_csr_register_catalog();
    assert_ne!(csr_cat, [] as [CsrCatalogEntry; 0]);
    if let Some(first_csr) = csr_cat.first() {
        assert_eq!(first_csr.clone(), *first_csr);
        assert_ne!(format!("{first_csr:?}"), "");
    }
    assert_ne!(rmap_v6.catalog_entries(), [] as [CsrCatalogEntry; 0]);
    // Look up a non-core catalog entry by full path, leaf name, case-insensitive path, and byte offset
    if let Some(cat_v6) = csr_cat
        .iter()
        .find(|e| e.generation == TpuGeneration::V6e && e.byte_offset > 0x0010_0000)
    {
        assert!(rmap_v6.lookup_by_name(cat_v6.full_path).is_some());
        assert!(
            rmap_v6
                .resolve_hierarchical_csr_path(&cat_v6.full_path.to_ascii_uppercase())
                .is_some()
        );
        assert!(rmap_v6.lookup_by_offset(cat_v6.byte_offset).is_some());
    }
    // Exercise all CsrCatalogEntry::to_descriptor and bitfields_for_register_path branches
    for (sample_path, sample_acc) in [
        ("scs_core_state.STATUS", CsrAccessPermission::ReadOnly),
        ("pxc_tc_0.RUN_STATUS", CsrAccessPermission::ReadOnly),
        ("pxc_tc_0.PC", CsrAccessPermission::ReadWrite),
        ("pxc_tc_0.VWAIT_STATE", CsrAccessPermission::ReadOnly),
        ("pxc_tc_0.DMA_RING_STATUS", CsrAccessPermission::ReadWrite),
        ("ICI_ROUTER.LINK_STATE", CsrAccessPermission::ReadOnly),
        ("hbm_mc.ECC_COUNT", CsrAccessPermission::WriteOneToClear),
        ("telemetry.THERMAL_SENSOR", CsrAccessPermission::ReadOnly),
        ("doorbell.TRIGGER", CsrAccessPermission::WriteOnly),
        ("fault.STICKY", CsrAccessPermission::WriteOneToClear),
        ("general.CONFIG", CsrAccessPermission::ReadWrite),
    ] {
        let entry = CsrCatalogEntry {
            generation: TpuGeneration::V6e,
            full_path: sample_path,
            bar_index: 2,
            byte_offset: 0x0042_2000,
            width_bits: 64,
            reset_value: 0,
            access: sample_acc,
        };
        let csr_descriptor = entry.to_descriptor();
        assert_ne!(csr_descriptor.bitfields, [] as [CsrBitfieldSpec; 0]);
    }
    assert!(
        csr_cat
            .iter()
            .all(|e| !matches!(e.byte_offset, 0x1000 | 0x5000 | 0x9000 | 0xa000))
    );
    assert_eq!(
        CsrAccessPermission::from_str_code("RO"),
        CsrAccessPermission::ReadOnly
    );
    assert_eq!(
        CsrAccessPermission::from_str_code("WO"),
        CsrAccessPermission::WriteOnly
    );
    assert_eq!(
        CsrAccessPermission::from_str_code("W1C"),
        CsrAccessPermission::WriteOneToClear
    );
    assert_eq!(
        CsrAccessPermission::from_str_code("RW"),
        CsrAccessPermission::ReadWrite
    );

    // Exercise TpuCoreVmState::step_v0_tile across C64, S64/U64 arithmetic/bitwise, Cholesky, TriangularSolve, and Fft
    let mut tile_vm = TpuCoreVmState::new();
    tile_vm.vreg_tiles.insert(
        0,
        ElementType::C64.pack_from_complex_slice(&[(1.0, 2.0), (3.0, 4.0)]),
    );
    tile_vm.vreg_tiles.insert(
        1,
        ElementType::C64.pack_from_complex_slice(&[(0.5, 1.0), (1.5, 2.0)]),
    );
    let mut c64_bundle = crate::compiler::LloBundle::default();
    c64_bundle.vector_slots[0] = crate::compiler::VectorAluSlot {
        opcode: TpuOpCode::AddF32 as u16,
        element_type: u8::try_from(ElementType::C64.as_raw()).unwrap_or(14),
        lane_mask: 0xFF,
        dst_vreg: 2,
        src0_vreg: 0,
        src1_vreg: 1,
        src2_vreg: 0,
    };
    tile_vm.step_vliw_bundle(&c64_bundle);
    assert!(tile_vm.vreg_tiles.contains_key(&2));

    for linalg_op in [
        TpuOpCode::Cholesky,
        TpuOpCode::TriangularSolve,
        TpuOpCode::Fft,
    ] {
        tile_vm.vreg_tiles.insert(
            0,
            ElementType::F32.pack_from_f64_slice(&[4.0, 0.0, 0.0, 9.0]),
        );
        tile_vm.vreg_tiles.insert(
            1,
            ElementType::F32.pack_from_f64_slice(&[2.0, 0.0, 0.0, 3.0]),
        );
        c64_bundle.vector_slots[0].opcode = linalg_op as u16;
        c64_bundle.vector_slots[0].element_type =
            u8::try_from(ElementType::F32.as_raw()).unwrap_or(11);
        tile_vm.step_vliw_bundle(&c64_bundle);
    }

    for (int_et, int_op) in [
        (ElementType::S64, TpuOpCode::AddF32),
        (ElementType::S64, TpuOpCode::SubF32),
        (ElementType::S64, TpuOpCode::MulF32),
        (ElementType::S64, TpuOpCode::DivF32),
        (ElementType::S64, TpuOpCode::MaxF32),
        (ElementType::S64, TpuOpCode::MinF32),
        (ElementType::S64, TpuOpCode::NegF32),
        (ElementType::S64, TpuOpCode::Abs),
        (ElementType::S64, TpuOpCode::And),
        (ElementType::S64, TpuOpCode::Or),
        (ElementType::S64, TpuOpCode::XorBytes),
        (ElementType::S64, TpuOpCode::Not),
        (ElementType::S64, TpuOpCode::ShiftLeft),
        (ElementType::S64, TpuOpCode::ShiftRightLogical),
        (ElementType::S32, TpuOpCode::ShiftRightLogical),
        (ElementType::S64, TpuOpCode::ShiftRightArithmetic),
        (ElementType::S64, TpuOpCode::PopulationCount),
        (ElementType::S32, TpuOpCode::PopulationCount),
        (ElementType::S64, TpuOpCode::CountLeadingZeros),
        (ElementType::S32, TpuOpCode::CountLeadingZeros),
    ] {
        tile_vm
            .vreg_tiles
            .insert(0, int_et.pack_from_i128_slice(&[16, 32, 64, 128]));
        tile_vm
            .vreg_tiles
            .insert(1, int_et.pack_from_i128_slice(&[2, 3, 4, 5]));
        c64_bundle.vector_slots[0].opcode = int_op as u16;
        c64_bundle.vector_slots[0].element_type = u8::try_from(int_et.as_raw()).unwrap_or(5);
        tile_vm.step_vliw_bundle(&c64_bundle);
    }

    // Test TpuCoreVmState PC-driven branching (opcode 5 jump, opcode 6 branch, opcode 7 halt) and execute_generation_imem_bitstream
    let mut branch_vm = TpuCoreVmState::new();
    let mut jb0 = crate::compiler::LloBundle {
        bundle_flags: 1,
        pred_mask: 1,
        ..crate::compiler::LloBundle::default()
    };
    jb0.scalar_slots[0] = crate::compiler::ScalarAluSlot {
        opcode: 5,
        dst_sreg: 1,
        src0_sreg: 0,
        src1_sreg: 0,
        imm32: 128,
    };
    let mut jb2 = crate::compiler::LloBundle {
        bundle_flags: 1,
        pred_mask: 1,
        ..crate::compiler::LloBundle::default()
    };
    jb2.scalar_slots[0] = crate::compiler::ScalarAluSlot {
        opcode: 6,
        dst_sreg: 1,
        src0_sreg: 0,
        src1_sreg: 0,
        imm32: 192,
    };
    let mut jb3 = crate::compiler::LloBundle {
        bundle_flags: 1,
        pred_mask: 1,
        ..crate::compiler::LloBundle::default()
    };
    jb3.scalar_slots[0] = crate::compiler::ScalarAluSlot {
        opcode: 7,
        dst_sreg: 0,
        src0_sreg: 0,
        src1_sreg: 0,
        imm32: 0,
    };
    let jmp_bundles = vec![jb0, crate::compiler::LloBundle::default(), jb2, jb3];
    branch_vm.execute_vliw_stream(&jmp_bundles);
    let bs = crate::compiler::LloBundle::default().encode_generation_bitstream(TpuGeneration::V6e);
    assert!(
        branch_vm
            .execute_generation_imem_bitstream(TpuGeneration::V6e, &bs)
            .is_ok()
    );
    assert!(
        branch_vm
            .execute_generation_imem_bitstream(TpuGeneration::V6e, &[0xFF; 5])
            .is_err()
    );
    assert!(
        branch_vm
            .execute_generation_imem_bitstream(TpuGeneration::V6e, &[0xFF; 64])
            .is_err()
    );
}
