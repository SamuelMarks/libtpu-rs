//! `MsiXInterruptReactor`, structured `While`/`Conditional` VM control flow, and P2P file slice tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_msix_reactor_structured_control_flow_and_nd_edge_cases() {
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle};
    use crate::types::MemoryLayout;

    // Test MsiXInterruptReactor, SparseCoreSubcoreState, MultiCoreChipVmState, and new opcodes 101..=134
    let reactor = MsiXInterruptReactor::new();
    assert_ne!(format!("{reactor:?}"), "");
    assert_eq!(reactor.pending_count(), 0);
    let ev_ok = Arc::new(crate::pjrt::PjrtCoreEvent::pending());
    let ev_err = Arc::new(crate::pjrt::PjrtCoreEvent::pending());
    reactor.register_event_on_sync_flag(0, 5, Arc::clone(&ev_ok));
    reactor.register_event_on_sync_flag(1, 10, Arc::clone(&ev_err));
    assert_eq!(reactor.pending_count(), 2);
    assert_eq!(
        reactor.pump_completions(0, 5, TensorCoreStatusFlags::IDLE.bits()),
        1
    );
    assert!(ev_ok.is_ready());
    assert_eq!(
        reactor.pump_completions(1, 0, TensorCoreStatusFlags::POISONED.bits()),
        1
    );
    assert!(ev_err.is_ready());

    if let Ok(ring_hal) = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        EmulatedKernelDriverBackend::default(),
        &TpuInitConfig::default(),
    ) {
        let cmd_desc =
            HardwareDmaCommandDescriptor::new(1, 0, 1, 0x1000, 0x2000, 256, 0x8000, 1, 7);
        assert_eq!(cmd_desc.clone(), cmd_desc);
        assert_ne!(format!("{cmd_desc:?}"), "");
        let ev_ring = Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        reactor.register_event_on_sync_flag(0, 7, Arc::clone(&ev_ring));
        assert_eq!(
            ring_hal.submit_hardware_command_ring(&cmd_desc, &reactor),
            Ok(7)
        );
        assert!(ev_ring.is_ready());
        let mut bad_desc = cmd_desc;
        bad_desc.crc32c ^= 0xFFFF_FFFF;
        assert!(
            ring_hal
                .submit_hardware_command_ring(&bad_desc, &reactor)
                .is_err()
        );

        // Test standalone pinned_dma_buffers and 2-level GasketTwoLevelPageTable translation in LinuxDeviceHal
        if let Ok(pinned_addr) =
            ring_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(32))
        {
            assert!(
                ring_hal
                    .translate_device_iova(DeviceId(0), pinned_addr.0)
                    .is_some()
            );
            assert!(
                ring_hal
                    .write_device_memory(DeviceId(0), pinned_addr, &[1, 2, 3, 4])
                    .is_ok()
            );
            let pinned_snap = ring_hal.inspect_pinned_dma_buffer(DeviceId(0), pinned_addr);
            assert!(pinned_snap.is_some());
            if let Some(snap) = pinned_snap {
                assert_eq!(snap.get(..4), Some(&[1, 2, 3, 4][..]));
            }
            if let Ok(pinned_dst) =
                ring_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(32))
            {
                assert!(
                    ring_hal
                        .copy_device_to_device(
                            DeviceId(0),
                            pinned_addr,
                            DeviceId(0),
                            pinned_dst,
                            ByteSize(4),
                        )
                        .is_ok()
                );
                let mut read_back = [0_u8; 4];
                assert!(
                    ring_hal
                        .read_device_memory(DeviceId(0), pinned_dst, &mut read_back)
                        .is_ok()
                );
                assert_eq!(read_back, [1, 2, 3, 4]);
                let _ = ring_hal.deallocate_device_memory(DeviceId(0), pinned_dst);
            }
            let _ = ring_hal.deallocate_device_memory(DeviceId(0), pinned_addr);
        }
    }

    // Test PosixKernelDriverBackend::read_eventfd directly
    let posix_be = PosixKernelDriverBackend::new();
    if let Ok((rfd, wfd)) = posix_be.create_eventfd_pair() {
        assert!(posix_be.signal_eventfd(wfd, 99).is_ok());
        assert_eq!(posix_be.read_eventfd(rfd), Ok(99));
        let _ = posix_be.close_eventfd_pair(rfd, wfd);
    }
    assert!(posix_be.read_eventfd(EventFdHandle(-1)).is_err());

    let sc0 = SparseCoreSubcoreState::new(0);
    assert_eq!(sc0.clone(), sc0);
    assert_ne!(format!("{sc0:?}"), "");
    let mut mc_vm = MultiCoreChipVmState::new(TpuGeneration::V6e, 65_536);
    assert_ne!(format!("{:?}", mc_vm.clone()), "");
    if let Ok(mut spmd_prog) =
        CompiledProgram::compile("mlir", b"module @spmd { stablehlo.add }", &[])
    {
        let c0_bytes = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        let c1_bytes = ElementType::F32.pack_from_f64_slice(&[5.0, 6.0, 7.0, 8.0]);
        assert!(
            mc_vm
                .execute_spmd_and_sparse_program(
                    &spmd_prog,
                    &[c0_bytes.clone(), c1_bytes.clone()],
                    &[],
                )
                .is_ok()
        );
        spmd_prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 64,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![0],
            output_slot: 0,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        });
        spmd_prog.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 128,
            opcode: TpuOpCode::DynamicGather,
            operand_slots: vec![0, 1],
            output_slot: 0,
            sync_flag_id: 2,
            attrs: InstructionAttrs::default(),
        });
        assert!(
            mc_vm
                .execute_spmd_and_sparse_program(
                    &spmd_prog,
                    &[c0_bytes.clone(), c1_bytes.clone()],
                    &[c1_bytes, c0_bytes],
                )
                .is_ok()
        );
    }

    let c0_bytes = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let c1_bytes = ElementType::F32.pack_from_f64_slice(&[5.0, 6.0, 7.0, 8.0]);
    for raw_op in 101_u8..=134_u8 {
        if let Ok(op) = TpuOpCode::from_byte(raw_op) {
            let _ = op.arity();
            let _ = op.has_side_effects();
            let _ = op.is_binary();
            let _ = op.is_transcendental();
            let _ = SimulatedTpuHal::eval_unary_op(op, ElementType::F32, &c0_bytes);
            let _ = SimulatedTpuHal::eval_binary_op(op, ElementType::F32, &c0_bytes, &c1_bytes);
        }
    }
    let _ = SimulatedTpuHal::eval_binary_op(
        TpuOpCode::NextAfter,
        ElementType::F32,
        &c1_bytes,
        &c0_bytes,
    );
    let _ = SimulatedTpuHal::eval_binary_op(
        TpuOpCode::NextAfter,
        ElementType::F32,
        &c0_bytes,
        &c0_bytes,
    );

    let tile_default = VregTile2D::default();
    let tile_cloned = tile_default.clone();
    assert_eq!(tile_cloned, VregTile2D::new());
    assert_ne!(format!("{tile_default:?}"), "");
    let masked_tile = VregTile2D::from_bytes(&[1_u8, 2, 3, 4, 5, 6, 7, 8], 0x01);
    let masked_bytes = masked_tile.to_bytes();
    assert_eq!(masked_bytes.len(), 8 * 128 * 4);
    let zero_masked = VregTile2D::from_bytes(&[1_u8, 2, 3, 4], 0x00);
    assert_eq!(zero_masked.to_bytes(), vec![0_u8; 8 * 128 * 4]);
    let mut tile_vm = TpuCoreVmState::new();
    tile_vm.vreg_2d_file.insert(3, masked_tile.clone());
    assert_eq!(tile_vm.inspect_vreg_2d_lanes(3), masked_tile.words);
    let attr_ent = ImemAttributeEntry {
        bundle: TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        },
        elem_type: ElementType::F32,
    };
    let attr_ent_cloned = attr_ent.clone();
    assert_eq!(attr_ent_cloned.elem_type, attr_ent.elem_type);
    assert_ne!(format!("{attr_ent:?}"), "");

    if let Ok(sg_hal) = LinuxDeviceHal::open_with_path(
        KernelDriverMode::Vfio,
        "/dev/vfio/0",
        EmulatedKernelDriverBackend::default(),
        &TpuInitConfig::default(),
    ) {
        if let Ok(hw_prog) = CompiledProgram::compile("mlir", b"module @hw { stablehlo.add }", &[])
        {
            let in_a = sg_hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))
                .unwrap_or(DeviceAddress(0));
            let in_b = sg_hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))
                .unwrap_or(DeviceAddress(0));
            let out_c = sg_hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))
                .unwrap_or(DeviceAddress(0));
            let _ = sg_hal.write_device_memory(DeviceId(0), in_a, &[0_u8; 16]);
            let _ = sg_hal.write_device_memory(DeviceId(0), in_b, &[0_u8; 16]);
            assert!(
                sg_hal
                    .execute_hardware_direct_mode(
                        DeviceId(0),
                        &hw_prog,
                        &[in_a, in_b],
                        &[out_c, DeviceAddress(0xCAFE_BABE)],
                    )
                    .is_ok()
            );
            assert!(
                sg_hal
                    .execute_hardware_direct_mode(
                        DeviceId(0),
                        &hw_prog,
                        &[DeviceAddress(0xDEAD_BEEF)],
                        &[out_c],
                    )
                    .is_err()
            );
        }
        let mut dual_vm = TpuCoreVmState::new();
        if let Ok(p_dual) = CompiledProgram::compile("mlir", b"add_f32", b"") {
            let mut d_bundles = p_dual.encode_vliw_program();
            if let Some(b0) = d_bundles.first_mut() {
                b0.set_dual_issue_slots(2, 5, 3);
            }
            dual_vm.execute_vliw_stream(&d_bundles);
            assert!(dual_vm.mxu_accum[3] >= 1.0);
        }
        let ring_cfg = sg_hal.dma_ring_config_proto();
        assert_eq!(ring_cfg.ring_capacity_entries, 64);
        assert!(ring_cfg.iommu_scatter_gather_enabled);
        assert_eq!(
            sg_hal.submit_scatter_gather_hugepage_dma(0x1000, 0x2000, 5_000_000, 2_097_152, 0),
            Ok(3)
        );
        sg_hal.write_bar0_csr(
            BAR0_CSR_TENSORCORE_STATUS,
            TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits(),
        );
        assert!(
            sg_hal
                .submit_scatter_gather_hugepage_dma(0x1000, 0x2000, 4096, 4096, 0)
                .is_err()
        );

        // Structured `While` & `Conditional` execution across VirtualVfioGasketDevice + TpuCoreVmState + SimulatedTpuHal
        let while_mlir = br"module @w_mod {
                func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %lim = stablehlo.constant dense<3.0> : tensor<4xf32>
                    %step = stablehlo.constant dense<1.0> : tensor<4xf32>
                    %res = stablehlo.while(%it = %arg0) : tensor<4xf32>
                    cond {
                        %c = stablehlo.compare LT, %it, %lim : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        stablehlo.return %c : tensor<4xi1>
                    } do {
                        %n = stablehlo.add %it, %step : tensor<4xf32>
                        stablehlo.return %n : tensor<4xf32>
                    }
                    func.return %res : tensor<4xf32>
                }
            }";
        if let Ok(mut w_prog) = CompiledProgram::compile("mlir", while_mlir, b"") {
            let fresh_hal = create_default_hal(&TpuInitConfig::default());
            let in_buf = fresh_hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))
                .unwrap_or(DeviceAddress(0));
            let out_buf = fresh_hal
                .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))
                .unwrap_or(DeviceAddress(0));
            let _ = fresh_hal.write_device_memory(DeviceId(0), in_buf, &[0_u8; 16]);
            assert!(
                fresh_hal
                    .execute_program(DeviceId(0), &w_prog, &[in_buf], &[out_buf])
                    .is_ok()
            );
            // Also test empty `cmem_output_slots` fallback on structured output commit
            w_prog.output_slots.clear();
            assert!(
                fresh_hal
                    .execute_program(DeviceId(0), &w_prog, &[in_buf], &[out_buf])
                    .is_ok()
            );
        }

        // Cover step_while_bundle, step_conditional_bundle, and step_bundles_on_registers edge branches
        let mut ctrl_vm = TpuCoreVmState::new();
        let s32_1 = Shape {
            element_type: ElementType::S32,
            dims: vec![1],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let f32_2 = Shape {
            element_type: ElementType::F32,
            dims: vec![2],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let mut regs = vec![
            ElementType::S32.pack_from_i128_slice(&[-1]),
            ElementType::S32.pack_from_i128_slice(&[1]),
            vec![1_u8],
            vec![0_u8],
            ElementType::F32.pack_from_f64_slice(&[10.0, 20.0]),
            ElementType::F32.pack_from_f64_slice(&[30.0, 40.0]),
        ];
        let mut lr = Vec::new();
        let ctrl_bundles = vec![
            // Indexed conditional: negative index -> clamps to last branch, valid & OOB dst_s
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Conditional,
                operand_slots: vec![0],
                output_slot: 4,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: vec![s32_1.clone()],
                    conditional_is_indexed: true,
                    conditional_result_slots: vec![4, 99],
                    branch_output_slots: vec![vec![4, 4], vec![5, 5]],
                    sub_computations: vec![Vec::new(), Vec::new()],
                    ..InstructionAttrs::default()
                },
            },
            // Indexed conditional: positive index, missing branch_output_slots & sub_computations entry
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Conditional,
                operand_slots: vec![1],
                output_slot: 4,
                sync_flag_id: 2,
                attrs: InstructionAttrs {
                    input_shapes: vec![s32_1.clone()],
                    conditional_is_indexed: true,
                    conditional_result_slots: vec![4],
                    branch_output_slots: vec![vec![4]],
                    sub_computations: vec![Vec::new()],
                    ..InstructionAttrs::default()
                },
            },
            // Predicate conditional: true & false
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::Conditional,
                operand_slots: vec![2],
                output_slot: 4,
                sync_flag_id: 3,
                attrs: InstructionAttrs {
                    conditional_is_indexed: false,
                    conditional_result_slots: vec![4],
                    branch_output_slots: vec![vec![4], vec![5]],
                    sub_computations: vec![Vec::new(), Vec::new()],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::Conditional,
                operand_slots: vec![3],
                output_slot: 4,
                sync_flag_id: 4,
                attrs: InstructionAttrs {
                    conditional_is_indexed: false,
                    conditional_result_slots: vec![4],
                    branch_output_slots: Vec::new(),
                    sub_computations: vec![Vec::new()],
                    ..InstructionAttrs::default()
                },
            },
            // Degenerate While & Conditional fallthroughs + out-of-bounds output_slot
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::While,
                operand_slots: vec![4],
                output_slot: 99,
                sync_flag_id: 5,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 5,
                opcode: TpuOpCode::While,
                operand_slots: vec![4],
                output_slot: 99,
                sync_flag_id: 6,
                attrs: InstructionAttrs {
                    while_state_slots: vec![4],
                    sub_computations: vec![Vec::new()],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 6,
                opcode: TpuOpCode::Conditional,
                operand_slots: vec![2],
                output_slot: 99,
                sync_flag_id: 7,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 7,
                opcode: TpuOpCode::Conditional,
                operand_slots: vec![2],
                output_slot: 99,
                sync_flag_id: 8,
                attrs: InstructionAttrs {
                    conditional_result_slots: vec![4],
                    ..InstructionAttrs::default()
                },
            },
            // While with OOB state slot (`99`) that runs 1 body step then exits
            TpuInstructionBundle {
                pc_offset: 8,
                opcode: TpuOpCode::While,
                operand_slots: vec![2, 4],
                output_slot: 2,
                sync_flag_id: 9,
                attrs: InstructionAttrs {
                    while_state_slots: vec![2, 99],
                    while_cond_slot: Some(2),
                    while_body_slots: vec![3, 4],
                    sub_computations: vec![Vec::new(), Vec::new()],
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert!(TpuCoreVmState::max_slot_in_bundles(&ctrl_bundles) >= 99);
        ctrl_vm.step_bundles_on_registers(&ctrl_bundles, ElementType::F32, &mut regs, &mut lr);

        // Cover eval_convolution_nd custom dims/dilation/padding/OOB axes, Compare*, DynamicSlice, DynamicUpdateSlice, and Select
        let conv_in_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![1, 3, 2],
            dynamic_dims: vec![false, false, false],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let conv_k_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2, 2],
            dynamic_dims: vec![false, false, false],
            layout: MemoryLayout::default_tpu_tiled(3),
        };
        let conv_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Convolution,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![conv_in_sh.clone(), conv_k_sh.clone()],
                output_shape: None,
                conv_dim_numbers: Some([0, 2, 1, 2, 0, 2]),
                conv_input_spatial_dims: vec![1],
                conv_kernel_spatial_dims: vec![0],
                conv_output_spatial_dims: vec![1],
                pad_edge_low: vec![1],
                pad_edge_high: vec![2],
                lhs_dilation: vec![1],
                rhs_dilation: vec![1],
                ..InstructionAttrs::default()
            },
        };
        let conv_b0 = ElementType::F32.pack_from_f64_slice(&[1.0; 6]);
        let conv_b1 = ElementType::F32.pack_from_f64_slice(&[1.0; 8]);
        assert!(
            ctrl_vm
                .step_bundle_with_attrs(&conv_bundle, ElementType::F32, &[&conv_b0, &conv_b1])
                .len()
                >= 4
        );
        let conv_dil2 = TpuInstructionBundle {
            attrs: InstructionAttrs {
                lhs_dilation: vec![2],
                conv_input_spatial_dims: Vec::new(),
                conv_kernel_spatial_dims: Vec::new(),
                ..conv_bundle.attrs.clone()
            },
            ..conv_bundle.clone()
        };
        assert!(
            ctrl_vm
                .step_bundle_with_attrs(&conv_dil2, ElementType::F32, &[&conv_b0, &conv_b1])
                .len()
                >= 4
        );

        let conv_oob_bundle = TpuInstructionBundle {
            attrs: InstructionAttrs {
                input_shapes: vec![conv_in_sh, conv_k_sh],
                output_shape: None,
                conv_dim_numbers: Some([9, 9, 9, 9, 9, 9]),
                conv_input_spatial_dims: vec![9],
                conv_kernel_spatial_dims: vec![9],
                conv_output_spatial_dims: vec![9],
                ..InstructionAttrs::default()
            },
            ..conv_bundle
        };
        assert!(
            ctrl_vm
                .step_bundle_with_attrs(&conv_oob_bundle, ElementType::F32, &[&conv_b0, &conv_b1])
                .len()
                >= 4
        );

        let pred_2 = Shape {
            element_type: ElementType::Pred,
            dims: vec![2],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let s32_2 = Shape {
            element_type: ElementType::S32,
            dims: vec![2],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let int_lhs = ElementType::S32.pack_from_i128_slice(&[1, 5]);
        let int_rhs = ElementType::S32.pack_from_i128_slice(&[1, 3]);
        let flt_lhs = ElementType::F32.pack_from_f64_slice(&[1.0, 5.0]);
        let flt_rhs = ElementType::F32.pack_from_f64_slice(&[1.0, 3.0]);
        for cmp_op in [
            TpuOpCode::CompareEq,
            TpuOpCode::CompareLt,
            TpuOpCode::CompareGt,
        ] {
            let bi = TpuInstructionBundle {
                pc_offset: 0,
                opcode: cmp_op,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: vec![s32_2.clone(), s32_2.clone()],
                    output_shape: Some(pred_2.clone()),
                    ..InstructionAttrs::default()
                },
            };
            assert_eq!(
                ctrl_vm
                    .step_bundle_with_attrs(&bi, ElementType::Pred, &[&int_lhs, &int_rhs])
                    .len(),
                2
            );
            let bf = TpuInstructionBundle {
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_2.clone(), f32_2.clone()],
                    output_shape: Some(pred_2.clone()),
                    ..InstructionAttrs::default()
                },
                ..bi
            };
            assert_eq!(
                ctrl_vm
                    .step_bundle_with_attrs(&bf, ElementType::Pred, &[&flt_lhs, &flt_rhs])
                    .len(),
                2
            );
        }

        // DynamicSlice & DynamicUpdateSlice (int/float data x int/float start indices + fallback no-input-shapes)
        let f32_1 = Shape {
            element_type: ElementType::F32,
            dims: vec![1],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let idx_i = ElementType::S32.pack_from_i128_slice(&[1]);
        let idx_f = ElementType::F32.pack_from_f64_slice(&[1.0]);
        let slice_int = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DynamicSlice,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![s32_2.clone(), s32_1.clone()],
                output_shape: Some(s32_1.clone()),
                ..InstructionAttrs::default()
            },
        };
        assert_eq!(
            ctrl_vm.step_bundle_with_attrs(&slice_int, ElementType::S32, &[&int_lhs, &idx_i]),
            ElementType::S32.pack_from_i128_slice(&[5])
        );
        let slice_flt = TpuInstructionBundle {
            attrs: InstructionAttrs {
                input_shapes: vec![f32_2.clone(), f32_1.clone()],
                output_shape: Some(f32_1.clone()),
                ..InstructionAttrs::default()
            },
            ..slice_int
        };
        assert_eq!(
            ctrl_vm.step_bundle_with_attrs(&slice_flt, ElementType::F32, &[&flt_lhs, &idx_f]),
            ElementType::F32.pack_from_f64_slice(&[5.0])
        );

        let update_int = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DynamicUpdateSlice,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![s32_2.clone(), s32_1.clone(), s32_1],
                output_shape: Some(s32_2),
                ..InstructionAttrs::default()
            },
        };
        let upd_i = ElementType::S32.pack_from_i128_slice(&[99]);
        assert_eq!(
            ctrl_vm.step_bundle_with_attrs(
                &update_int,
                ElementType::S32,
                &[&int_lhs, &upd_i, &idx_i]
            ),
            ElementType::S32.pack_from_i128_slice(&[1, 99])
        );
        let update_flt = TpuInstructionBundle {
            attrs: InstructionAttrs {
                input_shapes: vec![f32_2.clone(), f32_1.clone(), f32_1],
                output_shape: Some(f32_2),
                ..InstructionAttrs::default()
            },
            ..update_int.clone()
        };
        let upd_f = ElementType::F32.pack_from_f64_slice(&[99.0]);
        assert_eq!(
            ctrl_vm.step_bundle_with_attrs(
                &update_flt,
                ElementType::F32,
                &[&flt_lhs, &upd_f, &idx_f]
            ),
            ElementType::F32.pack_from_f64_slice(&[1.0, 99.0])
        );

        // Select with S32 (pred-bytes vs S32-mask) & F32 (pred-bytes vs F32-mask)
        let chosen_int_pred = SimulatedTpuHal::eval_bundle(
            TpuOpCode::Select,
            ElementType::S32,
            &[&[1_u8, 0_u8], &int_lhs, &int_rhs],
        );
        assert_eq!(
            chosen_int_pred,
            ElementType::S32.pack_from_i128_slice(&[1, 3])
        );
        let chosen_int_mask = SimulatedTpuHal::eval_bundle(
            TpuOpCode::Select,
            ElementType::S32,
            &[
                &ElementType::S32.pack_from_i128_slice(&[0, 1]),
                &int_lhs,
                &int_rhs,
            ],
        );
        assert_eq!(
            chosen_int_mask,
            ElementType::S32.pack_from_i128_slice(&[1, 5])
        );
        let chosen_flt_pred = SimulatedTpuHal::eval_bundle(
            TpuOpCode::Select,
            ElementType::F32,
            &[&[1_u8, 0_u8], &flt_lhs, &flt_rhs],
        );
        assert_eq!(
            chosen_flt_pred,
            ElementType::F32.pack_from_f64_slice(&[1.0, 3.0])
        );
        assert_eq!(
            SimulatedTpuHal::eval_bundle(
                TpuOpCode::Select,
                ElementType::Pred,
                &[&[1_u8, 0_u8], &[1_u8, 1_u8], &[0_u8, 0_u8]],
            ),
            vec![1_u8, 0_u8]
        );
        // Empty-shape fallthroughs & empty-dst DynamicUpdateSlice
        for fb_op in [
            TpuOpCode::CompareEq,
            TpuOpCode::CompareLt,
            TpuOpCode::CompareGt,
            TpuOpCode::DynamicSlice,
            TpuOpCode::DynamicUpdateSlice,
        ] {
            let fb_bundle = TpuInstructionBundle {
                pc_offset: 0,
                opcode: fb_op,
                operand_slots: vec![0, 1, 2],
                output_slot: 3,
                sync_flag_id: 1,
                attrs: InstructionAttrs::default(),
            };
            let _ = ctrl_vm.step_bundle_with_attrs(
                &fb_bundle,
                ElementType::F32,
                &[&flt_lhs, &flt_rhs, &idx_f],
            );
        }
        assert_eq!(
            ctrl_vm.step_bundle_with_attrs(&update_int, ElementType::S32, &[&[], &upd_i, &idx_i]),
            Vec::<u8>::new()
        );
        assert_eq!(
            ctrl_vm.step_bundle_with_attrs(&update_flt, ElementType::F32, &[&[], &upd_f, &idx_f]),
            Vec::<u8>::new()
        );
    }
}

#[test]
fn test_load_file_slice_to_device_p2p_zero_length_transfer() -> LibTpuResult<()> {
    let hal = SimulatedTpuHal::new(&TpuInitConfig::default());
    let dyn_hal: &dyn TpuHal = &hal;
    let dst = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let zero_path = std::path::Path::new("/tmp/libtpu_nonexistent_zero_len.safetensors");
    let rep = hal.load_file_slice_to_device_p2p(DeviceId(0), dst, zero_path, 0, 0, false)?;
    assert_eq!(rep.bytes_transferred, 0);
    let rep_dyn_zero =
        dyn_hal.load_file_slice_to_device_p2p(DeviceId(0), dst, zero_path, 0, 0, false)?;
    assert_eq!(rep_dyn_zero.bytes_transferred, 0);

    let tmp = std::env::temp_dir().join(format!("libtpu_hal_p2p_{}.bin", std::process::id()));
    std::fs::write(&tmp, [0x42_u8; 16]).map_err(|err| LibTpuError::HardwareIoError {
        operation: "write(libtpu_hal_p2p)",
        errno: err.raw_os_error().unwrap_or(5),
        message: err.to_string(),
    })?;
    let rep_nonempty = hal.load_file_slice_to_device_p2p(DeviceId(0), dst, &tmp, 0, 16, false)?;
    assert_eq!(rep_nonempty.bytes_transferred, 16);
    let _ = std::fs::remove_file(&tmp);
    hal.deallocate_device_memory(DeviceId(0), dst)?;
    Ok(())
}
