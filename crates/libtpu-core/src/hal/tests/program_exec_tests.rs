//! Exact 64-bit integer ALU, N-D tensor ops, `sysfs` scanner, and `IMEM` call/branch tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_exact_integer_alu_and_nd_tensor_semantics() {
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle};
    use crate::types::{CollectiveReductionOp, MemoryLayout};

    // 1. Exact 64-bit S64 & U64 arithmetic above 2^53 (where f64 loses precision)
    let a_s64 = ElementType::S64.pack_from_i64_slice(&[0x7FFF_FFFF_FFFF_FFFE_i64, -10]);
    let b_s64 = ElementType::S64.pack_from_i64_slice(&[1_i64, 3]);
    let sum_s64 =
        SimulatedTpuHal::eval_binary_op(TpuOpCode::AddS32, ElementType::S64, &a_s64, &b_s64);
    assert_eq!(
        ElementType::S64.unpack_to_i64_vec(&sum_s64),
        vec![0x7FFF_FFFF_FFFF_FFFF_i64, -7]
    );
    let shift_s64 = SimulatedTpuHal::eval_binary_op(
        TpuOpCode::ShiftLeft,
        ElementType::S64,
        &ElementType::S64.pack_from_i64_slice(&[1_i64, 3_i64]),
        &ElementType::S64.pack_from_i64_slice(&[48_i64, 40_i64]),
    );
    assert_eq!(
        ElementType::S64.unpack_to_i64_vec(&shift_s64),
        vec![1_i64 << 48, 3_i64 << 40]
    );
    for bin_op in [
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::DivF32,
        TpuOpCode::Rem,
        TpuOpCode::MaxF32,
        TpuOpCode::MinF32,
        TpuOpCode::And,
        TpuOpCode::Or,
        TpuOpCode::ShiftRightArithmetic,
        TpuOpCode::ShiftRightLogical,
        TpuOpCode::CompareEq,
        TpuOpCode::CompareLt,
        TpuOpCode::CompareGt,
    ] {
        let _ = SimulatedTpuHal::eval_binary_op(bin_op, ElementType::S64, &a_s64, &b_s64);
        let _ = SimulatedTpuHal::eval_binary_op(bin_op, ElementType::U64, &a_s64, &b_s64);
        let _ = SimulatedTpuHal::eval_binary_op(bin_op, ElementType::U16, &[4, 0], &[2, 0]);
    }
    let zero_s64 = ElementType::S64.pack_from_i64_slice(&[0_i64, 0]);
    let _ = SimulatedTpuHal::eval_binary_op(TpuOpCode::DivF32, ElementType::S64, &a_s64, &zero_s64);
    let _ = SimulatedTpuHal::eval_binary_op(TpuOpCode::Rem, ElementType::S64, &a_s64, &zero_s64);

    for un_op in [
        TpuOpCode::ReplicaId,
        TpuOpCode::NegF32,
        TpuOpCode::Abs,
        TpuOpCode::Sign,
        TpuOpCode::Not,
        TpuOpCode::PopulationCount,
        TpuOpCode::CountLeadingZeros,
        TpuOpCode::Sort,
        TpuOpCode::TopK,
        TpuOpCode::Iota,
        TpuOpCode::Reverse,
        TpuOpCode::ReduceMax,
        TpuOpCode::ReduceMin,
        TpuOpCode::ReduceSumF32,
        TpuOpCode::ExpF32,
    ] {
        let _ = SimulatedTpuHal::eval_unary_op(un_op, ElementType::S64, &a_s64);
        let _ = SimulatedTpuHal::eval_unary_op(un_op, ElementType::U64, &a_s64);
        let _ = SimulatedTpuHal::eval_unary_op(un_op, ElementType::S16, &[1, 0, 2, 0]);
        let _ = SimulatedTpuHal::eval_unary_op(un_op, ElementType::Pred, &[0, 1]);
    }

    // Integer Select & Clamp
    let _ = SimulatedTpuHal::eval_bundle(
        TpuOpCode::Select,
        ElementType::S64,
        &[&zero_s64, &a_s64, &b_s64],
    );
    let _ = SimulatedTpuHal::eval_bundle(
        TpuOpCode::Clamp,
        ElementType::S64,
        &[&b_s64, &a_s64, &a_s64],
    );
    let _ = SimulatedTpuHal::eval_bundle(
        TpuOpCode::Clamp,
        ElementType::U64,
        &[&b_s64, &a_s64, &a_s64],
    );

    // 2. BitcastConvert & integer Convert
    let f32_bytes = 1.0_f32.to_le_bytes();
    let bitcast_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::BitcastConvert,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            input_shapes: vec![Shape {
                element_type: ElementType::F32,
                dims: vec![1],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }],
            output_shape: Some(Shape {
                element_type: ElementType::S32,
                dims: vec![1],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }),
            ..InstructionAttrs::default()
        },
    };
    let bc_out =
        SimulatedTpuHal::eval_bundle_with_attrs(&bitcast_bundle, ElementType::S32, &[&f32_bytes]);
    assert_eq!(bc_out, 0x3F80_0000_u32.to_le_bytes());

    let int_conv_bundle = TpuInstructionBundle {
        opcode: TpuOpCode::Convert,
        attrs: InstructionAttrs {
            input_shapes: vec![Shape {
                element_type: ElementType::S64,
                dims: vec![2],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }],
            output_shape: Some(Shape {
                element_type: ElementType::S32,
                dims: vec![2],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }),
            ..InstructionAttrs::default()
        },
        ..bitcast_bundle
    };
    let conv_int_out = SimulatedTpuHal::eval_bundle_with_attrs(
        &int_conv_bundle,
        ElementType::S32,
        &[&ElementType::S64.pack_from_i64_slice(&[42, -7])],
    );
    assert_eq!(
        ElementType::S32.unpack_to_i64_vec(&conv_int_out),
        vec![42, -7]
    );

    // 3. N-D Concatenate, DynamicSlice, DynamicUpdateSlice
    let sh_2x2 = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 2],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let sh_2x4 = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 4],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let sh_1x1 = Shape {
        element_type: ElementType::F32,
        dims: vec![1, 1],
        dynamic_dims: vec![false, false],
        layout: MemoryLayout::default_tpu_tiled(2),
    };
    let m0 = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let m1 = ElementType::F32.pack_from_f64_slice(&[5.0, 6.0, 7.0, 8.0]);
    let cat_nd = SimulatedTpuHal::eval_concatenate_nd(
        ElementType::F32,
        ElementType::F32,
        &[&m0, &m1],
        &InstructionAttrs {
            concat_dim: 1,
            input_shapes: vec![sh_2x2.clone(), sh_2x2.clone()],
            output_shape: Some(sh_2x4),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&cat_nd),
        vec![1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]
    );

    let idx_1 = ElementType::S32.pack_from_i64_slice(&[1]);
    let dyn_slice_out = SimulatedTpuHal::eval_dynamic_slice_nd(
        ElementType::F32,
        ElementType::F32,
        &[&m0, &idx_1, &idx_1],
        &InstructionAttrs {
            input_shapes: vec![
                sh_2x2.clone(),
                Shape {
                    element_type: ElementType::S32,
                    dims: vec![1],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                },
                Shape {
                    element_type: ElementType::S32,
                    dims: vec![1],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                },
            ],
            output_shape: Some(sh_1x1.clone()),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&dyn_slice_out),
        vec![4.0]
    );

    let upd_val = ElementType::F32.pack_from_f64_slice(&[99.0]);
    let dyn_update_out = SimulatedTpuHal::eval_dynamic_update_slice_nd(
        ElementType::F32,
        ElementType::F32,
        &[&m0, &upd_val, &idx_1, &idx_1],
        &InstructionAttrs {
            input_shapes: vec![sh_2x2.clone(), sh_1x1],
            output_shape: Some(sh_2x2.clone()),
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&dyn_update_out),
        vec![1.0, 2.0, 3.0, 99.0]
    );

    // 4. N-D Convolution & ReduceWindow & Gather & Scatter
    let activation_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![1, 3, 1],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let kernel_sh = Shape {
        element_type: ElementType::F32,
        dims: vec![2, 1, 1],
        dynamic_dims: vec![false; 3],
        layout: MemoryLayout::default_tpu_tiled(3),
    };
    let conv_nd = SimulatedTpuHal::eval_convolution_nd(
        ElementType::F32,
        &[1.0, 2.0, 3.0],
        &[1.0, 1.0],
        &InstructionAttrs {
            input_shapes: vec![activation_sh, kernel_sh],
            window_strides: vec![1],
            pad_edge_low: vec![0],
            pad_edge_high: vec![0],
            lhs_dilation: vec![1],
            rhs_dilation: vec![1],
            feature_group_count: 1,
            batch_group_count: 1,
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(ElementType::F32.unpack_to_f64_vec(&conv_nd), vec![3.0, 5.0]);

    for red_kind in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Product,
    ] {
        let rw_nd = SimulatedTpuHal::eval_reduce_window_nd(
            ElementType::F32,
            &[1.0, 2.0, 3.0, 4.0],
            None,
            &InstructionAttrs {
                input_shapes: vec![sh_2x2.clone()],
                window_dims: vec![2, 2],
                window_strides: vec![1, 1],
                pad_edge_low: vec![0, 0],
                pad_edge_high: vec![0, 0],
                reduce_op_kind: red_kind,
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(ElementType::F32.unpack_to_f64_vec(&rw_nd).len(), 1);
    }

    let gat_nd = SimulatedTpuHal::eval_gather_nd(
        ElementType::F32,
        ElementType::F32,
        &[&m0, &idx_1],
        &InstructionAttrs {
            input_shapes: vec![
                sh_2x2.clone(),
                Shape {
                    element_type: ElementType::S32,
                    dims: vec![1],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                },
            ],
            gather_slice_sizes: vec![1, 2],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(ElementType::F32.unpack_to_f64_vec(&gat_nd), vec![3.0, 4.0]);
    let rw_bundle_out = SimulatedTpuHal::eval_bundle_with_attrs(
        &TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::ReduceWindow,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                window_dims: vec![1, 1],
                window_strides: vec![1, 1],
                ..InstructionAttrs::default()
            },
        },
        ElementType::F32,
        &[&m0, &idx_1],
    );
    assert_eq!(rw_bundle_out.len(), 16);

    let row_upd = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0]);
    for red_kind in [
        CollectiveReductionOp::Sum,
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Product,
    ] {
        let scat_nd = SimulatedTpuHal::eval_scatter_nd(
            ElementType::F32,
            ElementType::F32,
            &[&m0, &idx_1, &row_upd],
            &InstructionAttrs {
                input_shapes: vec![
                    sh_2x2.clone(),
                    Shape {
                        element_type: ElementType::S32,
                        dims: vec![1],
                        dynamic_dims: vec![false],
                        layout: MemoryLayout::default_tpu_tiled(1),
                    },
                    Shape {
                        element_type: ElementType::F32,
                        dims: vec![1, 2],
                        dynamic_dims: vec![false, false],
                        layout: MemoryLayout::default_tpu_tiled(2),
                    },
                ],
                scatter_update_window_dims: vec![1],
                reduce_op_kind: red_kind,
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(scat_nd.len(), 16);
    }

    let scat_overwrite = SimulatedTpuHal::eval_scatter_nd(
        ElementType::F32,
        ElementType::F32,
        &[&m0, &idx_1, &row_upd],
        &InstructionAttrs {
            input_shapes: vec![sh_2x2],
            ..InstructionAttrs::default()
        },
    );
    assert_eq!(scat_overwrite.len(), 16);

    // 5. Iterative While loop & multi-branch Conditional & CustomCall registry / linalg
    let while_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::While,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            sub_computations: vec![
                vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::Not,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs::default(),
                }],
                vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::Abs,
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
        SimulatedTpuHal::eval_bundle_with_attrs(&while_bundle, ElementType::F32, &[&[0, 0, 0, 0]]);
    assert_eq!(w_out.len(), 4);
    let w_break_out = SimulatedTpuHal::eval_bundle_with_attrs(
        &while_bundle,
        ElementType::F32,
        &[&[0, 0, 128, 63]],
    );
    assert_eq!(w_break_out.len(), 4);

    let case_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Conditional,
        operand_slots: vec![0, 1, 2, 3],
        output_slot: 4,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            input_shapes: vec![Shape {
                element_type: ElementType::S32,
                dims: vec![1],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }],
            sub_computations: vec![vec![], vec![], vec![]],
            ..InstructionAttrs::default()
        },
    };
    let _ = SimulatedTpuHal::eval_bundle_with_attrs(
        &case_bundle,
        ElementType::F32,
        &[&idx_1, &m0, &m1, &m0],
    );

    register_custom_call_handler("custom_double", |inputs, _attrs| {
        let b = inputs.first().copied().unwrap_or(&[]);
        let vals: Vec<f64> = ElementType::F32
            .unpack_to_f64_vec(b)
            .into_iter()
            .map(|x| x * 2.0)
            .collect();
        Ok(ElementType::F32.pack_from_f64_slice(&vals))
    });
    let cc_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::CustomCall,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            custom_call_target: String::from("custom_double"),
            ..InstructionAttrs::default()
        },
    };
    let cc_out = SimulatedTpuHal::eval_bundle_with_attrs(&cc_bundle, ElementType::F32, &[&m0]);
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&cc_out),
        vec![2.0, 4.0, 6.0, 8.0]
    );
    assert!(unregister_custom_call_handler("custom_double"));
    assert!(!unregister_custom_call_handler("custom_double"));

    for linalg_target in ["Qr", "Eigh", "Lu"] {
        let l_out = SimulatedTpuHal::eval_bundle_with_attrs(
            &TpuInstructionBundle {
                opcode: TpuOpCode::CustomCall,
                attrs: InstructionAttrs {
                    custom_call_target: String::from(linalg_target),
                    ..InstructionAttrs::default()
                },
                ..cc_bundle.clone()
            },
            ElementType::F32,
            &[&m0],
        );
        assert_eq!(l_out.len(), m0.len());
    }

    // Bitwidth-aware CountLeadingZeros, PopulationCount, shifts, and S64 Clamp/Select
    let s8_in = ElementType::S8.pack_from_i64_slice(&[1, 0]);
    let s8_clz = ElementType::S8.unpack_to_i64_vec(&SimulatedTpuHal::eval_unary_op(
        TpuOpCode::CountLeadingZeros,
        ElementType::S8,
        &s8_in,
    ));
    assert_eq!(s8_clz, vec![7, 8]);
    let s16_in = ElementType::S16.pack_from_i64_slice(&[1, 255]);
    let s16_clz = ElementType::S16.unpack_to_i64_vec(&SimulatedTpuHal::eval_unary_op(
        TpuOpCode::CountLeadingZeros,
        ElementType::S16,
        &s16_in,
    ));
    assert_eq!(s16_clz, vec![15, 8]);
    let s16_pop = ElementType::S16.unpack_to_i64_vec(&SimulatedTpuHal::eval_unary_op(
        TpuOpCode::PopulationCount,
        ElementType::S16,
        &s16_in,
    ));
    assert_eq!(s16_pop, vec![1, 8]);
    let s16_sh = ElementType::S16.pack_from_i64_slice(&[4, 4]);
    let s16_shl = ElementType::S16.unpack_to_i64_vec(&SimulatedTpuHal::eval_binary_op(
        TpuOpCode::ShiftLeft,
        ElementType::S16,
        &s16_in,
        &s16_sh,
    ));
    assert_eq!(s16_shl, vec![16, 4080]);
    let s16_lshr = ElementType::S16.unpack_to_i64_vec(&SimulatedTpuHal::eval_binary_op(
        TpuOpCode::ShiftRightLogical,
        ElementType::S16,
        &s16_in,
        &s16_sh,
    ));
    assert_eq!(s16_lshr, vec![0, 15]);

    let s64_c = ElementType::S64.pack_from_i64_slice(&[1, 0]);
    let s64_t = ElementType::S64.pack_from_i64_slice(&[0x7FFF_FFFF_FFFF_FFFE, 10]);
    let s64_f = ElementType::S64.pack_from_i64_slice(&[20, 0x7FFF_FFFF_FFFF_FFFD]);
    let selected_s64 = ElementType::S64.unpack_to_i64_vec(&SimulatedTpuHal::eval_bundle(
        TpuOpCode::Select,
        ElementType::S64,
        &[&s64_c, &s64_t, &s64_f],
    ));
    assert_eq!(
        selected_s64,
        vec![0x7FFF_FFFF_FFFF_FFFE, 0x7FFF_FFFF_FFFF_FFFD]
    );
    let s64_clamped = ElementType::S64.unpack_to_i64_vec(&SimulatedTpuHal::eval_bundle(
        TpuOpCode::Clamp,
        ElementType::S64,
        &[&s64_c, &s64_t, &s64_f],
    ));
    assert_eq!(s64_clamped, vec![20, 10]);

    // Sysfs PCIe scanner & resource BAR parser
    assert_eq!(
        PciDeviceEnumerator::parse_sysfs_resource_bar_size(
            "0x00000000fe000000 0x00000000fe0fffff 0x00040200\n0x0 0x0 0x0\n0x0000001000000000 0x00000010ffffffff 0x0014220c\n",
            0
        ),
        Some(0x0010_0000)
    );
    assert_eq!(
        PciDeviceEnumerator::parse_sysfs_resource_bar_size("0x0 0x0 0x0\n", 0),
        None
    );
    assert!(scan_sysfs_pci_tpu_devices(std::path::Path::new("/nonexistent/sysfs/path")).is_err());
    let tmp_sysfs =
        std::env::temp_dir().join(format!("libtpu_pci_bdf_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_sysfs);
    let bdf_dir = tmp_sysfs.join("0000-00-04.0");
    let _ = std::fs::create_dir_all(&bdf_dir);
    let _ = std::fs::write(bdf_dir.join("vendor"), "0x1ae0\n");
    let _ = std::fs::write(bdf_dir.join("device"), "0x006f\n");
    let _ = std::fs::write(
        bdf_dir.join("resource"),
        "0x00000000fe000000 0x00000000fe0fffff 0x00040200\n0x0 0x0 0x0\n0x0000001000000000 0x00000010ffffffff 0x0014220c\n",
    );
    let bdfs = scan_sysfs_pci_tpu_devices(&tmp_sysfs);
    assert!(bdfs.is_ok());
    assert_eq!(bdfs.unwrap_or_default().len(), 1);
    let disc = discover_pcie_tpu_devices_from_sysfs(&tmp_sysfs);
    assert_eq!(disc.len(), 1);

    // Test create_default_hal_with_sysfs when a real POSIX device node file exists in tmp_dev
    let tmp_dev = tmp_sysfs.join("dev");
    let _ = std::fs::create_dir_all(tmp_dev.join("vfio"));
    let _ = std::fs::write(tmp_dev.join("accel0"), [0_u8; 64]);
    let _ = std::fs::write(tmp_dev.join("vfio").join("0"), [0_u8; 64]);
    let real_cfg = TpuInitConfig {
        generation: TpuGeneration::V6e,
        ..TpuInitConfig::default()
    };
    let fallback_hal = create_default_hal_with_sysfs(&real_cfg, &tmp_sysfs, &tmp_dev);
    assert!(fallback_hal.discover_topology().is_ok());
    // Create `vfio` marker so `driver_mode == KernelDriverMode::Vfio` succeeds via PosixKernelDriverBackend
    let _ = std::fs::write(bdf_dir.join("vfio"), "");
    let posix_hal = create_default_hal_with_sysfs(&real_cfg, &tmp_sysfs, &tmp_dev);
    assert!(posix_hal.discover_topology().is_ok());
    // Also test when `--tpu_driver_mode=simulated` is set
    let mut sim_cfg = real_cfg.clone();
    sim_cfg
        .extra_flags
        .insert(String::from("--tpu_driver_mode"), String::from("simulated"));
    let sim_hal_from_sysfs = create_default_hal_with_sysfs(&sim_cfg, &tmp_sysfs, &tmp_dev);
    assert!(sim_hal_from_sysfs.discover_topology().is_ok());

    // Also test LinuxDeviceHal::execute_program with a SparseCore program (Gather / sparse_core)
    let emu_hal_res = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        EmulatedKernelDriverBackend::default(),
        &real_cfg,
    );
    assert!(emu_hal_res.is_ok());
    if let Ok(emu_hal) = emu_hal_res {
        let in_addr = emu_hal
            .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        let out_addr = emu_hal
            .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        let sc_res = CompiledProgram::compile(
                "hlo",
                b"HloModule sc\nENTRY main {\n  p = f32[4] parameter(0)\n  ROOT r = f32[4] add(p, p)\n}",
                b"",
            );
        assert!(sc_res.is_ok());
        if let Ok(mut sc_prog) = sc_res {
            sc_prog.mosaic_metadata.core_type = String::from("sparse_core");
            assert!(
                emu_hal
                    .execute_program(DeviceId(0), &sc_prog, &[in_addr], &[out_addr])
                    .is_ok()
            );
            sc_prog.mosaic_metadata.core_type.clear();
            if let Some(first_bundle) = sc_prog.instruction_bundles.first_mut() {
                first_bundle.opcode = TpuOpCode::Gather;
            }
            assert!(
                emu_hal
                    .execute_program(DeviceId(0), &sc_prog, &[in_addr], &[out_addr])
                    .is_ok()
            );
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_sysfs);

    let db_ring = HardwareDoorbellRing::default();
    assert_eq!(db_ring.capacity, 64);
    let mut small_ring = HardwareDoorbellRing::new(1);
    assert_eq!(
        small_ring.enqueue_and_ring_doorbell(HbmDmaRingDescriptor::default()),
        1
    );
    assert_eq!(
        small_ring.enqueue_and_ring_doorbell(HbmDmaRingDescriptor::default()),
        2
    );
    assert_eq!(small_ring.process_completions_and_signal_eventfd(), 1);
    assert_eq!(small_ring.process_completions_and_signal_eventfd(), 0);
    assert_eq!(small_ring.clone(), small_ring);
    assert_ne!(format!("{small_ring:?}"), "");

    let mut vm_st = TpuCoreVmState::new();
    vm_st.vreg_words[0] = 0x1234_5678;
    assert_eq!(vm_st.inspect_vreg_2d_lanes(0)[0][0], 0x1234_5678);
    vm_st
        .vreg_tiles
        .insert(1, vec![0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00]);
    let v1_lanes = vm_st.inspect_vreg_2d_lanes(1);
    assert_eq!(v1_lanes[0][0], 1);
    assert_eq!(v1_lanes[0][1], 2);
    assert_eq!(vm_st.inspect_gmr_tile(0), [0.0; 4]);

    let sort_keys = ElementType::F32.pack_from_f64_slice(&[3.0, 1.0, 4.0, 2.0]);
    let sort_vals = ElementType::F32.pack_from_f64_slice(&[30.0, 10.0, 40.0, 20.0]);
    let mut sort_attrs = InstructionAttrs {
        input_shapes: vec![Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2],
            dynamic_dims: vec![false, false],
            layout: MemoryLayout::default_tpu_tiled(2),
        }],
        reduce_dims: vec![1],
        comparison_direction: String::from("GT"),
        tuple_index: 1,
        ..InstructionAttrs::default()
    };
    let sorted_v = SimulatedTpuHal::eval_sort_nd(
        ElementType::F32,
        ElementType::F32,
        &[&sort_keys, &sort_vals],
        &sort_attrs,
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&sorted_v),
        vec![30.0, 10.0, 40.0, 20.0]
    );
    sort_attrs.comparison_direction = String::from("LT");
    sort_attrs.tuple_index = 0;
    let sorted_k = SimulatedTpuHal::eval_sort_nd(
        ElementType::F32,
        ElementType::F32,
        &[&sort_keys, &sort_vals],
        &sort_attrs,
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&sorted_k),
        vec![1.0, 3.0, 2.0, 4.0]
    );

    let sas_op = ElementType::F32.pack_from_f64_slice(&[4.0, 1.0, 2.0, 8.0]);
    let sas_src = ElementType::F32.pack_from_f64_slice(&[5.0, 7.0]);
    let sas_init = ElementType::F32.pack_from_f64_slice(&[0.0]);
    for red_kind in [
        CollectiveReductionOp::Min,
        CollectiveReductionOp::Max,
        CollectiveReductionOp::Product,
        CollectiveReductionOp::Sum,
    ] {
        let sas_out = SimulatedTpuHal::eval_select_and_scatter_nd(
            ElementType::F32,
            &[&sas_op, &sas_src, &sas_init],
            &InstructionAttrs {
                reduce_op_kind: red_kind,
                window_dims: vec![2],
                window_strides: vec![2],
                ..InstructionAttrs::default()
            },
        );
        assert_eq!(sas_out.len(), sas_op.len());
    }

    // Test GasketTwoLevelPageTable (SimpleLinear & ExtendedTwoLevel), translate_iova, and unmap_pages
    let mut pt = GasketTwoLevelPageTable::new(0, 128, 64);
    assert_eq!(pt.clone(), pt);
    assert_ne!(format!("{pt:?}"), "");
    pt.partition(32);
    assert_eq!(pt.simple_entries, 32);
    let e_lin = pt.map_pages(0x1000, 0x7FFF_0000, 4096, GasketPageTableMode::SimpleLinear);
    assert_eq!(e_lin.clone(), e_lin);
    assert_ne!(
        format!("{e_lin:?}{:?}", GasketPageTableMode::SimpleLinear),
        ""
    );
    assert_eq!(
        GasketPageTableMode::SimpleLinear.clone(),
        GasketPageTableMode::SimpleLinear
    );
    let e_ext = pt.map_pages(
        0x0020_0000,
        0x8000_0000,
        8192,
        GasketPageTableMode::ExtendedTwoLevel,
    );
    assert!(e_ext.l0_index >= 32);
    assert_eq!(pt.translate_iova(0x1080), Some((0x7FFF_0080, e_lin)));
    assert_eq!(pt.translate_iova(0x0500), None);
    assert_eq!(pt.translate_iova(0x9000), None);
    assert_eq!(pt.unmap_pages(0x1000), Some(e_lin));
    assert_eq!(pt.unmap_pages(0x1000), None);

    // Test LinuxDeviceHal::import_dmabuf_fd and poll_completion_or_snapshot_coredump
    if let Ok(dmabuf_hal) = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        EmulatedKernelDriverBackend::default(),
        &TpuInitConfig::default(),
    ) {
        assert!(dmabuf_hal.import_dmabuf_fd(-1, 0x1000).is_err());
        assert!(dmabuf_hal.import_dmabuf_fd(7, 0x1000).is_ok());
        dmabuf_hal.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 0);
        dmabuf_hal.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE, 10);
        assert_eq!(dmabuf_hal.poll_completion_or_snapshot_coredump(5), Ok(10));
        let err_snap = dmabuf_hal.poll_completion_or_snapshot_coredump(99);
        assert!(err_snap.is_err());
        if let Err((cd_bytes, st_bytes)) = err_snap {
            assert_ne!(cd_bytes, [] as [u8; 0]);
            assert_ne!(st_bytes, [] as [u8; 0]);
        }
        dmabuf_hal.write_bar0_csr(
            BAR0_CSR_TENSORCORE_STATUS,
            TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits(),
        );
        assert!(dmabuf_hal.poll_completion_or_snapshot_coredump(1).is_err());
    }

    // Test TpuCoreVmState::execute_imem_program & SparseCoreVmState::execute_sparse_program
    let mut imem_vm = TpuCoreVmState::new();
    let mut hbm_slice = vec![1_u8; 64];
    assert!(imem_vm.execute_imem_program(&[], &mut hbm_slice).is_err());
    assert!(
        imem_vm
            .execute_imem_program(&[0_u8; 10], &mut hbm_slice)
            .is_err()
    );
    if let Ok(prog_imem) =
        CompiledProgram::compile("mlir", b"module @vm_imem { stablehlo.add }", b"")
    {
        let alloc_rep = prog_imem.allocate_physical_registers(TpuGeneration::V5e);
        assert!(!alloc_rep.slot_to_vreg.is_empty());
        let mut bundles = prog_imem.encode_vliw_program();
        let base_b = bundles.first().copied().unwrap_or_default();
        if let Some(first_b) = bundles.first_mut() {
            first_b.dma_slot.dma_opcode = 1;
            first_b.dma_slot.src_space = 0;
            first_b.dma_slot.dst_space = 1;
        }
        // Add a conditional backward branch bundle and a Halt bundle
        let mut branch_b = base_b;
        branch_b.scalar_slots[0].opcode = 6;
        branch_b.scalar_slots[0].dst_sreg = 0;
        branch_b.scalar_slots[0].imm32 = 0;
        branch_b.dma_slot.dma_opcode = 2;
        branch_b.dma_slot.dst_space = 0;
        let mut halt_b = base_b;
        halt_b.scalar_slots[0].opcode = 7;
        bundles.push(branch_b);
        let mut raw_no_halt = Vec::with_capacity(bundles.len() * 64);
        for b in &bundles {
            raw_no_halt.extend_from_slice(&b.to_bytes());
        }
        imem_vm.preg[0] = false;
        assert!(
            imem_vm
                .execute_imem_program(&raw_no_halt, &mut hbm_slice)
                .is_ok()
        );
        bundles.push(halt_b);
        let mut raw_imem = Vec::with_capacity(bundles.len() * 64);
        for b in &bundles {
            raw_imem.extend_from_slice(&b.to_bytes());
        }
        imem_vm.preg[0] = true;
        // First test with preg[0] = false so it reaches Halt cleanly
        imem_vm.preg[0] = false;
        let rep_res = imem_vm.execute_imem_program(&raw_imem, &mut hbm_slice);
        assert!(rep_res.is_ok());
        if let Ok(rep) = rep_res {
            assert_eq!(rep.clone(), rep);
            assert_ne!(format!("{rep:?}"), "");
            assert!(rep.bundles_retired >= 2);
            assert!(rep.dma_transfers >= 1);
        }
        // Also test conditional branch taken (preg[0] = true on a forward jump to Halt)
        let last_idx = bundles.len() - 1;
        if let Some(first_b) = bundles.first_mut() {
            first_b.scalar_slots[0].opcode = 6;
            first_b.scalar_slots[0].dst_sreg = 0;
            first_b.scalar_slots[0].imm32 = u32::try_from(last_idx * 64).unwrap_or(64);
        }
        let mut raw_imem2 = Vec::with_capacity(bundles.len() * 64);
        for b in &bundles {
            raw_imem2.extend_from_slice(&b.to_bytes());
        }
        imem_vm.preg[0] = true;
        assert!(
            imem_vm
                .execute_imem_program(&raw_imem2, &mut hbm_slice)
                .is_ok()
        );

        // Test S0 opcodes 5 (S_BR), 8 (S_CALL), and 9 (S_RET)
        let mut call_b = crate::compiler::LloBundle::default();
        call_b.scalar_slots[0].opcode = 8;
        call_b.scalar_slots[0].imm32 = 128;
        let mut br_b = crate::compiler::LloBundle::default();
        br_b.scalar_slots[0].opcode = 5;
        br_b.scalar_slots[0].imm32 = 192;
        let mut ret_b = crate::compiler::LloBundle::default();
        ret_b.scalar_slots[0].opcode = 9;
        let mut halt_end = crate::compiler::LloBundle::default();
        halt_end.scalar_slots[0].opcode = 7;
        let mut call_ret_imem = Vec::new();
        for b in [call_b, br_b, ret_b, halt_end] {
            call_ret_imem.extend_from_slice(&b.to_bytes());
        }
        assert!(
            imem_vm
                .execute_imem_program(&call_ret_imem, &mut hbm_slice)
                .is_ok()
        );
    }
}
