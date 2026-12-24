//! `SimulatedTpuHal` topology, memory lifecycle, lock poisoning, and opcode tests.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_simulated_hal_topology_and_memory() {
    let cfg = TpuInitConfig {
        host_bounds: ChipCoordinates::new(2, 1, 1),
        chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
        visible_devices: Some(vec![DeviceId(0), DeviceId(1)]),
        ..TpuInitConfig::default()
    };

    let hal = SimulatedTpuHal::new(&cfg);
    assert_ne!(format!("{hal:?}"), "");
    let topo = hal.discover_topology();
    assert!(topo.is_ok());
    if let Ok(t) = topo {
        assert_eq!(t.devices.len(), 2);
        if let Some(d0) = t.devices.first() {
            assert!(d0.is_addressable);
            assert_ne!(format!("{d0:?}"), "");
        }
        if let Some(d1) = t.devices.get(1) {
            assert!(!d1.is_addressable);
        }
        assert_ne!(format!("{t:?}"), "");
    }

    let filtered_cfg = TpuInitConfig {
        visible_devices: Some(vec![DeviceId(0)]),
        ..TpuInitConfig::default()
    };
    let filtered_hal = SimulatedTpuHal::new(&filtered_cfg);
    assert_eq!(
        filtered_hal
            .discover_topology()
            .ok()
            .map(|t| t.devices.len()),
        Some(1)
    );

    let a1 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(512));
    assert!(a1.is_ok());
    let a2 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256));
    assert!(a2.is_ok());
    assert!(
        hal.allocate_device_memory(DeviceId(99), MemoryKind::DeviceHbm, ByteSize(256))
            .is_err()
    );

    let addr1 = a1.unwrap_or(DeviceAddress(0));
    let addr2 = a2.unwrap_or(DeviceAddress(0));

    assert!(
        hal.write_device_memory(DeviceId(0), addr1, &[1, 2, 3, 4])
            .is_ok()
    );
    assert!(hal.write_device_memory(DeviceId(99), addr1, &[1]).is_err());
    assert!(
        hal.write_device_memory(DeviceId(0), DeviceAddress(0xdead), &[1])
            .is_err()
    );
    assert!(
        hal.write_device_memory(DeviceId(0), addr1, &vec![0_u8; 1024])
            .is_err()
    );

    let mut read_buf = [0_u8; 4];
    assert!(
        hal.read_device_memory(DeviceId(0), addr1, &mut read_buf)
            .is_ok()
    );
    assert_eq!(read_buf, [1, 2, 3, 4]);
    assert!(
        hal.read_device_memory(DeviceId(99), addr1, &mut read_buf)
            .is_err()
    );
    assert!(
        hal.read_device_memory(DeviceId(0), DeviceAddress(0xdead), &mut read_buf)
            .is_err()
    );
    let mut huge_buf = vec![0_u8; 1024];
    assert!(
        hal.read_device_memory(DeviceId(0), addr1, &mut huge_buf)
            .is_err()
    );

    assert!(
        hal.copy_device_to_device(DeviceId(0), addr1, DeviceId(0), addr2, ByteSize(4))
            .is_ok()
    );
    assert!(
        hal.copy_device_to_device(DeviceId(99), addr1, DeviceId(0), addr2, ByteSize(4))
            .is_err()
    );

    let stats = hal.memory_stats(DeviceId(0));
    assert!(stats.is_ok());
    if let Ok(s) = stats {
        assert_eq!(s.num_allocs, 2);
        assert_ne!(format!("{s:?}"), "");
    }
    assert!(hal.memory_stats(DeviceId(99)).is_err());
    assert!(hal.clear_memory_stats(DeviceId(0)).is_ok());
    assert!(hal.clear_memory_stats(DeviceId(99)).is_err());

    assert!(hal.deallocate_device_memory(DeviceId(0), addr1).is_ok());
    assert!(hal.deallocate_device_memory(DeviceId(0), addr1).is_err());
    assert!(hal.deallocate_device_memory(DeviceId(99), addr2).is_err());
    assert!(hal.deallocate_device_memory(DeviceId(0), addr2).is_ok());

    assert!(hal.set_device_capacity(DeviceId(0), ByteSize(512)).is_ok());
    assert!(
        hal.set_device_capacity(DeviceId(99), ByteSize(512))
            .is_err()
    );
    assert!(
        hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(1024))
            .is_err()
    );
}

#[test]
fn test_simulated_hal_lock_poisoning() {
    let hal = Arc::new(SimulatedTpuHal::new(&TpuInitConfig::default()));
    hal.devices_poisoned.store(true, Ordering::Release);
    assert!(hal.set_device_capacity(DeviceId(0), ByteSize(256)).is_err());
    assert!(
        hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
            .is_err()
    );
    assert!(
        hal.deallocate_device_memory(DeviceId(0), DeviceAddress(0))
            .is_err()
    );
    assert!(
        hal.write_device_memory(DeviceId(0), DeviceAddress(0), &[1])
            .is_err()
    );
    let mut buf = [0_u8; 1];
    assert!(
        hal.read_device_memory(DeviceId(0), DeviceAddress(0), &mut buf)
            .is_err()
    );
    if let Ok(prog) = CompiledProgram::compile("mlir", b"return", b"") {
        assert!(hal.execute_program(DeviceId(0), &prog, &[], &[]).is_err());
    }
    assert!(hal.memory_stats(DeviceId(0)).is_err());
    assert!(hal.clear_memory_stats(DeviceId(0)).is_err());
    assert!(hal.poison_device(DeviceId(0), String::from("err")).is_err());
    assert!(
        hal.execute_collective(TpuOpCode::AllReduceSumF32, ElementType::F32, &[], 4)
            .is_err()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_simulated_hal_execute_all_opcodes() {
    let cfg = TpuInitConfig::default();
    let hal = SimulatedTpuHal::new(&cfg);
    let in0 = hal
        .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
        .unwrap_or(DeviceAddress(0));
    let in1 = hal
        .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
        .unwrap_or(DeviceAddress(0));
    let out = hal
        .allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))
        .unwrap_or(DeviceAddress(0));

    let mut b0 = Vec::new();
    let mut b1 = Vec::new();
    for f in [1.5_f32, 2.0, 3.0, 4.0] {
        b0.extend_from_slice(&f.to_le_bytes());
    }
    for f in [10.0_f32, 20.0, 30.0, 40.0] {
        b1.extend_from_slice(&f.to_le_bytes());
    }
    assert!(hal.write_device_memory(DeviceId(0), in0, &b0).is_ok());
    assert!(hal.write_device_memory(DeviceId(0), in1, &b1).is_ok());
    let non_sq = SimulatedTpuHal::eval_binary_op(
        TpuOpCode::DotGeneralF32,
        ElementType::F32,
        &[0_u8; 8],
        &[0_u8; 8],
    );
    assert_eq!(non_sq.len(), 8);
    let one_shape_attrs = InstructionAttrs {
        input_shapes: vec![Shape {
            element_type: ElementType::F32,
            dims: vec![2, 2],
            dynamic_dims: vec![false; 2],
            layout: MemoryLayout::default_tpu_tiled(2),
        }],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_dot_general(
            ElementType::F32,
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 0.0, 0.0, 1.0],
            &one_shape_attrs,
        )
        .len(),
        16
    );
    let two_shape_attrs = InstructionAttrs {
        input_shapes: vec![
            Shape {
                element_type: ElementType::F32,
                dims: vec![1, 2],
                dynamic_dims: vec![false; 2],
                layout: MemoryLayout::default_tpu_tiled(2),
            },
            Shape {
                element_type: ElementType::F32,
                dims: vec![2],
                dynamic_dims: vec![false; 1],
                layout: MemoryLayout::default_tpu_tiled(1),
            },
        ],
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_dot_general(
            ElementType::F32,
            &[1.0, 2.0],
            &[3.0, 4.0],
            &two_shape_attrs,
        )
        .len(),
        8
    );
    assert_eq!(
            SimulatedTpuHal::eval_dot_general(
                ElementType::F32,
                &[],
                &[],
                &InstructionAttrs::default(),
            )
            .len(),
            0
        );
    assert_eq!(
        SimulatedTpuHal::eval_dot_general(
            ElementType::F32,
            &[1.0, 2.0],
            &[3.0, 4.0],
            &InstructionAttrs::default(),
        )
        .len(),
        8
    );
    let nd_dot_attrs = InstructionAttrs {
        dot_lhs_batch_dims: vec![0],
        dot_rhs_batch_dims: vec![0],
        dot_lhs_contracting_dims: vec![2],
        dot_rhs_contracting_dims: vec![1],
        input_shapes: vec![
            Shape {
                element_type: ElementType::F32,
                dims: vec![1, 2, 2],
                dynamic_dims: vec![false; 3],
                layout: MemoryLayout::default_tpu_tiled(3),
            },
            Shape {
                element_type: ElementType::F32,
                dims: vec![1, 2, 2],
                dynamic_dims: vec![false; 3],
                layout: MemoryLayout::default_tpu_tiled(3),
            },
        ],
        output_shape: None,
        ..InstructionAttrs::default()
    };
    assert_eq!(
        SimulatedTpuHal::eval_dot_general(
            ElementType::F32,
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 0.0, 0.0, 1.0],
            &nd_dot_attrs,
        )
        .len(),
        16
    );
    assert_eq!(
        SimulatedTpuHal::eval_pad_with_attrs(
            ElementType::F32,
            &[1.0, 2.0],
            0.5,
            &InstructionAttrs::default(),
        )
        .len(),
        8
    );
    let pad_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Pad,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            pad_edge_low: vec![1],
            pad_edge_high: vec![2],
            pad_interior: vec![1],
            input_shapes: vec![Shape {
                element_type: ElementType::F32,
                dims: vec![2],
                dynamic_dims: vec![false],
                layout: MemoryLayout::default_tpu_tiled(1),
            }],
            output_shape: None,
            ..InstructionAttrs::default()
        },
    };
    let pad_in = ElementType::F32.pack_from_f64_slice(&[10.0, 20.0]);
    let pad_v = ElementType::F32.pack_from_f64_slice(&[9.0]);
    let pad_res = ElementType::F32.unpack_to_f64_vec(&SimulatedTpuHal::eval_bundle_with_attrs(
        &pad_bundle,
        ElementType::F32,
        &[&pad_in, &pad_v],
    ));
    assert_eq!(pad_res, vec![9.0, 10.0, 9.0, 20.0, 9.0, 9.0]);

    for r_op in [
        TpuOpCode::ReduceSumF32,
        TpuOpCode::ReduceMax,
        TpuOpCode::ReduceMin,
    ] {
        let red_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: r_op,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                reduce_dims: vec![1],
                input_shapes: vec![Shape {
                    element_type: ElementType::F32,
                    dims: vec![2, 2],
                    dynamic_dims: vec![false; 2],
                    layout: MemoryLayout::default_tpu_tiled(2),
                }],
                output_shape: Some(Shape {
                    element_type: ElementType::F32,
                    dims: vec![2],
                    dynamic_dims: vec![false],
                    layout: MemoryLayout::default_tpu_tiled(1),
                }),
                ..InstructionAttrs::default()
            },
        };
        let red_in = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(&red_bundle, ElementType::F32, &[&red_in])
                .len(),
            8
        );
    }

    for src in [
            b"module @id { return }" as &[u8],
            b"module @add { stablehlo.add }",
            b"module @mul { mul_f32 }",
            b"module @sub { sub_f32 }",
            b"module @div { div_f32 }",
            b"module @max { max_f32 }",
            b"module @min { min_f32 }",
            b"module @dot { dot_general }",
            b"module @neg { neg_f32 }",
            b"module @exp { exp_f32 }",
            b"module @tanh { tanh_f32 }",
            b"module @erf { erf }",
            b"module @abs { abs }",
            b"module @log { log }",
            b"module @sqrt { sqrt }",
            b"module @rsqrt { rsqrt }",
            b"module @sin { sine }",
            b"module @cos { cosine }",
            b"module @flr { floor }",
            b"module @cel { ceil }",
            b"module @not { not }",
            b"module @rem { remainder }",
            b"module @and { and }",
            b"module @or { or }",
            b"module @ceq { compare_eq }",
            b"module @clt { compare_lt }",
            b"module @cgt { compare_gt }",
            b"module @sel { select }",
            b"module @iot { iota }",
            b"module @rev { reverse }",
            b"module @rmx { reduce_max }",
            b"module @rmn { reduce_min }",
            b"module @rsh { reshape }",
            b"module @trp { transpose }",
            b"module @brd { broadcast_in_dim }",
            b"module @slc { slice }",
            b"module @cat { concatenate }",
            b"module @cvt { convert }",
            b"module @cst { constant }",
            b"module @ag { all_gather }",
            b"module @rs { reduce_scatter }",
            b"module @red { reduce_sum }",
            b"module @ar { all_reduce }",
            b"module @cc { custom_call }",
            b"module @adds { s32_add }",
            b"module @xor { xor_u8 }",
            b"module @dag { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
 %0 = stablehlo.multiply %0, %arg1 : tensor<4xf32> } }",
            b"module @rect_dot { func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x2xf32>) -> tensor<2x2xf32> { %0 = stablehlo.dot_general %arg0, %arg1 : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
 return %0 : tensor<2x2xf32> } }",
            b"module @batch_dot { func.func @main(%arg0: tensor<2x2x2xf32>, %arg1: tensor<2x2x2xf32>) -> tensor<2x2x2xf32> { %0 = stablehlo.dot_general %arg0, %arg1 : (tensor<2x2x2xf32>, tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
 return %0 : tensor<2x2x2xf32> } }",
            b"module @vec_dot { func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> tensor<3xf32> { %0 = stablehlo.dot_general %arg0, %arg1 : (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
 return %0 : tensor<3xf32> } }",
            b"module @sq_dot { func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.dot_general %arg0, %arg1 : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
 return %0 : tensor<4xf32> } }",
            b"HloModule hlo_eq=1
ENTRY main {
 p0 = f32[4] parameter(0)
 ROOT r = f32[4] negate(p0)
}",
            b"module @trp_nd { func.func @main(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> { %0 = stablehlo.transpose %arg0, permutation = [1, 0] : tensor<2x2xf32>
 return %0 : tensor<2x2xf32> } }",
            b"module @trp_def { func.func @main(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> { %0 = stablehlo.transpose %arg0 : tensor<2x2xf32>
 return %0 : tensor<2x2xf32> } }",
            b"module @brd_nd { func.func @main(%arg0: tensor<2xf32>) -> tensor<2x2xf32> { %0 = stablehlo.broadcast_in_dim %arg0, broadcast_dimensions = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
 return %0 : tensor<2x2xf32> } }",
            b"module @slc_nd { func.func @main(%arg0: tensor<4xf32>) -> tensor<2xf32> { %0 = stablehlo.slice %arg0, start_indices = [1], limit_indices = [3], strides = [1] : (tensor<4xf32>) -> tensor<2xf32>
 return %0 : tensor<2xf32> } }",
            b"module @slc_strided { func.func @main(%arg0: tensor<4xf32>) -> tensor<2xf32> { %0 = stablehlo.slice %arg0, start_indices = [0], limit_indices = [4], strides = [2] : (tensor<4xf32>) -> tensor<2xf32>
 return %0 : tensor<2xf32> } }",
            b"module @cst_dense { func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.constant dense<3.0> : tensor<4xf32>
 return %0 : tensor<4xf32> } }",
            b"module @cat_ax1 { func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x4xf32> { %0 = stablehlo.concatenate %arg0, %arg1, dimension = 1 : tensor<2x4xf32>
 return %0 : tensor<2x4xf32> } }",
            b"HloModule hlo_params
ENTRY main {
 p0 = f32[4] parameter(0)
 ROOT r = f32[4] negate(p0)
}",
        ] {
            if let Ok(prog) = CompiledProgram::compile("mlir", src, b"") {
                assert!(hal
                    .execute_program(DeviceId(0), &prog, &[in0, in1, in0], &[out])
                    .is_ok());
            }
        }
    assert_eq!(
        SimulatedTpuHal::eval_unary_op(TpuOpCode::Iota, ElementType::F32, &[0_u8; 8]).len(),
        8
    );
    assert_eq!(
        SimulatedTpuHal::eval_unary_op(TpuOpCode::ReduceMax, ElementType::F32, &[0_u8; 8]).len(),
        8
    );
    assert_eq!(
        SimulatedTpuHal::eval_unary_op(TpuOpCode::ReduceMin, ElementType::F32, &[0_u8; 8]).len(),
        8
    );
    assert_eq!(
        SimulatedTpuHal::eval_unary_op(TpuOpCode::ReduceSumF32, ElementType::F32, &[0_u8; 8]).len(),
        8
    );
    for u_op in [
        TpuOpCode::PopulationCount,
        TpuOpCode::CountLeadingZeros,
        TpuOpCode::Sort,
        TpuOpCode::RngBitGenerator,
        TpuOpCode::ReduceWindow,
        TpuOpCode::Expm1,
        TpuOpCode::Log1p,
        TpuOpCode::Logistic,
        TpuOpCode::Tan,
        TpuOpCode::Cbrt,
        TpuOpCode::IsFinite,
        TpuOpCode::RoundNearestEven,
        TpuOpCode::RoundNearestAfz,
        TpuOpCode::UniformQuantize,
        TpuOpCode::UniformDequantize,
        TpuOpCode::TopK,
        TpuOpCode::Cholesky,
        TpuOpCode::Fft,
        TpuOpCode::CollectivePermute,
        TpuOpCode::AllToAll,
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_unary_op(u_op, ElementType::S32, &[1_u8, 0, 0, 0, 2, 0, 0, 0])
                .len(),
            8
        );
    }
    // Test Sign (-1, 0, +1) and 2x2 Cholesky
    let sign_in = ElementType::F32.pack_from_f64_slice(&[-2.0, 0.0, 3.0]);
    let sign_out = ElementType::F32.unpack_to_f64_vec(&SimulatedTpuHal::eval_unary_op(
        TpuOpCode::Sign,
        ElementType::F32,
        &sign_in,
    ));
    assert_eq!(sign_out, vec![-1.0, 0.0, 1.0]);
    let chol_in = ElementType::F32.pack_from_f64_slice(&[4.0, 2.0, 2.0, 5.0]);
    let chol_out = ElementType::F32.unpack_to_f64_vec(&SimulatedTpuHal::eval_unary_op(
        TpuOpCode::Cholesky,
        ElementType::F32,
        &chol_in,
    ));
    assert_eq!(chol_out, vec![2.0, 0.0, 1.0, 2.0]);

    // Test C64/C128 complex multiply, divide, and DotGeneral
    // (1 + 2i) * (3 + 4i) = (3 - 8) + (4 + 6)i = -5 + 10i
    let c64_a = ElementType::C64.pack_from_f64_slice(&[1.0, 2.0, 2.0, 1.0]);
    let c64_b = ElementType::C64.pack_from_f64_slice(&[3.0, 4.0, 0.0, 0.0]);
    let c64_mul_bytes =
        SimulatedTpuHal::eval_binary_op(TpuOpCode::MulF32, ElementType::C64, &c64_a, &c64_b);
    let c64_mul = ElementType::C64.unpack_to_f64_vec(&c64_mul_bytes);
    assert_eq!(c64_mul, vec![-5.0, 10.0, 0.0, 0.0]);
    let c64_div = ElementType::C64.unpack_to_f64_vec(&SimulatedTpuHal::eval_binary_op(
        TpuOpCode::DivF32,
        ElementType::C64,
        &c64_mul_bytes,
        &c64_b,
    ));
    assert_eq!(c64_div, vec![1.0, 2.0, 0.0, 0.0]);
    let c128_dot = SimulatedTpuHal::eval_dot_general(
        ElementType::C128,
        &[1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
        &[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0],
        &InstructionAttrs::default(),
    );
    let c128_dot_unpacked = ElementType::C128.unpack_to_f64_vec(&c128_dot);
    assert_eq!(
        c128_dot_unpacked,
        vec![-5.0, 10.0, 0.0, 0.0, 0.0, 0.0, -5.0, 10.0]
    );
    let c64_dot_1d = SimulatedTpuHal::eval_dot_general(
        ElementType::C64,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        &InstructionAttrs::default(),
    );
    assert_eq!(
        ElementType::C64.unpack_to_f64_vec(&c64_dot_1d),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );

    // Test N-D Concatenate along axis 1 with explicit input_shapes and output_shape
    let cat_nd_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Concatenate,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            concat_dim: 1,
            input_shapes: vec![
                Shape {
                    element_type: ElementType::F32,
                    dims: vec![2, 1],
                    dynamic_dims: vec![false, false],
                    layout: MemoryLayout::default_tpu_tiled(2),
                },
                Shape {
                    element_type: ElementType::F32,
                    dims: vec![2, 1],
                    dynamic_dims: vec![false, false],
                    layout: MemoryLayout::default_tpu_tiled(2),
                },
            ],
            output_shape: Some(Shape {
                element_type: ElementType::F32,
                dims: vec![2, 2],
                dynamic_dims: vec![false, false],
                layout: MemoryLayout::default_tpu_tiled(2),
            }),
            ..InstructionAttrs::default()
        },
    };
    let cat_in0 = ElementType::F32.pack_from_f64_slice(&[1.0, 3.0]);
    let cat_in1 = ElementType::F32.pack_from_f64_slice(&[2.0, 4.0]);
    let cat_nd_out = ElementType::F32.unpack_to_f64_vec(&SimulatedTpuHal::eval_bundle_with_attrs(
        &cat_nd_bundle,
        ElementType::F32,
        &[&cat_in0, &cat_in1],
    ));
    assert_eq!(cat_nd_out, vec![1.0, 2.0, 3.0, 4.0]);

    // Test Phase 4 numerical algorithms: Complex FFT/IFFT, Threefry2x32, Philox4x32-10, BatchNorm, SelectAndScatter, Complex/Real/Imag, While/Conditional/Call
    let tf_out = SimulatedTpuHal::threefry2x32([1, 2], [3, 4]);
    assert_eq!(tf_out, SimulatedTpuHal::threefry2x32([1, 2], [3, 4]));
    assert_ne!(tf_out, [0, 0]);
    let ph_out = SimulatedTpuHal::philox4x32_10([1, 2], [3, 4, 5, 6]);
    assert_eq!(ph_out, SimulatedTpuHal::philox4x32_10([1, 2], [3, 4, 5, 6]));
    assert_ne!(ph_out, [0, 0, 0, 0]);

    let c64_forward = SimulatedTpuHal::eval_fft_with_mode(
        ElementType::C64,
        &[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0],
        "FFT",
    );
    let c64_fft_vals = ElementType::C64.unpack_to_f64_vec(&c64_forward);
    let c64_inverse = SimulatedTpuHal::eval_fft_with_mode(ElementType::C64, &c64_fft_vals, "IFFT");
    let c64_roundtrip = ElementType::C64.unpack_to_f64_vec(&c64_inverse);
    assert!((c64_roundtrip.first().copied().unwrap_or(0.0) - 1.0).abs() < 1e-4);
    let f32_inverse =
        SimulatedTpuHal::eval_fft_with_mode(ElementType::F32, &[1.0, 2.0, 3.0, 4.0], "IRFFT");
    assert_eq!(f32_inverse.len(), 16);
    let f32_real_fft =
        SimulatedTpuHal::eval_fft_with_mode(ElementType::F32, &[1.0, 2.0, 3.0, 4.0], "RFFT");
    assert_eq!(f32_real_fft.len(), 16);

    let fft_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Fft,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            custom_call_target: String::from("FFT"),
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&fft_bundle, ElementType::F32, &[&cat_in0]).len(),
        8
    );

    for bn_op in [
        TpuOpCode::BatchNormInference,
        TpuOpCode::BatchNormTraining,
        TpuOpCode::BatchNormGrad,
        TpuOpCode::SelectAndScatter,
    ] {
        let bn_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: bn_op,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 1,
            attrs: InstructionAttrs::default(),
        };
        assert_eq!(
            SimulatedTpuHal::eval_bundle_with_attrs(
                &bn_bundle,
                ElementType::F32,
                &[&cat_in0, &cat_in1, &cat_in0]
            )
            .len(),
            8
        );
    }

    let cplx_bytes =
        SimulatedTpuHal::eval_bundle(TpuOpCode::Complex, ElementType::C64, &[&cat_in0, &cat_in1]);
    assert_eq!(cplx_bytes.len(), 16);
    assert_eq!(
        SimulatedTpuHal::eval_unary_op(TpuOpCode::Real, ElementType::F32, &cplx_bytes).len(),
        8
    );
    assert_eq!(
        SimulatedTpuHal::eval_unary_op(TpuOpCode::Imag, ElementType::F32, &cplx_bytes).len(),
        8
    );
    for new_u_op in [
        TpuOpCode::ReplicaId,
        TpuOpCode::PartitionId,
        TpuOpCode::AfterAll,
        TpuOpCode::BitcastConvert,
        TpuOpCode::OptimizationBarrier,
        TpuOpCode::Tuple,
        TpuOpCode::GetTupleElement,
        TpuOpCode::Infeed,
        TpuOpCode::Outfeed,
        TpuOpCode::Send,
        TpuOpCode::Recv,
        TpuOpCode::While,
        TpuOpCode::Conditional,
        TpuOpCode::Call,
    ] {
        assert_ne!(
            SimulatedTpuHal::eval_unary_op(new_u_op, ElementType::F32, &cat_in0).len(),
            0
        );
    }

    let while_bundle = TpuInstructionBundle {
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
    let while_out = ElementType::F32.unpack_to_f64_vec(&SimulatedTpuHal::eval_bundle_with_attrs(
        &while_bundle,
        ElementType::F32,
        &[&cat_in0],
    ));
    assert_eq!(while_out, vec![-1.0, -3.0]);

    let conv_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Convolution,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            window_strides: vec![1],
            rhs_dilation: vec![1],
            ..InstructionAttrs::default()
        },
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(
            &conv_bundle,
            ElementType::F32,
            &[&cat_in0, &cat_in1]
        )
        .len(),
        8
    );

    let branch_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Conditional,
        operand_slots: vec![0, 1],
        output_slot: 2,
        sync_flag_id: 1,
        attrs: InstructionAttrs {
            sub_computations: vec![
                vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::NegF32,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs::default(),
                }],
                vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::Identity,
                    operand_slots: vec![0],
                    output_slot: 0,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs::default(),
                }],
            ],
            ..InstructionAttrs::default()
        },
    };
    let cond_true = ElementType::F32.unpack_to_f64_vec(&SimulatedTpuHal::eval_bundle_with_attrs(
        &branch_bundle,
        ElementType::F32,
        &[&cat_in0, &cat_in1],
    ));
    assert_eq!(cond_true, vec![-2.0, -4.0]);
    let zero_pred = ElementType::F32.pack_from_f64_slice(&[0.0, 0.0]);
    let cond_false = ElementType::F32.unpack_to_f64_vec(&SimulatedTpuHal::eval_bundle_with_attrs(
        &branch_bundle,
        ElementType::F32,
        &[&zero_pred, &cat_in1],
    ));
    assert_eq!(cond_false, vec![2.0, 4.0]);

    for b_op in [
        TpuOpCode::ShiftLeft,
        TpuOpCode::ShiftRightArithmetic,
        TpuOpCode::ShiftRightLogical,
        TpuOpCode::Convolution,
        TpuOpCode::Gather,
        TpuOpCode::DynamicSlice,
        TpuOpCode::Atan2,
        TpuOpCode::Pow,
        TpuOpCode::Pad,
        TpuOpCode::TriangularSolve,
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_binary_op(b_op, ElementType::F32, &[0_u8; 8], &[0_u8; 8]).len(),
            8
        );
    }
    // Test 2x2 TriangularSolve (both non-zero and zero diagonal branches) and non-2x2 non-zero diagonal
    let tri_l = ElementType::F32.pack_from_f64_slice(&[2.0, 0.0, 1.0, 2.0]);
    let tri_b = ElementType::F32.pack_from_f64_slice(&[4.0, 6.0, 4.0, 7.0]);
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::TriangularSolve,
            ElementType::F32,
            &tri_l,
            &tri_b
        )
        .len(),
        16
    );
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::TriangularSolve,
            ElementType::F32,
            &[0_u8; 16],
            &tri_b
        )
        .len(),
        16
    );
    let tri_diag_l = ElementType::F32.pack_from_f64_slice(&[2.0, 0.0]);
    let tri_diag_b = ElementType::F32.pack_from_f64_slice(&[4.0, 6.0]);
    assert_eq!(
        SimulatedTpuHal::eval_binary_op(
            TpuOpCode::TriangularSolve,
            ElementType::F32,
            &tri_diag_l,
            &tri_diag_b
        )
        .len(),
        8
    );

    for t_op in [
        TpuOpCode::Scatter,
        TpuOpCode::DynamicUpdateSlice,
        TpuOpCode::Clamp,
    ] {
        assert_eq!(
            SimulatedTpuHal::eval_bundle(
                t_op,
                ElementType::F32,
                &[&[0_u8; 8], &[0_u8; 8], &[0_u8; 8]]
            )
            .len(),
            8
        );
    }
    let no_shape_iota = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Iota,
        operand_slots: vec![0],
        output_slot: 1,
        sync_flag_id: 1,
        attrs: InstructionAttrs::default(),
    };
    assert_eq!(
        SimulatedTpuHal::eval_bundle_with_attrs(&no_shape_iota, ElementType::F32, &[&[0_u8; 8]])
            .len(),
        8
    );

    // Test cross-device collective execution (AllReduce, AllGather, ReduceScatter)
    for col_op in [
        TpuOpCode::AllReduceSumF32,
        TpuOpCode::AllGather,
        TpuOpCode::ReduceScatter,
        TpuOpCode::CollectivePermute,
        TpuOpCode::AllToAll,
    ] {
        assert!(
            hal.execute_collective(
                col_op,
                ElementType::F32,
                &[(DeviceId(0), in0, out), (DeviceId(0), in1, out)],
                4,
            )
            .is_ok()
        );
    }
    assert!(
        hal.execute_collective(
            TpuOpCode::AllReduceSumF32,
            ElementType::F32,
            &[(DeviceId(99), in0, out)],
            4,
        )
        .is_err()
    );
    assert!(
        hal.execute_collective(
            TpuOpCode::AllReduceSumF32,
            ElementType::F32,
            &[(DeviceId(0), DeviceAddress(0xdead), out)],
            4,
        )
        .is_err()
    );
    assert!(
        hal.execute_collective(
            TpuOpCode::AllReduceSumF32,
            ElementType::F32,
            &[(DeviceId(0), in0, DeviceAddress(0xdead))],
            4,
        )
        .is_err()
    );

    if let Ok(id_prog) = CompiledProgram::compile("mlir", b"return", b"") {
        assert!(
            hal.execute_program(DeviceId(99), &id_prog, &[in0], &[out])
                .is_err()
        );
        assert!(
            hal.execute_program(DeviceId(0), &id_prog, &[in0], &[])
                .is_err()
        );
        assert!(
            hal.execute_program(DeviceId(0), &id_prog, &[], &[out])
                .is_err()
        );
        assert!(
            hal.execute_program(DeviceId(0), &id_prog, &[DeviceAddress(0xdead)], &[out])
                .is_err()
        );
        assert!(
            hal.execute_program(DeviceId(0), &id_prog, &[in0], &[DeviceAddress(0xdead)])
                .is_err()
        );
    }
    if let Ok(add_prog) = CompiledProgram::compile("mlir", b"add", b"") {
        assert!(
            hal.execute_program(DeviceId(0), &add_prog, &[in0], &[out])
                .is_err()
        );
        assert!(
            hal.execute_program(
                DeviceId(0),
                &add_prog,
                &[DeviceAddress(0xdead), in1],
                &[out]
            )
            .is_err()
        );
        assert!(
            hal.execute_program(
                DeviceId(0),
                &add_prog,
                &[in0, DeviceAddress(0xdead)],
                &[out]
            )
            .is_err()
        );
    }

    assert!(
        hal.poison_device(DeviceId(99), String::from("bad"))
            .is_err()
    );
    assert!(
        hal.poison_device(DeviceId(0), String::from("injected hardware fault"))
            .is_ok()
    );
    if let Ok(id_prog) = CompiledProgram::compile("mlir", b"return", b"") {
        assert!(
            hal.execute_program(DeviceId(0), &id_prog, &[in0], &[out])
                .is_err()
        );
    }
}
