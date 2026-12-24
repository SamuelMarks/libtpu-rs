//! Unit tests for rolled/unrolled `Threefry2x32` JAX parity and `Philox4x32-10` kernels.
#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
fn test_rolled_and_unrolled_threefry_fusion_and_jax_golden_parity() {
    // 1. Rolled Threefry split(PRNGKey(42), 4).astype(f32) -> 1 fused bundle matching JAX golden output.
    let compiled_split =
        CompiledProgram::compile("mlir", rolled_threefry_split_4_mlir().as_bytes(), b"");
    assert!(compiled_split.is_ok());
    if let Ok(prog) = compiled_split {
        assert_eq!(prog.instruction_bundles.len(), 1);
        let mut vm = TpuCoreVmState::new();
        let outs = vm.execute_compiled_program(&prog, vec![42_i32.to_le_bytes().to_vec()], 1);
        let floats: Vec<f32> = outs
            .first()
            .map(|b| {
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(<[u8; 4]>::try_from(c).unwrap_or([0; 4])))
                    .collect()
            })
            .unwrap_or_default();
        let mut ref_words = [0_u32; 8];
        SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([0, 42], 4, 8, &mut ref_words);
        let ref_floats: Vec<f32> = ref_words.iter().map(|&w| w as f32).collect();
        assert_eq!(floats, ref_floats);
    }

    // 2. Unrolled 20-round Threefry normal(key=[0, 7], shape=(8,)) -> 1 NormalF32 fused bundle.
    let body = emit_unrolled_20round_body("tf");
    let normal_mlir = format!(
        "module @unrolled_normal {{\n\
         \x20 func.func public @main(%k0_in: tensor<ui32>, %k1_in: tensor<ui32>) -> tensor<8xf32> {{\n\
         \x20   %tf_k0 = stablehlo.reshape %k0_in : (tensor<ui32>) -> tensor<ui32>\n\
         \x20   %tf_k1 = stablehlo.reshape %k1_in : (tensor<ui32>) -> tensor<ui32>\n\
         \x20   %iot = stablehlo.iota dim = 0 : tensor<8xui32>\n\
         \x20   %tf_c0 = stablehlo.slice %iot [0:4] : (tensor<8xui32>) -> tensor<4xui32>\n\
         \x20   %tf_c1 = stablehlo.slice %iot [4:8] : (tensor<8xui32>) -> tensor<4xui32>\n\
         {body}\
         \x20   %c9 = stablehlo.constant dense<9> : tensor<ui32>\n\
         \x20   %b9 = stablehlo.broadcast_in_dim %c9, dims = [] : (tensor<ui32>) -> tensor<8xui32>\n\
         \x20   %sh = stablehlo.shift_right_logical %tf_cat, %b9 : tensor<8xui32>\n\
         \x20   %cone_u = stablehlo.constant dense<1065353216> : tensor<ui32>\n\
         \x20   %bone_u = stablehlo.broadcast_in_dim %cone_u, dims = [] : (tensor<ui32>) -> tensor<8xui32>\n\
         \x20   %orb = stablehlo.or %sh, %bone_u : tensor<8xui32>\n\
         \x20   %bc = stablehlo.bitcast_convert %orb : (tensor<8xui32>) -> tensor<8xf32>\n\
         \x20   %c1f = stablehlo.constant dense<1.000000e+00> : tensor<f32>\n\
         \x20   %b1f = stablehlo.broadcast_in_dim %c1f, dims = [] : (tensor<f32>) -> tensor<8xf32>\n\
         \x20   %u01 = stablehlo.subtract %bc, %b1f : tensor<8xf32>\n\
         \x20   %clo = stablehlo.constant dense<-0.99999994> : tensor<f32>\n\
         \x20   %blo = stablehlo.broadcast_in_dim %clo, dims = [] : (tensor<f32>) -> tensor<8xf32>\n\
         \x20   %span = stablehlo.subtract %b1f, %blo : tensor<8xf32>\n\
         \x20   %sc = stablehlo.multiply %u01, %span : tensor<8xf32>\n\
         \x20   %shf = stablehlo.add %sc, %blo : tensor<8xf32>\n\
         \x20   %clm = stablehlo.maximum %blo, %shf : tensor<8xf32>\n\
         \x20   %ei = chlo.erf_inv %clm : tensor<8xf32> -> tensor<8xf32>\n\
         \x20   %csq2 = stablehlo.constant dense<1.41421354> : tensor<f32>\n\
         \x20   %bsq2 = stablehlo.broadcast_in_dim %csq2, dims = [] : (tensor<f32>) -> tensor<8xf32>\n\
         \x20   %nrm = stablehlo.multiply %ei, %bsq2 : tensor<8xf32>\n\
         \x20   return %nrm : tensor<8xf32>\n\
         \x20 }}\n\
         }}\n"
    );
    let ast_res = parse_mlir_ast_module(&normal_mlir);
    assert!(ast_res.is_ok());
    if let Ok(ast) = &ast_res {
        let flags = PrngBitwiseFusionPass::inspect_ast_module(ast);
        assert!(flags.contains(PrngAstAnalysis::THREEFRY_PARITY));
        assert!(flags.contains(PrngAstAnalysis::ERF_INV_EPILOGUE));
    }
    let compiled_norm = CompiledProgram::compile("mlir", normal_mlir.as_bytes(), b"");
    assert!(compiled_norm.is_ok());
    if let Ok(prog) = compiled_norm {
        assert_eq!(prog.instruction_bundles.len(), 1);
        let mut vm = TpuCoreVmState::new();
        let outs = vm.execute_compiled_program(
            &prog,
            vec![0_u32.to_le_bytes().to_vec(), 7_u32.to_le_bytes().to_vec()],
            1,
        );
        assert_eq!(outs.first().map(Vec::len), Some(32));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_philox_hlo_proto_odd_shapes_explicit_counters_and_eval_kernels() {
    // 1. AST analysis & HloModuleProto fusion for Philox and rolled Threefry.
    let philox_mlir = r#"
module @philox_mod {
  func.func public @main(%k: tensor<2xui32>) -> tensor<8xui32> {
%re = stablehlo.constant dense<[13, 15, 26, 6]> : tensor<4xui32>
%ro = stablehlo.constant dense<[17, 29, 16, 24]> : tensor<4xui32>
%pm = stablehlo.constant dense<3528531795> : tensor<ui32>
%out = stablehlo.custom_call @philox(%k) {call_target_name = "philox"} : (tensor<2xui32>) -> tensor<8xui32>
return %out : tensor<8xui32>
  }
}
"#;
    if let Ok(ast) = parse_mlir_ast_module(philox_mlir) {
        let analysis = PrngBitwiseFusionPass::inspect_ast_module(&ast);
        assert!(analysis.contains(PrngAstAnalysis::THREEFRY_ROTATIONS));
        assert!(analysis.contains(PrngAstAnalysis::PHILOX_CONSTANTS));
    }
    let compiled_philox = CompiledProgram::compile("mlir", philox_mlir.as_bytes(), b"");
    assert!(compiled_philox.is_ok());
    if let Ok(prog) = compiled_philox {
        assert_eq!(prog.instruction_bundles.len(), 1);
        let mut vm = TpuCoreVmState::new();
        let outs = vm.execute_compiled_program(&prog, vec![vec![1, 0, 0, 0, 2, 0, 0, 0]], 1);
        assert_eq!(outs.first().map(Vec::len), Some(32));
    }

    let mut hlo_mod = HloModuleProto {
        computations: vec![HloComputationProto {
            instructions: vec![
                HloInstructionProto {
                    name: String::from("par"),
                    opcode: String::from("constant"),
                    literal: Some(LiteralProto {
                        u32s: vec![THREEFRY2X32_PARITY],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    name: String::from("rng"),
                    opcode: String::from("rng-bit-generator"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    name: String::from("tf_loop"),
                    opcode: String::from("while"),
                    called_computation_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let hlo_rep = PrngBitwiseFusionPass.run_on_hlo_module(&mut hlo_mod);
    assert_eq!(hlo_rep.total_fused(), 2);

    // 2. Direct evaluation of Threefry odd/even/tail/non-iota + CHLO EUP polynomials (`f32` & `f64`).
    let mut odd_u32 = vec![0_u32; 16];
    SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([0, 7], 8, 15, &mut odd_u32);
    let mut small_u32 = vec![0_u32; 6];
    SimulatedTpuHal::eval_threefry2x32_iota_planar_u32([0, 7], 3, 5, &mut small_u32);
    let mut odd_uni = vec![0.0_f32; 19];
    SimulatedTpuHal::eval_threefry2x32_uniform_f32([0, 7], 10, 19, 9, -2.0, 3.0, &mut odd_uni);
    assert!(odd_uni.iter().all(|&v| (-2.0..=3.0).contains(&v)));
    let mut odd_norm = vec![0.0_f32; 19];
    SimulatedTpuHal::eval_threefry2x32_normal_f32([0, 7], 10, 19, &mut odd_norm);
    assert!(odd_norm.iter().all(|v| v.is_finite()));
    let mut odd_ri = vec![0_i32; 19];
    SimulatedTpuHal::eval_threefry2x32_randint_i32([0, 19], 10, 19, -50, 50, &mut odd_ri);
    assert!(odd_ri.iter().all(|&v| (-50..50).contains(&v)));
    let mut degen_ri = vec![0_i32; 4];
    SimulatedTpuHal::eval_threefry2x32_randint_i32([0, 1], 2, 4, 5, 5, &mut degen_ri);
    assert_eq!(degen_ri, vec![5, 5, 5, 5]);

    // Explicit non-iota `eval_threefry2x32_fused_bundle` variants + 64-bit ScalarSeed / PackedKey2xU32 / SplitKeyWords.
    let mk_sh = |et: ElementType, dims: Vec<i64>| Shape {
        element_type: et,
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled(dims.len()),
        dims,
    };
    let c0_bytes = bytemuck::cast_slice::<u32, u8>(&[0_u32, 1, 2, 3, 4, 5, 6, 7, 8]).to_vec();
    let c1_bytes =
        bytemuck::cast_slice::<u32, u8>(&[9_u32, 10, 11, 12, 13, 14, 15, 16, 17]).to_vec();
    let k64_bytes = 0x0000_0001_0000_0007_u64.to_le_bytes();
    for attr in [
        RngDistributionFusionAttr::RawBits {
            key_mode: PrngKeyInputMode::ScalarSeed,
            half_lanes: 9,
            output_elems: 18,
            iota_counters: false,
        },
        RngDistributionFusionAttr::KeySplit {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            num_keys: 3,
            convert_to_f32: false,
        },
        RngDistributionFusionAttr::UniformF32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 9,
            output_elems: 18,
            iota_counters: false,
            mantissa_shift: 9,
            const_minval_bits: None,
            const_maxval_bits: None,
        },
        RngDistributionFusionAttr::NormalF32 {
            key_mode: PrngKeyInputMode::PackedKey2xU32,
            half_lanes: 9,
            output_elems: 18,
            iota_counters: false,
        },
        RngDistributionFusionAttr::RandIntI32 {
            key_mode: PrngKeyInputMode::SplitKeyWords,
            half_lanes: 4,
            output_elems: 8,
            const_minval: None,
            const_maxval: None,
        },
        RngDistributionFusionAttr::Philox4x32 {
            key_mode: PrngKeyInputMode::ScalarSeed,
            output_elems: 6,
        },
    ] {
        let bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Threefry2x32Fused,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::U32, vec![18])),
                prng_fusion: Some(attr),
                ..InstructionAttrs::default()
            },
        };
        let min_b = (-1.0_f32).to_le_bytes();
        let max_b = 2.0_f32.to_le_bytes();
        let out_b = SimulatedTpuHal::eval_threefry2x32_fused_bundle(
            &bundle,
            &[&k64_bytes, &c0_bytes, &c1_bytes, &min_b, &max_b],
        );
        assert_ne!(out_b.len(), 0);
    }

    // CHLO EUP slice evaluators across all intervals (tiny, mid, tail > 4, extreme >= 28, ±1, NaN, ±inf).
    let xs_f64 = [
        0.0,
        1.0e-11,
        -0.5,
        1.0,
        -1.0,
        2.0,
        -2.0,
        5.0,
        -5.0,
        30.0,
        -30.0,
        1.0e160,
        f64::INFINITY,
        f64::NAN,
    ];
    let xs_f32: Vec<f32> = xs_f64.iter().map(|&v| v as f32).collect();
    let mut dst32 = Vec::new();
    let mut dst64 = Vec::new();
    for op in [
        TpuOpCode::Erf,
        TpuOpCode::Erfc,
        TpuOpCode::ErfInv,
        TpuOpCode::Sinh,
        TpuOpCode::Cosh,
        TpuOpCode::Asinh,
        TpuOpCode::Acosh,
        TpuOpCode::Atanh,
    ] {
        SimulatedTpuHal::eval_chlo_eup_slice_f32(op, &xs_f32, &mut dst32);
        SimulatedTpuHal::eval_chlo_eup_slice_f64(op, &xs_f64, &mut dst64);
        assert_eq!(dst32.len(), xs_f32.len());
        assert_eq!(dst64.len(), xs_f64.len());
    }
    // Verify erfc(5.0) asymptotic tail accuracy (no `1 - erf(5)` cancellation!).
    let erfc5 = SimulatedTpuHal::eval_erfc_f64(5.0);
    assert!((erfc5 - 1.537_459_794_428_035e-12).abs() < 1.0e-24);

    // 3. BitwiseElementwiseFusionKernels VREG-resident chain emission.
    let selector = BitwiseElementwiseFusionKernels::new(TpuGeneration::V5p);
    let chain: Vec<TpuInstructionBundle> = [
        TpuOpCode::And,
        TpuOpCode::Or,
        TpuOpCode::XorBytes,
        TpuOpCode::Not,
        TpuOpCode::ShiftLeft,
        TpuOpCode::ShiftRightLogical,
        TpuOpCode::ShiftRightArithmetic,
        TpuOpCode::AddS32,
        TpuOpCode::SubF32,
        TpuOpCode::MulF32,
        TpuOpCode::BitcastConvert,
        TpuOpCode::PopulationCount,
        TpuOpCode::CountLeadingZeros,
    ]
    .into_iter()
    .enumerate()
    .map(|(i, op)| TpuInstructionBundle {
        pc_offset: u32::try_from(i).unwrap_or(0),
        opcode: op,
        operand_slots: vec![i, 0],
        output_slot: i + 1,
        sync_flag_id: if i == 12 { 7 } else { 0 },
        attrs: InstructionAttrs {
            output_shape: Some(mk_sh(ElementType::U32, vec![8])),
            ..InstructionAttrs::default()
        },
    })
    .collect();
    assert!(
        chain
            .iter()
            .all(BitwiseElementwiseFusionKernels::is_fusible_bitwise_or_int_bundle)
    );
    let mut ir = LloIr::new("bitwise_chain", TpuGeneration::V5p);
    let mut ops = Vec::new();
    let mut next_id = 0_u32;
    selector.emit_vreg_resident_chain(&mut ir, &mut ops, &mut next_id, &chain);
    assert!(ops.len() >= chain.len());

    // 4. Typed VM `While` (`trip_count <= 64`) & `Conditional` + integer bitwise/shift execution.
    let while_mlir = r"
module @typed_int_while {
  func.func public @main(%init: tensor<4xui32>) -> tensor<4xui32> {
%c0 = stablehlo.constant dense<0> : tensor<i32>
%w:2 = stablehlo.while(%i = %c0, %acc = %init) : tensor<i32>, tensor<4xui32>
cond {
  %c8 = stablehlo.constant dense<8> : tensor<i32>
  %p = stablehlo.compare LT, %i, %c8, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  stablehlo.return %p : tensor<i1>
} do {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %ni = stablehlo.add %i, %c1 : tensor<i32>
  %sh = stablehlo.constant dense<[1, 3, 5, 33]> : tensor<4xui32>
  %sl = stablehlo.shift_left %acc, %sh : tensor<4xui32>
  %nacc = stablehlo.xor %acc, %sl : tensor<4xui32>
  stablehlo.return %ni, %nacc : tensor<i32>, tensor<4xui32>
}
return %w#1 : tensor<4xui32>
  }
}
";
    let compiled_while = CompiledProgram::compile("mlir", while_mlir.as_bytes(), b"");
    assert!(compiled_while.is_ok());
    if let Ok(prog) = compiled_while {
        let mut vm = TpuCoreVmState::new();
        let res = vm.execute_compiled_program_typed_slots(
            &prog,
            vec![TypedRegisterSlot::U32(vec![11, 22, 33, 44])],
            1,
        );
        assert_eq!(res.first().map(Vec::len), Some(16));
    }
}
