//! Unit tests for multi-hop DAG strip-mining, basis/eye folding, and algebraic linalg.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_multi_hop_dag_fusion_strip_mining_and_dot_epilogue() {
    // 1. Multi-hop activation diamond (`elu + celu + hard_swish`-style >4096 elements for strip-mining!)
    let mlir_act = br"module @act_dag {
      func.func @main(%arg0: tensor<5000xf32>) -> tensor<5000xf32> {
        %c0 = stablehlo.constant dense<0.0> : tensor<f32>
        %c1 = stablehlo.constant dense<1.0> : tensor<f32>
        %c3 = stablehlo.constant dense<3.0> : tensor<f32>
        %c6 = stablehlo.constant dense<6.0> : tensor<f32>
        %b0 = stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<f32>) -> tensor<5000xf32>
        %b1 = stablehlo.broadcast_in_dim %c1, dims = [] : (tensor<f32>) -> tensor<5000xf32>
        %b3 = stablehlo.broadcast_in_dim %c3, dims = [] : (tensor<f32>) -> tensor<5000xf32>
        %b6 = stablehlo.broadcast_in_dim %c6, dims = [] : (tensor<f32>) -> tensor<5000xf32>
        %gt = stablehlo.compare GT, %arg0, %b0 : (tensor<5000xf32>, tensor<5000xf32>) -> tensor<5000xi1>
        %em1 = stablehlo.exponential_minus_one %arg0 : tensor<5000xf32>
        %elu = stablehlo.select %gt, %arg0, %em1 : (tensor<5000xi1>, tensor<5000xf32>, tensor<5000xf32>) -> tensor<5000xf32>
        %sh = stablehlo.add %arg0, %b3 : tensor<5000xf32>
        %cl = stablehlo.clamp %b0, %sh, %b6 : tensor<5000xf32>
        %hs = stablehlo.divide %cl, %b6 : tensor<5000xf32>
        %prod = stablehlo.multiply %arg0, %hs : tensor<5000xf32>
        %sum = stablehlo.add %elu, %prod : tensor<5000xf32>
        %fin = stablehlo.add %sum, %b1 : tensor<5000xf32>
        return %fin : tensor<5000xf32>
      }
    }";
    let prog_res = CompiledProgram::compile("mlir", mlir_act, b"");
    assert!(prog_res.is_ok());
    if let Ok(prog) = prog_res {
        assert_eq!(prog.instruction_bundles.len(), 1);
        assert_eq!(
            prog.instruction_bundles.first().map(|b| b.opcode),
            Some(TpuOpCode::FusedElementwise)
        );
        let mut in_f32 = Vec::with_capacity(5000);
        for i in 0..5000_i32 {
            #[allow(clippy::cast_precision_loss)]
            let v = ((i % 41) - 20) as f32 * 0.2;
            in_f32.push(v);
        }
        let in_bytes = bytemuck::cast_slice::<f32, u8>(&in_f32).to_vec();
        let mut vm = TpuCoreVmState::new();
        let outs = vm.execute_compiled_program(&prog, vec![in_bytes.clone()], 1);
        let out_raw = outs.first().map_or(&[][..], Vec::as_slice);
        assert_eq!(out_raw.len(), 5000 * 4);
        // Also verify raw byte fallback `SimulatedTpuHal::eval_bundle_with_attrs` matches 100%!
        if let Some(fb) = prog.instruction_bundles.first() {
            let fallback_raw =
                SimulatedTpuHal::eval_bundle_with_attrs(fb, ElementType::F32, &[&in_bytes]);
            assert_eq!(out_raw, fallback_raw.as_slice());
        }
    }

    // 2. DotGeneralF32 + bias + ReLU `OutputDotEpilogue` fusion!
    let mlir_dot_ep = br"module @dot_epilogue {
      func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<4x8xf32>, %arg2: tensor<8xf32>) -> tensor<4x8xf32> {
        %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
        %1 = stablehlo.broadcast_in_dim %arg2, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
        %2 = stablehlo.add %0, %1 : tensor<4x8xf32>
        %c0 = stablehlo.constant dense<0.0> : tensor<f32>
        %3 = stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
        %4 = stablehlo.maximum %2, %3 : tensor<4x8xf32>
        return %4 : tensor<4x8xf32>
      }
    }";
    let dot_res = CompiledProgram::compile("mlir", mlir_dot_ep, b"");
    assert!(dot_res.is_ok());
    if let Ok(dot_prog) = dot_res {
        assert_eq!(dot_prog.instruction_bundles.len(), 1);
        if let Some(b0) = dot_prog.instruction_bundles.first() {
            assert_eq!(b0.opcode, TpuOpCode::DotGeneralF32);
            assert_eq!(
                b0.attrs.fused_dag.as_ref().map(|d| d.kind),
                Some(FusionKind::OutputDotEpilogue)
            );
            let a_bytes = bytemuck::cast_slice::<f32, u8>(&[1.0_f32; 16]).to_vec();
            let b_bytes = bytemuck::cast_slice::<f32, u8>(&[0.5_f32; 32]).to_vec();
            let bias_bytes =
                bytemuck::cast_slice::<f32, u8>(&[-3.0_f32, 1.0, -1.0, 2.0, 0.0, -5.0, 0.5, 1.5])
                    .to_vec();
            let mut vm = TpuCoreVmState::new();
            let vm_out = vm.execute_compiled_program(
                &dot_prog,
                vec![a_bytes.clone(), b_bytes.clone(), bias_bytes.clone()],
                1,
            );
            let hal_out = SimulatedTpuHal::eval_bundle_with_attrs(
                b0,
                ElementType::F32,
                &[&a_bytes, &b_bytes, &bias_bytes],
            );
            assert_eq!(vm_out.first().map(Vec::as_slice), Some(hal_out.as_slice()));
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_basis_eye_folding_and_outer_diag_trace() {
    // 1. Structural `eye(N)` + `dot(x, eye(N))` and `dot(eye(N), x^T)` folding!
    let mlir_eye = br"module @jac_eye {
      func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %i0 = stablehlo.iota dim = 0 : tensor<3x3xi32>
        %i1 = stablehlo.iota dim = 1 : tensor<3x3xi32>
        %eq3 = stablehlo.compare EQ, %i0, %i1 : (tensor<3x3xi32>, tensor<3x3xi32>) -> tensor<3x3xi1>
        %eye3 = stablehlo.convert %eq3 : (tensor<3x3xi1>) -> tensor<3x3xf32>
        %s_eye3 = stablehlo.slice %eye3 [0:3, 0:3] : (tensor<3x3xf32>) -> tensor<3x3xf32>
        %d0 = stablehlo.dot_general %arg0, %s_eye3, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x3xf32>) -> tensor<2x3xf32>
        %j0 = stablehlo.iota dim = 0 : tensor<2x2xi32>
        %j1 = stablehlo.iota dim = 1 : tensor<2x2xi32>
        %eq2 = stablehlo.compare EQ, %j0, %j1 : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
        %eye2 = stablehlo.convert %eq2 : (tensor<2x2xi1>) -> tensor<2x2xf32>
        %d1 = stablehlo.dot_general %eye2, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
        %res = stablehlo.add %d0, %d1 : tensor<2x3xf32>
        return %res : tensor<2x3xf32>
      }
    }";
    let eye_prog_res = CompiledProgram::compile("mlir", mlir_eye, b"");
    assert!(eye_prog_res.is_ok());
    if let Ok(eye_prog) = eye_prog_res {
        assert!(
            !eye_prog
                .instruction_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::DotGeneralF32)
        );
        let x_vals = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y_vals = [10.0_f32, 20.0, 30.0, 40.0, 50.0, 60.0];
        let mut vm = TpuCoreVmState::new();
        let outs = vm.execute_compiled_program(
            &eye_prog,
            vec![
                bytemuck::cast_slice::<f32, u8>(&x_vals).to_vec(),
                bytemuck::cast_slice::<f32, u8>(&y_vals).to_vec(),
            ],
            1,
        );
        let expected = [11.0_f32, 22.0, 33.0, 44.0, 55.0, 66.0];
        assert_eq!(
            outs.first().map(Vec::as_slice),
            Some(bytemuck::cast_slice::<f32, u8>(&expected))
        );
    }

    // 2. OuterProductF32, DiagonalExtract, and TraceSum fast paths (both VM typed and eval bytes)!
    let mlir_outer_trace = br#"module @outer_trace {
      func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4x4xf32>) -> tensor<4xf32> {
        %b0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<4xf32>) -> tensor<4x1xf32>
        %b1 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<4xf32>) -> tensor<1x4xf32>
        %m0 = stablehlo.broadcast_in_dim %b0, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x4xf32>
        %m1 = stablehlo.broadcast_in_dim %b1, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<4x4xf32>
        %outer = stablehlo.multiply %m0, %m1 : tensor<4x4xf32>
        %sum_mat = stablehlo.add %outer, %arg2 : tensor<4x4xf32>
        %idx = stablehlo.iota dim = 0 : tensor<4xi32>
        %c0 = stablehlo.broadcast_in_dim %idx, dims = [0] : (tensor<4xi32>) -> tensor<4x1xi32>
        %coords = stablehlo.concatenate %c0, %c0, dim = 1 : (tensor<4x1xi32>, tensor<4x1xi32>) -> tensor<4x2xi32>
        %diag = "stablehlo.gather"(%sum_mat, %coords) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1>}> : (tensor<4x4xf32>, tensor<4x2xi32>) -> tensor<4xf32>
        %i0 = stablehlo.iota dim = 0 : tensor<4x4xi32>
        %i1 = stablehlo.iota dim = 1 : tensor<4x4xi32>
        %eq = stablehlo.compare EQ, %i0, %i1 : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
        %z0 = stablehlo.constant dense<0.0> : tensor<f32>
        %zb = stablehlo.broadcast_in_dim %z0, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
        %ms = stablehlo.select %eq, %sum_mat, %zb : (tensor<4x4xi1>, tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
        %tr = stablehlo.reduce(%ms init: %z0) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<f32>
        %tr_b = stablehlo.broadcast_in_dim %tr, dims = [] : (tensor<f32>) -> tensor<4xf32>
        %out = stablehlo.add %diag, %tr_b : tensor<4xf32>
        return %out : tensor<4xf32>
      }
    }"#;
    let ot_res = CompiledProgram::compile("mlir", mlir_outer_trace, b"");
    assert!(ot_res.is_ok());
    if let Ok(ot_prog) = ot_res {
        assert!(
            ot_prog
                .instruction_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::OuterProductF32)
        );
        assert!(
            ot_prog
                .instruction_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::DiagonalExtract)
        );
        assert!(
            ot_prog
                .instruction_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::TraceSum)
        );
        let a = [1.0_f32, 2.0, 3.0, 4.0];
        let b = [0.5_f32, -1.0, 1.5, 2.0];
        let mut m = [0.0_f32; 16];
        m[0] = 1.0;
        m[5] = 2.0;
        m[10] = 3.0;
        m[15] = 4.0;
        let mut vm = TpuCoreVmState::new();
        let outs = vm.execute_compiled_program(
            &ot_prog,
            vec![
                bytemuck::cast_slice::<f32, u8>(&a).to_vec(),
                bytemuck::cast_slice::<f32, u8>(&b).to_vec(),
                bytemuck::cast_slice::<f32, u8>(&m).to_vec(),
            ],
            1,
        );
        // diag(outer + m) = [0.5+1, -2+2, 4.5+3, 8+4] = [1.5, 0.0, 7.5, 12.0], trace = 21.0
        let expected = [22.5_f32, 21.0, 28.5, 33.0];
        assert_eq!(
            outs.first().map(Vec::as_slice),
            Some(bytemuck::cast_slice::<f32, u8>(&expected))
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_hlo_middle_end_kinput_fusion_and_simplifiers() {
    // 3. HLO Middle-End: multi-hop + `reduce` epilogue (`kInput`), HLO `dot(x, eye)`, `BroadcastSimplifierPass`, `HloCsePass`!
    let mut hlo_mod = HloModuleProto {
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            root_id: 10,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    shape: Some(make_f32_proto_shape(&[4, 4])),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("constant"),
                    shape: Some(make_f32_proto_shape(&[4, 4])),
                    literal: Some(LiteralProto {
                        f32s: vec![
                            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                            0.0, 1.0,
                        ],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("dot"),
                    shape: Some(make_f32_proto_shape(&[4, 4])),
                    operand_ids: vec![1, 2],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![0],
                        ..DotDimensionNumbers::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("multiply"),
                    shape: Some(make_f32_proto_shape(&[4, 4])),
                    operand_ids: vec![3, 1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("multiply"),
                    shape: Some(make_f32_proto_shape(&[4, 4])),
                    operand_ids: vec![1, 3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("add"),
                    shape: Some(make_f32_proto_shape(&[4, 4])),
                    operand_ids: vec![4, 5],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("reduce"),
                    shape: Some(make_f32_proto_shape(&[4])),
                    operand_ids: vec![6],
                    dimensions: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("constant"),
                    shape: Some(make_f32_proto_shape(&[])),
                    literal: Some(LiteralProto {
                        f32s: vec![1e-5],
                        ..LiteralProto::default()
                    }),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 9,
                    opcode: String::from("broadcast"),
                    shape: Some(make_f32_proto_shape(&[8])),
                    operand_ids: vec![8],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 99,
                    opcode: String::from("slice"),
                    shape: Some(make_f32_proto_shape(&[4])),
                    operand_ids: vec![9],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 10,
                    opcode: String::from("add"),
                    shape: Some(make_f32_proto_shape(&[4])),
                    operand_ids: vec![7, 99],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let alg_rewrites =
        AlgebraicSimplifierPass::new(AlgebraicSimplifierOptionsProto::default()).run(&mut hlo_mod);
    assert!(alg_rewrites >= 1);
    let bc_rewrites = BroadcastSimplifierPass.run(&mut hlo_mod);
    assert!(bc_rewrites >= 1);
    let cse_rewrites = HloCsePass.run(&mut hlo_mod);
    assert!(cse_rewrites >= 1);
    let dce_removed = HloDcePass.run(&mut hlo_mod);
    assert!(dce_removed >= 1);
    let fus_rep =
        TpuProducerConsumerFusionPass::for_generation(TpuGeneration::V6e).run(&mut hlo_mod);
    assert_eq!(fus_rep.created_fusion_computations, 1);
    assert!(
        hlo_mod
            .computations
            .first()
            .is_some_and(|c| c.instructions.iter().any(|i| i.fusion_kind == "kInput"))
    );
}

#[test]
fn test_cmp_encoding_and_evaluation_all_arms() {
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "NE"), 1);
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "LT"), 2);
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "LE"), 3);
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "GT"), 4);
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "GE"), 5);
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareGt, "EQ"), 0);
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, ""), 0);
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareLt, ""), 2);
    assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareGt, ""), 4);

    assert!((eval_fused_cmp_f32(0, 2.0, 2.0) - 1.0).abs() < 1e-6);
    assert!(eval_fused_cmp_f32(0, 2.0, 3.0).abs() < 1e-6);
    assert!((eval_fused_cmp_f32(1, 2.0, 3.0) - 1.0).abs() < 1e-6);
    assert!(eval_fused_cmp_f32(1, 2.0, 2.0).abs() < 1e-6);
    assert!((eval_fused_cmp_f32(2, 1.0, 2.0) - 1.0).abs() < 1e-6);
    assert!(eval_fused_cmp_f32(2, 2.0, 1.0).abs() < 1e-6);
    assert!((eval_fused_cmp_f32(3, 2.0, 2.0) - 1.0).abs() < 1e-6);
    assert!(eval_fused_cmp_f32(3, 3.0, 2.0).abs() < 1e-6);
    assert!((eval_fused_cmp_f32(4, 3.0, 2.0) - 1.0).abs() < 1e-6);
    assert!(eval_fused_cmp_f32(4, 2.0, 3.0).abs() < 1e-6);
    assert!((eval_fused_cmp_f32(5, 2.0, 2.0) - 1.0).abs() < 1e-6);
    assert!(eval_fused_cmp_f32(5, 1.0, 2.0).abs() < 1e-6);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_algebraic_basis_and_linalg_bundle_edge_cases() {
    let f22 = mk_shape(ElementType::F32, &[2, 2]);
    let f23 = mk_shape(ElementType::F32, &[2, 3]);
    let f2 = mk_shape(ElementType::F32, &[2]);
    let f3 = mk_shape(ElementType::F32, &[3]);
    let s22 = mk_shape(ElementType::S32, &[2, 2]);
    let s2 = mk_shape(ElementType::S32, &[2]);
    let s3 = mk_shape(ElementType::S32, &[3]);
    let p22 = mk_shape(ElementType::Pred, &[2, 2]);

    let mut bundles = Vec::new();

    // 0. BroadcastInDim with empty operands, missing output_shape, and nested chain with orig_sh = None + short outer dims
    bundles.push(mk_bundle(
        TpuOpCode::BroadcastInDim,
        Vec::new(),
        1,
        Vec::new(),
        None,
    ));
    let mut bc_no_in_sh = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![100],
        2,
        Vec::new(),
        Some(f2.clone()),
    );
    bc_no_in_sh.attrs.broadcast_dims = vec![1];
    bundles.push(bc_no_in_sh);
    let mut bc_short_outer = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![2],
        3,
        vec![f2.clone()],
        Some(f22.clone()),
    );
    bc_short_outer.attrs.broadcast_dims = vec![0]; // index 1 out of bounds -> composed.len() != prev_dims.len()
    bundles.push(bc_short_outer);
    let mut bc_valid_no_orig = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![2],
        4,
        vec![f2.clone()],
        None,
    );
    bc_valid_no_orig.attrs.broadcast_dims = vec![0, 1]; // orig_sh == None branch!
    bundles.push(bc_valid_no_orig);
    let mut bc_1d_bad_dims = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![100],
        5,
        vec![f2.clone()],
        Some(f22.clone()),
    );
    bc_1d_bad_dims.attrs.broadcast_dims = vec![0, 1];
    bundles.push(bc_1d_bad_dims);

    // 1. Slice edge cases: missing shapes, type mismatch, non-zero start, stride > 1
    bundles.push(mk_bundle(TpuOpCode::Slice, vec![100], 6, Vec::new(), None));
    bundles.push(mk_bundle(
        TpuOpCode::Slice,
        vec![100],
        7,
        vec![s22.clone()],
        Some(f22.clone()),
    ));
    let mut sl_start = mk_bundle(
        TpuOpCode::Slice,
        vec![100],
        8,
        vec![f22.clone()],
        Some(f22.clone()),
    );
    sl_start.attrs.slice_starts = vec![1, 0];
    bundles.push(sl_start);
    let mut sl_stride = mk_bundle(
        TpuOpCode::Slice,
        vec![100],
        9,
        vec![f22.clone()],
        Some(f22.clone()),
    );
    sl_stride.attrs.slice_starts = vec![0, 0];
    sl_stride.attrs.slice_strides = vec![2, 1];
    bundles.push(sl_stride);

    // 2. Constants: zero, [0, 0] non-zero, [2, 2] eye(2), [2, 2] non-eye, [2, 2] short bytes
    let mut c_zero = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        10,
        Vec::new(),
        Some(s22.clone()),
    );
    c_zero.attrs.constant_bytes = vec![0; 16];
    bundles.push(c_zero);
    let mut c_00 = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        11,
        Vec::new(),
        Some(mk_shape(ElementType::F32, &[0, 0])),
    );
    c_00.attrs.constant_bytes = vec![1; 4];
    bundles.push(c_00);
    let mut c_eye = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        12,
        Vec::new(),
        Some(f22.clone()),
    );
    c_eye.attrs.constant_bytes = build_f32_identity_bytes(2);
    bundles.push(c_eye);
    let mut c_non_eye = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        13,
        Vec::new(),
        Some(f22.clone()),
    );
    c_non_eye.attrs.constant_bytes = vec![1; 16];
    bundles.push(c_non_eye);
    let mut c_short = mk_bundle(
        TpuOpCode::Constant,
        Vec::new(),
        14,
        Vec::new(),
        Some(f22.clone()),
    );
    c_short.attrs.constant_bytes = vec![1; 4];
    bundles.push(c_short);

    // 3. Iota edge cases: None shape, [2, 3], [0, 0], [2, 2, 2], 1D dim=1, 1D [0], valid 1D [2]/[3] and 2D [2,2]/[3,3]/[129,129]
    bundles.push(mk_bundle(TpuOpCode::Iota, Vec::new(), 15, Vec::new(), None));
    bundles.push(mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        16,
        Vec::new(),
        Some(mk_shape(ElementType::S32, &[2, 3])),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        17,
        Vec::new(),
        Some(mk_shape(ElementType::S32, &[0, 0])),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        18,
        Vec::new(),
        Some(mk_shape(ElementType::S32, &[2, 2, 2])),
    ));
    let mut iota_1d_ax1 = mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        19,
        Vec::new(),
        Some(s2.clone()),
    );
    iota_1d_ax1.attrs.iota_dim = 1;
    bundles.push(iota_1d_ax1);
    bundles.push(mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        20,
        Vec::new(),
        Some(mk_shape(ElementType::S32, &[0])),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        21,
        Vec::new(),
        Some(s2.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        22,
        Vec::new(),
        Some(s3),
    ));

    let mut i2_ax0 = mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        23,
        Vec::new(),
        Some(s22.clone()),
    );
    i2_ax0.attrs.iota_dim = 0;
    bundles.push(i2_ax0);
    let mut i2_ax1 = mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        24,
        Vec::new(),
        Some(s22.clone()),
    );
    i2_ax1.attrs.iota_dim = 1;
    bundles.push(i2_ax1);
    let mut i2_ax2 = mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        25,
        Vec::new(),
        Some(s22.clone()),
    );
    i2_ax2.attrs.iota_dim = 2;
    bundles.push(i2_ax2);
    let mut i3_ax0 = mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        26,
        Vec::new(),
        Some(mk_shape(ElementType::S32, &[3, 3])),
    );
    i3_ax0.attrs.iota_dim = 0;
    bundles.push(i3_ax0);

    // AddS32: 1 operand, (iota, zero), (non_iota, zero), (zero, iota), (zero, non_iota)
    bundles.push(mk_bundle(
        TpuOpCode::AddS32,
        vec![23],
        27,
        Vec::new(),
        Some(s22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::AddS32,
        vec![23, 10],
        28,
        Vec::new(),
        Some(s22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::AddS32,
        vec![100, 10],
        29,
        Vec::new(),
        Some(s22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::AddS32,
        vec![10, 24],
        30,
        Vec::new(),
        Some(s22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::AddS32,
        vec![10, 100],
        31,
        Vec::new(),
        Some(s22.clone()),
    ));

    // CompareEq: "NE", "EQ" 1-op, n0 != n1, (ax1, ax0), (ax0, ax0), (ax1, ax1), (ax2, ax0)
    let mut cmp_ne = mk_bundle(
        TpuOpCode::CompareEq,
        vec![28, 30],
        32,
        Vec::new(),
        Some(p22.clone()),
    );
    cmp_ne.attrs.comparison_direction = String::from("NE");
    bundles.push(cmp_ne);
    let mut cmp_1op = mk_bundle(
        TpuOpCode::CompareEq,
        vec![28],
        33,
        Vec::new(),
        Some(p22.clone()),
    );
    cmp_1op.attrs.comparison_direction = String::from("EQ");
    bundles.push(cmp_1op);
    bundles.push(mk_bundle(
        TpuOpCode::CompareEq,
        vec![28, 26],
        34,
        Vec::new(),
        Some(p22.clone()),
    ));
    let mut cmp_rev = mk_bundle(
        TpuOpCode::CompareEq,
        vec![30, 28],
        35,
        Vec::new(),
        Some(p22.clone()),
    );
    cmp_rev.attrs.comparison_direction = String::from("EQ");
    bundles.push(cmp_rev);
    bundles.push(mk_bundle(
        TpuOpCode::CompareEq,
        vec![28, 28],
        36,
        Vec::new(),
        Some(p22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::CompareEq,
        vec![30, 30],
        37,
        Vec::new(),
        Some(p22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::CompareEq,
        vec![25, 28],
        38,
        Vec::new(),
        Some(p22),
    ));

    // Select: 2-op, wrap iota_1d, eye_pred with non-zero, None shape, S32 shape, 1D F32 shape, and valid fallback output_shape
    bundles.push(mk_bundle(
        TpuOpCode::Select,
        vec![35, 100],
        39,
        Vec::new(),
        None,
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Select,
        vec![100, 101, 21],
        40,
        Vec::new(),
        Some(s2),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Select,
        vec![35, 100, 101],
        41,
        Vec::new(),
        Some(f22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Select,
        vec![35, 100, 10],
        42,
        Vec::new(),
        None,
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Select,
        vec![35, 100, 10],
        43,
        Vec::new(),
        Some(s22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Select,
        vec![35, 100, 10],
        44,
        Vec::new(),
        Some(f2.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Select,
        vec![35, 100, 10],
        45,
        Vec::new(),
        Some(f22.clone()),
    ));

    // Concatenate: 1-op, k0 != k1, and valid k0 == k1
    let mut cat_1op = mk_bundle(TpuOpCode::Concatenate, vec![40], 46, Vec::new(), None);
    cat_1op.attrs.concat_dim = 1;
    bundles.push(cat_1op);
    let mut cat_mis = mk_bundle(TpuOpCode::Concatenate, vec![40, 22], 47, Vec::new(), None);
    cat_mis.attrs.concat_dim = 1;
    bundles.push(cat_mis);
    let mut cat_ok = mk_bundle(
        TpuOpCode::Concatenate,
        vec![40, 21],
        48,
        Vec::new(),
        Some(s22.clone()),
    );
    cat_ok.attrs.concat_dim = 1;
    bundles.push(cat_ok);

    // Convert: empty ops, S32 out, and 129x129 (> MAX_CONST_FOLD_EYE_DIM)
    bundles.push(mk_bundle(
        TpuOpCode::Convert,
        Vec::new(),
        49,
        Vec::new(),
        None,
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Convert,
        vec![35],
        50,
        Vec::new(),
        Some(s22.clone()),
    ));
    let mut i129_0 = mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        51,
        Vec::new(),
        Some(mk_shape(ElementType::S32, &[129, 129])),
    );
    i129_0.attrs.iota_dim = 0;
    bundles.push(i129_0);
    let mut i129_1 = mk_bundle(
        TpuOpCode::Iota,
        Vec::new(),
        52,
        Vec::new(),
        Some(mk_shape(ElementType::S32, &[129, 129])),
    );
    i129_1.attrs.iota_dim = 1;
    bundles.push(i129_1);
    bundles.push(mk_bundle(
        TpuOpCode::CompareEq,
        vec![51, 52],
        53,
        Vec::new(),
        Some(mk_shape(ElementType::Pred, &[129, 129])),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Convert,
        vec![53],
        54,
        Vec::new(),
        Some(mk_shape(ElementType::F32, &[129, 129])),
    ));

    // Identity: empty ops, and wrapping eye_f32
    bundles.push(mk_bundle(
        TpuOpCode::Identity,
        Vec::new(),
        55,
        Vec::new(),
        None,
    ));
    bundles.push(mk_bundle(
        TpuOpCode::Identity,
        vec![12],
        56,
        vec![f22.clone()],
        Some(f22.clone()),
    ));

    // DotGeneralF32: rhs_batch non-empty, rhs=eye contracting=[0] & [2], lhs=eye contracting=[1] & [2]
    let mut dot_rb = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![100, 56],
        57,
        vec![f22.clone(), f22.clone()],
        Some(f22.clone()),
    );
    dot_rb.attrs.dot_rhs_batch_dims = vec![0];
    bundles.push(dot_rb);

    let mut dot_rhs_c0 = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![100, 56],
        58,
        vec![f22.clone(), f22.clone()],
        Some(f22.clone()),
    );
    dot_rhs_c0.attrs.dot_lhs_contracting_dims = vec![0];
    bundles.push(dot_rhs_c0);

    let mut dot_rhs_c2 = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![100, 56],
        59,
        vec![f22.clone(), f22.clone()],
        Some(f22.clone()),
    );
    dot_rhs_c2.attrs.dot_lhs_contracting_dims = vec![2];
    bundles.push(dot_rhs_c2);

    let mut left_eye_c1 = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![56, 100],
        60,
        vec![f22.clone(), f22.clone()],
        Some(f22.clone()),
    );
    left_eye_c1.attrs.dot_rhs_contracting_dims = vec![1];
    bundles.push(left_eye_c1);

    let mut left_eye_c2 = mk_bundle(
        TpuOpCode::DotGeneralF32,
        vec![56, 100],
        61,
        vec![f22.clone(), f22.clone()],
        Some(f22.clone()),
    );
    left_eye_c2.attrs.dot_rhs_contracting_dims = vec![2];
    bundles.push(left_eye_c2);

    // OuterProductF32: 1-op MulF32, non-broadcast MulF32, reversed (axis 1, axis 0) [2,2], and rectangular [2,3]
    bundles.push(mk_bundle(
        TpuOpCode::MulF32,
        vec![100],
        62,
        Vec::new(),
        Some(f22.clone()),
    ));
    bundles.push(mk_bundle(
        TpuOpCode::MulF32,
        vec![100, 101],
        63,
        vec![f22.clone(), f22.clone()],
        Some(f22.clone()),
    ));
    let mut bx2 = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![200],
        64,
        vec![f2.clone()],
        Some(f22.clone()),
    );
    bx2.attrs.broadcast_dims = vec![0];
    bundles.push(bx2);
    let mut by2 = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![201],
        65,
        vec![f2.clone()],
        Some(f22.clone()),
    );
    by2.attrs.broadcast_dims = vec![1];
    bundles.push(by2);
    let mut by3 = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![202],
        66,
        vec![f3],
        Some(f23.clone()),
    );
    by3.attrs.broadcast_dims = vec![1];
    bundles.push(by3);
    let mut bx23 = mk_bundle(
        TpuOpCode::BroadcastInDim,
        vec![200],
        67,
        vec![f2.clone()],
        Some(f23.clone()),
    );
    bx23.attrs.broadcast_dims = vec![0];
    bundles.push(bx23);
    // Reversed (axis 1, axis 0) -> OuterProductF32 [2, 2]
    bundles.push(mk_bundle(
        TpuOpCode::MulF32,
        vec![65, 64],
        68,
        vec![f22.clone(), f22.clone()],
        Some(f22.clone()),
    ));
    // Rectangular [2, 3] OuterProductF32
    bundles.push(mk_bundle(
        TpuOpCode::MulF32,
        vec![67, 66],
        69,
        vec![f23.clone(), f23.clone()],
        Some(f23.clone()),
    ));

    // Gather: 1-op, bad collapsed_slice_dims, non-diag idx, empty input_shapes, S32 matrix, 3D matrix,
    // square outer -> MulF32, rectangular outer -> DiagonalExtract!
    let mk_gather = |ops: Vec<usize>, out: usize, in_sh: Vec<Shape>, col_dims: Vec<usize>| {
        let mut g = mk_bundle(TpuOpCode::Gather, ops, out, in_sh, Some(f2.clone()));
        g.attrs.gather_slice_sizes = vec![1, 1];
        g.attrs.collapsed_slice_dims = col_dims;
        g
    };
    bundles.push(mk_gather(vec![68], 70, vec![f22.clone()], vec![0, 1]));
    bundles.push(mk_gather(vec![68, 48], 71, vec![f22.clone()], vec![0]));
    bundles.push(mk_gather(vec![68, 999], 72, vec![f22.clone()], vec![0, 1]));
    bundles.push(mk_gather(vec![68, 48], 73, Vec::new(), vec![0, 1]));
    bundles.push(mk_gather(vec![68, 48], 74, vec![s22], vec![0, 1]));
    bundles.push(mk_gather(
        vec![68, 48],
        75,
        vec![mk_shape(ElementType::F32, &[2, 2, 2])],
        vec![0, 1],
    ));
    bundles.push(mk_gather(vec![68, 48], 76, vec![f22.clone()], vec![0, 1]));
    bundles.push(mk_gather(vec![69, 48], 77, vec![f23], vec![0, 1]));

    // ReduceSumF32: empty ops, [0] over DiagonalExtract -> TraceSum, and [1] -> unchanged
    bundles.push(mk_bundle(
        TpuOpCode::ReduceSumF32,
        Vec::new(),
        78,
        Vec::new(),
        None,
    ));
    let mut red_diag = mk_bundle(
        TpuOpCode::ReduceSumF32,
        vec![77],
        79,
        vec![f2.clone()],
        Some(mk_shape(ElementType::F32, &[])),
    );
    red_diag.attrs.reduce_dims = vec![0];
    red_diag.attrs.reduce_op_kind = CollectiveReductionOp::Sum;
    bundles.push(red_diag);
    let mut red_other = mk_bundle(
        TpuOpCode::ReduceSumF32,
        vec![77],
        80,
        vec![f2.clone()],
        Some(mk_shape(ElementType::F32, &[])),
    );
    red_other.attrs.reduce_dims = vec![1];
    red_other.attrs.reduce_op_kind = CollectiveReductionOp::Sum;
    bundles.push(red_other);

    // Also test identity Slice folding when `output_slots` is empty (`&[]`)
    let mut sl_ident = mk_bundle(
        TpuOpCode::Slice,
        vec![100],
        81,
        vec![f22.clone()],
        Some(f22),
    );
    sl_ident.attrs.slice_starts = vec![0, 0];
    sl_ident.attrs.slice_strides = vec![1, 1];
    bundles.push(sl_ident);

    let rewrites = simplify_algebraic_basis_and_linalg_bundles(&mut bundles, &[]);
    assert!(rewrites >= 7);
    assert!(
        bundles
            .iter()
            .any(|b| b.output_slot == 76 && b.opcode == TpuOpCode::MulF32)
    );
    assert!(
        bundles
            .iter()
            .any(|b| b.output_slot == 79 && b.opcode == TpuOpCode::TraceSum)
    );
}
