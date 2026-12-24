//! Analytical gradient parity tests for `SwiGluBackward`, `RMSNormBackward`, and 6 optimizers.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Verifies finite-difference analytical gradients for `SwiGluBackward` and `RMSNormBackward`,
/// all 6 `FusedOptimizerKind` in-place kernels, and HLO pass error/happy branches.
#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn test_megatron_tp_bwd_and_fused_optimizer_exhaustive() -> LibTpuResult<()> {
    // 1. `eval_fused_swiglu_backward_f32` error guards + finite-difference gradient check
    let x = [0.4_f32, -0.3, 0.7, -0.5, 0.2, 0.6, -0.8, 0.1];
    let w = [
        0.25_f32, -0.4, 0.5, 0.2, // h=0: [g0, g1, u0, u1]
        -0.3, 0.6, -0.2, 0.35, // h=1
        0.45, 0.1, 0.3, -0.5, // h=2
        -0.15, -0.25, 0.4, 0.15, // h=3
    ];
    assert!(eval_fused_swiglu_backward_f32(&x, &x, &x, &x, &w, 0, 4, 2).is_err());

    let mut gate_pre = [0.0_f32; 4];
    let mut up_pre = [0.0_f32; 4];
    for tok in 0..2 {
        for j in 0..2 {
            let mut g = 0.0_f32;
            let mut u = 0.0_f32;
            for h in 0..4 {
                let xv = x.get(tok * 4 + h).copied().unwrap_or(0.0);
                let w_g = w.get(h * 4 + j).copied().unwrap_or(0.0);
                let w_u = w.get(h * 4 + 2 + j).copied().unwrap_or(0.0);
                g = xv.mul_add(w_g, g);
                u = xv.mul_add(w_u, u);
            }
            if let Some(gs) = gate_pre.get_mut(tok * 2 + j) {
                *gs = g;
            }
            if let Some(us) = up_pre.get_mut(tok * 2 + j) {
                *us = u;
            }
        }
    }
    let d_out = [0.8_f32, -0.5, 0.3, 1.1];
    let sw_grads = eval_fused_swiglu_backward_f32(&x, &gate_pre, &up_pre, &d_out, &w, 2, 4, 2)?;
    assert_eq!(sw_grads.dx.len(), 8);
    assert_eq!(sw_grads.dw_gate_up_concat.len(), 16);

    // Finite-difference check on `x`
    let h_eps = 1.0e-3_f32;
    let eval_loss = |x_arr: &[f32; 8]| -> f32 {
        let mut loss = 0.0_f32;
        for tok in 0..2 {
            for j in 0..2 {
                let mut g = 0.0_f32;
                let mut u = 0.0_f32;
                for h in 0..4 {
                    let xv = x_arr.get(tok * 4 + h).copied().unwrap_or(0.0);
                    let w_g = w.get(h * 4 + j).copied().unwrap_or(0.0);
                    let w_u = w.get(h * 4 + 2 + j).copied().unwrap_or(0.0);
                    g = xv.mul_add(w_g, g);
                    u = xv.mul_add(w_u, u);
                }
                let silu = g / (1.0 + (-g).exp());
                let dov = d_out.get(tok * 2 + j).copied().unwrap_or(0.0);
                loss = (silu * u).mul_add(dov, loss);
            }
        }
        loss
    };
    for (idx, &dx_val) in sw_grads.dx.iter().enumerate() {
        let mut xp = x;
        let mut xm = x;
        if let Some(s) = xp.get_mut(idx) {
            *s += h_eps;
        }
        if let Some(s) = xm.get_mut(idx) {
            *s -= h_eps;
        }
        let num_g = (eval_loss(&xp) - eval_loss(&xm)) / (2.0 * h_eps);
        assert!((dx_val - num_g).abs() <= 2.5e-4);
    }

    // 2. `eval_fused_rmsnorm_backward_residual_f32` error guards + finite-difference check
    let rms_w = [1.2_f32, 0.8, 1.5, 0.9];
    let d_norm = [0.5_f32, -0.2, 0.7, -0.4, -0.3, 0.9, 0.1, -0.6];
    let d_res = [0.1_f32, 0.2, -0.1, 0.3, 0.4, -0.2, 0.05, 0.15];
    assert!(
        eval_fused_rmsnorm_backward_residual_f32(&x, &rms_w, &d_norm, &d_res, 0.0, 2, 4).is_err()
    );
    let rms_grads =
        eval_fused_rmsnorm_backward_residual_f32(&x, &rms_w, &d_norm, &d_res, 1.0e-5, 2, 4)?;
    let eval_rms_loss = |x_arr: &[f32; 8]| -> f32 {
        let mut loss = 0.0_f32;
        for tok in 0..2 {
            let mut sq = 0.0_f32;
            for h in 0..4 {
                let xv = x_arr.get(tok * 4 + h).copied().unwrap_or(0.0);
                sq = xv.mul_add(xv, sq);
            }
            let inv = 1.0_f32 / sq.mul_add(0.25, 1.0e-5).sqrt();
            for (h, &rw) in rms_w.iter().enumerate() {
                let idx = tok * 4 + h;
                let xv = x_arr.get(idx).copied().unwrap_or(0.0);
                let dnv = d_norm.get(idx).copied().unwrap_or(0.0);
                let drv = d_res.get(idx).copied().unwrap_or(0.0);
                loss += xv.mul_add(drv, xv * inv * rw * dnv);
            }
        }
        loss
    };
    for (idx, &dx_val) in rms_grads.dx_with_residual.iter().enumerate() {
        let mut xp = x;
        let mut xm = x;
        if let Some(s) = xp.get_mut(idx) {
            *s += h_eps;
        }
        if let Some(s) = xm.get_mut(idx) {
            *s -= h_eps;
        }
        let num_g = (eval_rms_loss(&xp) - eval_rms_loss(&xm)) / (2.0 * h_eps);
        assert!((dx_val - num_g).abs() <= 2.5e-4);
    }

    // 3. `apply_fused_optimizer_step_in_place` across all 6 `FusedOptimizerKind` variants + error guard
    let bad_hp = FusedOptimizerHyperparams {
        kind: FusedOptimizerKind::AdamW,
        lr: 0.0,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1.0e-8,
        weight_decay: 0.01,
        step: 1,
    };
    assert!(
        apply_fused_optimizer_step_in_place(&bad_hp, &mut [1.0], &mut [0.0], &mut [0.0], &[0.1])
            .is_err()
    );
    for kind in [
        FusedOptimizerKind::SgdMomentum,
        FusedOptimizerKind::Adagrad,
        FusedOptimizerKind::Adam,
        FusedOptimizerKind::AdamW,
        FusedOptimizerKind::Lion,
        FusedOptimizerKind::Adafactor,
    ] {
        let hp = FusedOptimizerHyperparams {
            kind,
            lr: 1.0e-2,
            beta1: 0.9,
            beta2: 0.99,
            eps: 1.0e-8,
            weight_decay: 0.01,
            step: 1,
        };
        let mut p = [1.0_f32, -1.0, 0.5];
        let mut m = [0.0_f32; 3];
        let mut v = [0.0_f32; 3];
        let g = [0.25_f32, -0.4, 0.0];
        apply_fused_optimizer_step_in_place(&hp, &mut p, &mut m, &mut v, &g)?;
        assert!(p.first().copied().unwrap_or(1.0_f32) < 1.0_f32);
    }

    // 4. `MegatronTpBackwardFusionPass` & `FusedOptimizerStepPass` HLO runs (happy + error branches)
    let mut bwd_fa = FrontendAttributes::default();
    bwd_fa.map.insert(
        String::from("megatron_bwd_hidden_dim"),
        String::from("8192"),
    );
    bwd_fa
        .map
        .insert(String::from("optimizer_param_dim"), String::from("8192"));
    let mut hlo = HloModuleProto {
        name: String::from("megatron_bwd_opt"),
        computations: vec![HloComputationProto {
            name: String::from("train_step"),
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    frontend_attributes: Some(bwd_fa),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("parameter"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    opcode: String::from("parameter"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    opcode: String::from("parameter"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    opcode: String::from("logistic"),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    opcode: String::from("rsqrt"),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    opcode: String::from("dot"),
                    operand_ids: vec![5, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    opcode: String::from("add"),
                    operand_ids: vec![6, 3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 9,
                    opcode: String::from("subtract"),
                    operand_ids: vec![1, 4],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let bwd_rep = MegatronTpBackwardFusionPass.run_on_hlo_module(&mut hlo)?;
    assert_eq!(bwd_rep.fused_swiglu_bwd_blocks, 1);
    assert_eq!(bwd_rep.fused_rmsnorm_bwd_blocks, 1);
    let opt_rep = FusedOptimizerStepPass.run_on_hlo_module(&mut hlo, FusedOptimizerKind::AdamW)?;
    assert_eq!(opt_rep.fused_parameter_groups, 1);
    assert_eq!(opt_rep.donation_pairs.len(), 3);

    let mut bad_bwd_fa = FrontendAttributes::default();
    bad_bwd_fa
        .map
        .insert(String::from("megatron_bwd_hidden_dim"), String::from("100"));
    let mut bad_bwd_hlo = HloModuleProto {
        name: String::from("bad_bwd"),
        computations: vec![HloComputationProto {
            name: String::from("main"),
            instructions: vec![HloInstructionProto {
                id: 1,
                opcode: String::from("parameter"),
                frontend_attributes: Some(bad_bwd_fa),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(matches!(
        MegatronTpBackwardFusionPass.run_on_hlo_module(&mut bad_bwd_hlo),
        Err(LibTpuError::AutodiffBackwardFusionError(_))
    ));

    let mut bad_opt_fa = FrontendAttributes::default();
    bad_opt_fa
        .map
        .insert(String::from("optimizer_param_dim"), String::from("0"));
    let mut bad_opt_hlo = HloModuleProto {
        name: String::from("bad_opt"),
        computations: vec![HloComputationProto {
            name: String::from("main"),
            instructions: vec![HloInstructionProto {
                id: 1,
                opcode: String::from("parameter"),
                frontend_attributes: Some(bad_opt_fa),
                ..HloInstructionProto::default()
            }],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    assert!(matches!(
        FusedOptimizerStepPass.run_on_hlo_module(&mut bad_opt_hlo, FusedOptimizerKind::Lion),
        Err(LibTpuError::AutodiffBackwardFusionError(_))
    ));

    // Exhaustively cover remaining parameter/slice validation guards and HLO pass branches
    assert!(
        eval_fused_swiglu_backward_f32(
            &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 16], 2, 0, 2
        )
        .is_err()
    );
    assert!(
        eval_fused_swiglu_backward_f32(
            &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 16], 2, 2, 0
        )
        .is_err()
    );
    assert!(
        eval_fused_swiglu_backward_f32(
            &[1.0; 1], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 16], 2, 2, 2
        )
        .is_err()
    );
    assert!(
        eval_fused_swiglu_backward_f32(
            &[1.0; 4], &[1.0; 1], &[1.0; 4], &[1.0; 4], &[1.0; 16], 2, 2, 2
        )
        .is_err()
    );
    assert!(
        eval_fused_swiglu_backward_f32(
            &[1.0; 4], &[1.0; 4], &[1.0; 1], &[1.0; 4], &[1.0; 16], 2, 2, 2
        )
        .is_err()
    );
    assert!(
        eval_fused_swiglu_backward_f32(
            &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 1], &[1.0; 16], 2, 2, 2
        )
        .is_err()
    );
    assert!(
        eval_fused_swiglu_backward_f32(
            &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 1], 2, 2, 2
        )
        .is_err()
    );

    assert!(
        eval_fused_rmsnorm_backward_residual_f32(&[], &[1.0; 2], &[1.0; 4], &[1.0; 4], 1e-5, 0, 2)
            .is_err()
    );
    assert!(
        eval_fused_rmsnorm_backward_residual_f32(&[1.0; 4], &[], &[1.0; 4], &[1.0; 4], 1e-5, 2, 0)
            .is_err()
    );
    assert!(
        eval_fused_rmsnorm_backward_residual_f32(
            &[1.0; 4],
            &[1.0; 2],
            &[1.0; 4],
            &[1.0; 4],
            f32::NAN,
            2,
            2
        )
        .is_err()
    );
    assert!(
        eval_fused_rmsnorm_backward_residual_f32(
            &[1.0; 1], &[1.0; 2], &[1.0; 4], &[1.0; 4], 1e-5, 2, 2
        )
        .is_err()
    );
    assert!(
        eval_fused_rmsnorm_backward_residual_f32(
            &[1.0; 4], &[1.0; 1], &[1.0; 4], &[1.0; 4], 1e-5, 2, 2
        )
        .is_err()
    );
    assert!(
        eval_fused_rmsnorm_backward_residual_f32(
            &[1.0; 4], &[1.0; 2], &[1.0; 1], &[1.0; 4], 1e-5, 2, 2
        )
        .is_err()
    );
    assert!(
        eval_fused_rmsnorm_backward_residual_f32(
            &[1.0; 4], &[1.0; 2], &[1.0; 4], &[1.0; 1], 1e-5, 2, 2
        )
        .is_err()
    );

    let base_hp = FusedOptimizerHyperparams {
        kind: FusedOptimizerKind::AdamW,
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        step: 1,
    };
    assert!(apply_fused_optimizer_step_in_place(&base_hp, &mut [], &mut [], &mut [], &[]).is_err());
    assert!(
        apply_fused_optimizer_step_in_place(
            &base_hp,
            &mut [1.0; 2],
            &mut [0.0; 1],
            &mut [0.0; 2],
            &[0.1; 2]
        )
        .is_err()
    );
    assert!(
        apply_fused_optimizer_step_in_place(
            &base_hp,
            &mut [1.0; 2],
            &mut [0.0; 2],
            &mut [0.0; 1],
            &[0.1; 2]
        )
        .is_err()
    );
    assert!(
        apply_fused_optimizer_step_in_place(
            &base_hp,
            &mut [1.0; 2],
            &mut [0.0; 2],
            &mut [0.0; 2],
            &[0.1; 1]
        )
        .is_err()
    );
    for bad_hp in [
        FusedOptimizerHyperparams {
            lr: f32::NAN,
            ..base_hp
        },
        FusedOptimizerHyperparams { lr: 0.0, ..base_hp },
        FusedOptimizerHyperparams {
            beta1: 1.0,
            ..base_hp
        },
        FusedOptimizerHyperparams {
            beta2: 1.0,
            ..base_hp
        },
        FusedOptimizerHyperparams {
            eps: f32::NAN,
            ..base_hp
        },
        FusedOptimizerHyperparams {
            eps: 0.0,
            ..base_hp
        },
        FusedOptimizerHyperparams {
            weight_decay: f32::NAN,
            ..base_hp
        },
        FusedOptimizerHyperparams {
            weight_decay: -0.1,
            ..base_hp
        },
        FusedOptimizerHyperparams { step: 0, ..base_hp },
    ] {
        assert!(
            apply_fused_optimizer_step_in_place(
                &bad_hp,
                &mut [1.0; 2],
                &mut [0.0; 2],
                &mut [0.0; 2],
                &[0.1; 2],
            )
            .is_err()
        );
    }

    let mut tuple_opt_hlo = HloModuleProto {
        name: String::from("tuple_opt"),
        computations: vec![
            HloComputationProto {
                name: String::from("non_matching"),
                instructions: vec![HloInstructionProto {
                    id: 1,
                    opcode: String::from("parameter"),
                    ..HloInstructionProto::default()
                }],
                ..HloComputationProto::default()
            },
            HloComputationProto {
                name: String::from("four_params_no_opt"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("add"),
                        operand_ids: vec![1, 2],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            HloComputationProto {
                name: String::from("tuple_step"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("sign"),
                        operand_ids: vec![4],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 6,
                        opcode: String::from("tuple"),
                        operand_ids: vec![1, 2, 3],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
        ],
        ..HloModuleProto::default()
    };
    let tup_rep =
        FusedOptimizerStepPass.run_on_hlo_module(&mut tuple_opt_hlo, FusedOptimizerKind::Lion)?;
    assert_eq!(tup_rep.fused_parameter_groups, 1);

    // Exercise HLO `1/(1+exp(-x))` SiLU + TensorFlow `ReluGrad` `compare -> select -> dot`
    let mut tf_silu_hlo = HloModuleProto {
        name: String::from("tf_relu_and_decomp_silu"),
        computations: vec![
            HloComputationProto {
                name: String::from("decomp_silu"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("exponential"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("divide"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("multiply"),
                        operand_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("dot"),
                        operand_ids: vec![3],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
            HloComputationProto {
                name: String::from("tf_relu_grad"),
                instructions: vec![
                    HloInstructionProto {
                        id: 10,
                        opcode: String::from("compare"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 11,
                        opcode: String::from("select"),
                        operand_ids: vec![10],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 12,
                        opcode: String::from("dot"),
                        operand_ids: vec![11],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            },
        ],
        ..HloModuleProto::default()
    };
    let tf_rep = MegatronTpBackwardFusionPass.run_on_hlo_module(&mut tf_silu_hlo)?;
    assert_eq!(tf_rep.fused_swiglu_bwd_blocks, 1);
    assert_eq!(tf_rep.fused_tf_relu_dual_grad_blocks, 1);

    // Exercise `analyze_framework_backward_bundles` across JAX/TorchDynamo/TF + AdamW donation pairs
    let mk_b = |opcode: TpuOpCode| TpuInstructionBundle {
        opcode,
        operand_slots: Vec::new(),
        output_slot: 0,
        pc_offset: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    };
    let fw_bundles = vec![
        mk_b(TpuOpCode::ExpF32),
        mk_b(TpuOpCode::DivF32),
        mk_b(TpuOpCode::CompareGt),
        mk_b(TpuOpCode::Select),
        mk_b(TpuOpCode::Rsqrt),
        mk_b(TpuOpCode::DotGeneralF32),
        mk_b(TpuOpCode::AddF32),
        mk_b(TpuOpCode::Sqrt),
        mk_b(TpuOpCode::SubF32),
    ];
    let small_sh = Shape::new(crate::types::ElementType::F32, vec![4], None, None)?;
    let weight_sh = Shape::new(crate::types::ElementType::F32, vec![256, 256], None, None)?;
    let (fw_bwd_rep, opt_fw) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
        &fw_bundles,
        &[
            small_sh,
            weight_sh.clone(),
            weight_sh.clone(),
            weight_sh.clone(),
        ],
        &[weight_sh.clone(), weight_sh.clone(), weight_sh.clone()],
    );
    assert_eq!(fw_bwd_rep.fused_swiglu_bwd_blocks, 1);
    assert_eq!(fw_bwd_rep.fused_tf_relu_dual_grad_blocks, 1);
    assert_eq!(fw_bwd_rep.fused_rmsnorm_bwd_blocks, 1);
    assert_eq!(opt_fw.fused_parameter_groups, 1);
    assert_eq!(opt_fw.donation_pairs.len(), 3);

    let (_, single_pair_opt) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
        &[
            mk_b(TpuOpCode::Logistic),
            mk_b(TpuOpCode::DotGeneralF32),
            mk_b(TpuOpCode::Sqrt),
            mk_b(TpuOpCode::SubF32),
        ],
        std::slice::from_ref(&weight_sh),
        &[
            weight_sh.clone(),
            Shape::new(crate::types::ElementType::F32, vec![2], None, None)?,
            Shape::new(crate::types::ElementType::F32, vec![2], None, None)?,
        ],
    );
    assert_eq!(single_pair_opt.fused_parameter_groups, 1);
    assert_eq!(single_pair_opt.donation_pairs.len(), 1);

    // Phase 1 §4.3: Rank-3 `[B=2, S=2, H=3]` `eval_fused_swiglu_backward_nd_f32` + error guards
    let x3 = [0.5_f32; 2 * 2 * 3];
    let gp3 = [0.25_f32; 2 * 2 * 2];
    let up3 = [0.75_f32; 2 * 2 * 2];
    let do3 = [1.0_f32; 2 * 2 * 2];
    let wc3 = [0.2_f32; 3 * 4];
    let (bwd3, dx_dims) =
        eval_fused_swiglu_backward_nd_f32(&x3, &[2, 2, 3], &gp3, &up3, &do3, &wc3, 2)?;
    assert_eq!(dx_dims, vec![2, 2, 3]);
    assert_eq!(bwd3.dx.len(), 12);
    assert!(eval_fused_swiglu_backward_nd_f32(&x3, &[3], &gp3, &up3, &do3, &wc3, 2).is_err());
    assert!(eval_fused_swiglu_backward_nd_f32(&x3, &[-1, 3], &gp3, &up3, &do3, &wc3, 2).is_err());
    assert!(eval_fused_swiglu_backward_nd_f32(&x3, &[0, 3], &gp3, &up3, &do3, &wc3, 2).is_err());
    Ok(())
}
