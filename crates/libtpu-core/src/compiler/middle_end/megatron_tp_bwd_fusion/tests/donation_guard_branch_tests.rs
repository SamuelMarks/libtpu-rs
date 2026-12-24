//! Unit tests for `Select`/`Rsqrt` backward branches and whole-step donation guards.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Exercises remaining guard combinations in `run_on_hlo_module` and `analyze_framework_backward_bundles`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_megatron_tp_bwd_select_rsqrt_and_donation_guard_branches() -> LibTpuResult<()> {
    let mut hlo = HloModuleProto {
        name: String::from("select_before_max"),
        computations: vec![HloComputationProto {
            name: String::from("main"),
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    opcode: String::from("select"),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    opcode: String::from("maximum"),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let hlo_rep = MegatronTpBackwardFusionPass.run_on_hlo_module(&mut hlo)?;
    assert_eq!(hlo_rep.fused_tf_relu_dual_grad_blocks, 0);

    let mk_b = |opcode: TpuOpCode| TpuInstructionBundle {
        opcode,
        operand_slots: Vec::new(),
        output_slot: 0,
        pc_offset: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    };
    let (rep_a, opt_a) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
        &[
            mk_b(TpuOpCode::Select),
            mk_b(TpuOpCode::AddF32),
            mk_b(TpuOpCode::DotGeneralF32),
            mk_b(TpuOpCode::ExpF32),
            mk_b(TpuOpCode::DotGeneralF32),
            mk_b(TpuOpCode::MulF32),
        ],
        &[],
        &[],
    );
    assert_eq!(rep_a.fused_swiglu_bwd_blocks, 0);
    assert_eq!(rep_a.fused_tf_relu_dual_grad_blocks, 0);
    assert_eq!(opt_a.fused_parameter_groups, 0);

    let (rep_b, opt_b) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
        &[mk_b(TpuOpCode::Rsqrt), mk_b(TpuOpCode::AddF32)],
        &[],
        &[],
    );
    assert_eq!(rep_b.fused_rmsnorm_bwd_blocks, 0);
    assert_eq!(opt_b.fused_parameter_groups, 0);

    let small_sh = Shape::new(crate::types::ElementType::F32, vec![4], None, None)?;
    let weight_sh = Shape::new(crate::types::ElementType::F32, vec![256, 256], None, None)?;
    let rsqrt_sub = [mk_b(TpuOpCode::Rsqrt), mk_b(TpuOpCode::SubF32)];
    let (_, opt_short_out) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
        &rsqrt_sub,
        std::slice::from_ref(&weight_sh),
        std::slice::from_ref(&weight_sh),
    );
    assert_eq!(opt_short_out.fused_parameter_groups, 0);

    let (_, opt_no_match) = MegatronTpBackwardFusionPass.analyze_framework_backward_bundles(
        &rsqrt_sub,
        std::slice::from_ref(&weight_sh),
        &[small_sh.clone(), small_sh.clone(), small_sh],
    );
    assert_eq!(opt_no_match.fused_parameter_groups, 0);
    assert_eq!(opt_no_match.donation_pairs.len(), 0);

    // Whole-step donation planning across all 3 frameworks + alias conflict branches
    let h_dim = LlmHiddenDimension::new(4096)?;
    for sched in [
        WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW,
        WholeStepFusionScheduleKind::TorchDynamoAotAutogradAdamW,
        WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW,
    ] {
        let plan = plan_whole_step_training_donations(
            sched,
            h_dim,
            &[ParameterSlotIndex(0), ParameterSlotIndex(1)],
            &[ParameterSlotIndex(2), ParameterSlotIndex(3)],
            &[ParameterSlotIndex(4), ParameterSlotIndex(5)],
            &[
                OutputSlotIndex(1),
                OutputSlotIndex(2),
                OutputSlotIndex(3),
                OutputSlotIndex(4),
                OutputSlotIndex(5),
                OutputSlotIndex(6),
            ],
        )?;
        assert_eq!(plan.schedule, sched);
        assert_eq!(plan.donation_pairs.len(), 6);
    }
    assert!(matches!(
        plan_whole_step_training_donations(
            WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW,
            h_dim,
            &[],
            &[],
            &[],
            &[],
        ),
        Err(LibTpuError::WholeStepTrainingDonationError(_))
    ));
    assert!(matches!(
        plan_whole_step_training_donations(
            WholeStepFusionScheduleKind::TorchDynamoAotAutogradAdamW,
            h_dim,
            &[ParameterSlotIndex(0)],
            &[ParameterSlotIndex(1)],
            &[ParameterSlotIndex(1)],
            &[OutputSlotIndex(0), OutputSlotIndex(1), OutputSlotIndex(2)],
        ),
        Err(LibTpuError::WholeStepTrainingDonationError(_))
    ));
    assert!(matches!(
        plan_whole_step_training_donations(
            WholeStepFusionScheduleKind::TfXlaJitCrossReplicaAdamW,
            h_dim,
            &[ParameterSlotIndex(0)],
            &[ParameterSlotIndex(1)],
            &[ParameterSlotIndex(2)],
            &[OutputSlotIndex(0), OutputSlotIndex(0), OutputSlotIndex(1)],
        ),
        Err(LibTpuError::WholeStepTrainingDonationError(_))
    ));
    for (m_slots, v_slots, o_slots) in [
        (
            &[] as &[ParameterSlotIndex],
            &[ParameterSlotIndex(2)] as &[ParameterSlotIndex],
            &[OutputSlotIndex(0), OutputSlotIndex(1), OutputSlotIndex(2)] as &[OutputSlotIndex],
        ),
        (
            &[ParameterSlotIndex(1)],
            &[],
            &[OutputSlotIndex(0), OutputSlotIndex(1), OutputSlotIndex(2)],
        ),
        (
            &[ParameterSlotIndex(1)],
            &[ParameterSlotIndex(2)],
            &[OutputSlotIndex(0), OutputSlotIndex(1)],
        ),
    ] {
        assert!(matches!(
            plan_whole_step_training_donations(
                WholeStepFusionScheduleKind::JaxShardMapValueAndGradAdamW,
                h_dim,
                &[ParameterSlotIndex(0)],
                m_slots,
                v_slots,
                o_slots,
            ),
            Err(LibTpuError::WholeStepTrainingDonationError(_))
        ));
    }

    // MasterWeightPrecisionPolicy fused FP32-master -> BF16 RNE & Kahan compensation
    let adamw_hp = FusedOptimizerHyperparams {
        kind: FusedOptimizerKind::AdamW,
        lr: 1.0e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1.0e-8,
        weight_decay: 1.0e-2,
        step: 1,
    };
    let mut master_p = [1.0_f32, -0.5, 0.25, -0.125];
    let mut kahan_c = [0.0_f32; 4];
    let grad_bf16 = [
        0x3DCC_CCCD_u32 >> 16,
        0xBE4C_CCCD_u32 >> 16,
        0x3E80_0000_u32 >> 16,
        0,
    ];
    let grad_bf16_u16: Vec<u16> = grad_bf16
        .iter()
        .map(|&w| u16::try_from(w).unwrap_or(0))
        .collect();
    let mut exp_m = [0.0_f32; 4];
    let mut exp_v = [0.0_f32; 4];
    let mut packed_bf16 = [0_u16; 4];
    eval_fp32_master_fused_cast_adamw_step(
        MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
        &adamw_hp,
        &mut master_p,
        &mut kahan_c,
        &grad_bf16_u16,
        &mut exp_m,
        &mut exp_v,
        &mut packed_bf16,
    )?;
    assert_ne!(packed_bf16[0], 0);
    eval_fp32_master_fused_cast_adamw_step(
        MasterWeightPrecisionPolicy::Bf16InPlaceWithKahanComp,
        &adamw_hp,
        &mut master_p,
        &mut kahan_c,
        &grad_bf16_u16,
        &mut exp_m,
        &mut exp_v,
        &mut packed_bf16,
    )?;
    assert!(
        eval_fp32_master_fused_cast_adamw_step(
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
            &adamw_hp,
            &mut [],
            &mut [],
            &[],
            &mut [],
            &mut [],
            &mut [],
        )
        .is_err()
    );
    assert_eq!(f32_to_bf16_rne_bits(f32::INFINITY), 0x7F80);
    assert_eq!(f32_to_bf16_rne_bits(f32::NAN) & 0x7FC0, 0x7FC0);
    assert!(
        eval_fp32_master_fused_cast_adamw_step(
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
            &adamw_hp,
            &mut master_p,
            &mut [0.0_f32; 2],
            &grad_bf16_u16,
            &mut exp_m,
            &mut exp_v,
            &mut packed_bf16,
        )
        .is_err()
    );
    assert!(
        eval_fp32_master_fused_cast_adamw_step(
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
            &adamw_hp,
            &mut master_p,
            &mut kahan_c,
            &[0_u16; 2],
            &mut exp_m,
            &mut exp_v,
            &mut packed_bf16,
        )
        .is_err()
    );
    assert!(
        eval_fp32_master_fused_cast_adamw_step(
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
            &adamw_hp,
            &mut master_p,
            &mut kahan_c,
            &grad_bf16_u16,
            &mut [0.0_f32; 2],
            &mut exp_v,
            &mut packed_bf16,
        )
        .is_err()
    );
    assert!(
        eval_fp32_master_fused_cast_adamw_step(
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
            &adamw_hp,
            &mut master_p,
            &mut kahan_c,
            &grad_bf16_u16,
            &mut exp_m,
            &mut [0.0_f32; 2],
            &mut packed_bf16,
        )
        .is_err()
    );
    assert!(
        eval_fp32_master_fused_cast_adamw_step(
            MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
            &adamw_hp,
            &mut master_p,
            &mut kahan_c,
            &grad_bf16_u16,
            &mut exp_m,
            &mut exp_v,
            &mut [0_u16; 2],
        )
        .is_err()
    );
    for bad_hp in [
        FusedOptimizerHyperparams {
            lr: f32::NAN,
            ..adamw_hp
        },
        FusedOptimizerHyperparams {
            lr: 0.0,
            ..adamw_hp
        },
        FusedOptimizerHyperparams {
            beta1: 1.0,
            ..adamw_hp
        },
        FusedOptimizerHyperparams {
            beta2: -0.1,
            ..adamw_hp
        },
        FusedOptimizerHyperparams {
            eps: f32::INFINITY,
            ..adamw_hp
        },
        FusedOptimizerHyperparams {
            eps: 0.0,
            ..adamw_hp
        },
        FusedOptimizerHyperparams {
            step: 0,
            ..adamw_hp
        },
    ] {
        assert!(
            eval_fp32_master_fused_cast_adamw_step(
                MasterWeightPrecisionPolicy::Fp32MasterFusedCastIntoPack,
                &bad_hp,
                &mut master_p,
                &mut kahan_c,
                &grad_bf16_u16,
                &mut exp_m,
                &mut exp_v,
                &mut packed_bf16,
            )
            .is_err()
        );
    }

    // TensorFlow XLA JIT ReluGrad + Dual MatMul + CrossReplicaSum + AdamW
    let seeded = [0.5_f32, -0.25, 0.75, 0.1];
    let pre_relu = [0.4_f32, -0.1, 0.3, 0.2];
    let dy = [0.2_f32, 0.5, -0.3, 0.4];
    let mut w1 = [0.3_f32, -0.2, 0.1, 0.4];
    let mut w1_m = [0.0_f32; 4];
    let mut w1_v = [0.0_f32; 4];
    let d_seeded = eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
        &adamw_hp, &seeded, &pre_relu, &dy, 0.25, &mut w1, &mut w1_m, &mut w1_v, 2, 2,
    )?;
    assert_eq!(d_seeded.len(), 4);
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp, &seeded, &pre_relu, &dy, 0.0, &mut w1, &mut w1_m, &mut w1_v, 0, 2,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp, &seeded, &pre_relu, &dy, 0.25, &mut w1, &mut w1_m, &mut w1_v, 2, 0,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp,
            &seeded,
            &pre_relu,
            &dy,
            f32::NAN,
            &mut w1,
            &mut w1_m,
            &mut w1_v,
            2,
            2,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp, &seeded, &pre_relu, &dy, 0.0, &mut w1, &mut w1_m, &mut w1_v, 2, 2,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp,
            &[0.1_f32; 2],
            &pre_relu,
            &dy,
            0.25,
            &mut w1,
            &mut w1_m,
            &mut w1_v,
            2,
            2,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp,
            &seeded,
            &[0.1_f32; 2],
            &dy,
            0.25,
            &mut w1,
            &mut w1_m,
            &mut w1_v,
            2,
            2,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp,
            &seeded,
            &pre_relu,
            &[0.1_f32; 2],
            0.25,
            &mut w1,
            &mut w1_m,
            &mut w1_v,
            2,
            2,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp,
            &seeded,
            &pre_relu,
            &dy,
            0.25,
            &mut [0.0_f32; 2],
            &mut w1_m,
            &mut w1_v,
            2,
            2,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp,
            &seeded,
            &pre_relu,
            &dy,
            0.25,
            &mut w1,
            &mut [0.0_f32; 2],
            &mut w1_v,
            2,
            2,
        )
        .is_err()
    );
    assert!(
        eval_tf_xla_jit_fused_relu_dual_grad_cross_replica_adamw(
            &adamw_hp,
            &seeded,
            &pre_relu,
            &dy,
            0.25,
            &mut w1,
            &mut w1_m,
            &mut [0.0_f32; 2],
            2,
            2,
        )
        .is_err()
    );

    // Binary-tree replica reduction + silicon VLIW graduation descriptors
    let r0 = [1.0_f32, 2.0];
    let r1 = [3.0_f32, 4.0];
    let r2 = [5.0_f32, 6.0];
    let r3 = [7.0_f32, 8.0];
    let reduced4 = reduce_replicas_binary_tree_f32(&[&r0, &r1, &r2, &r3])?;
    assert_eq!(reduced4, vec![16.0, 20.0]);
    let reduced3 = reduce_replicas_binary_tree_f32(&[&r0, &r1, &r2])?;
    assert_eq!(reduced3, vec![9.0, 12.0]);
    assert!(reduce_replicas_binary_tree_f32(&[]).is_err());
    assert!(reduce_replicas_binary_tree_f32(&[&r0, &[1.0_f32]]).is_err());

    let vliw_guest = lower_megatron_tp_backward_silicon_vliw(
        HibSiliconSecurityState::HypervisorGatedGuest,
        DualGemmBackwardKind::SwiGluGateUpDualGrad,
        h_dim,
        4,
    );
    assert!(!vliw_guest.silicon_mxu_active);
    let vliw_silicon = lower_megatron_tp_backward_silicon_vliw(
        HibSiliconSecurityState::AuthenticatedBareMetal,
        DualGemmBackwardKind::InputAndWeightGradSharedDy,
        h_dim,
        4,
    );
    assert!(vliw_silicon.silicon_mxu_active);
    assert_eq!(vliw_silicon.ici_ring_dma_slot.dma_opcode, 3);

    // Phase 3 §6.2: `eval_fused_outer_product_into_adamw_in_place` (`Fp32Master`, `Bf16Kahan`, and error guards)
    let pkt = crate::types::AdamWHyperparamPacket::for_step(1.0e-2, 0.9, 0.999, 1.0e-8, 0.01, 1)?;
    let act_x = vec![0.5_f32; 4 * 70];
    let grad_dy = vec![0.25_f32; 4 * 68];
    let mut mw = vec![1.0_f32; 70 * 68];
    let mut kc = vec![0.0_f32; 70 * 68];
    let mut em = vec![0.0_f32; 70 * 68];
    let mut ev = vec![0.0_f32; 70 * 68];
    let mut bf = vec![0_u16; 70 * 68];
    assert!(matches!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::SeparateGradAndAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            4,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut em,
            &mut ev,
            &mut bf,
        ),
        Err(LibTpuError::FusedBackwardAdamWTileError(_))
    ));
    assert!(matches!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            0,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut em,
            &mut ev,
            &mut bf,
        ),
        Err(LibTpuError::FusedBackwardAdamWTileError(_))
    ));
    eval_fused_outer_product_into_adamw_in_place(
        crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
        &pkt,
        &act_x,
        &grad_dy,
        4,
        70,
        68,
        &mut mw,
        &mut kc,
        &mut em,
        &mut ev,
        &mut bf,
    )?;
    assert!(mw.first().copied().unwrap_or(1.0) < 1.0_f32);
    eval_fused_outer_product_into_adamw_in_place(
        crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoBf16KahanAdamW,
        &pkt,
        &act_x,
        &grad_dy,
        4,
        70,
        68,
        &mut mw,
        &mut kc,
        &mut em,
        &mut ev,
        &mut bf,
    )?;
    assert_ne!(bf.first().copied().unwrap_or(0), 0);
    // Exercise remaining geometry and AdamWHyperparamPacket validation clauses:
    for (bm, hk, hn) in [(65_usize, 4_usize, 4_usize), (4, 0, 4)] {
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &pkt,
                &act_x,
                &grad_dy,
                bm,
                hk,
                hn,
                &mut mw,
                &mut kc,
                &mut em,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
    }
    assert!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &[],
            &grad_dy,
            4,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut em,
            &mut ev,
            &mut bf,
        )
        .is_err()
    );
    assert!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &act_x,
            &[],
            4,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut em,
            &mut ev,
            &mut bf,
        )
        .is_err()
    );
    assert!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            4,
            70,
            68,
            &mut [],
            &mut kc,
            &mut em,
            &mut ev,
            &mut bf,
        )
        .is_err()
    );
    assert!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            4,
            70,
            68,
            &mut mw,
            &mut [],
            &mut em,
            &mut ev,
            &mut bf,
        )
        .is_err()
    );
    assert!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            4,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut [],
            &mut ev,
            &mut bf,
        )
        .is_err()
    );
    assert!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            4,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut em,
            &mut [],
            &mut bf,
        )
        .is_err()
    );
    assert!(
        eval_fused_outer_product_into_adamw_in_place(
            crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
            &pkt,
            &act_x,
            &grad_dy,
            4,
            70,
            68,
            &mut mw,
            &mut kc,
            &mut em,
            &mut ev,
            &mut [],
        )
        .is_err()
    );
    for bad_pkt in [
        crate::types::AdamWHyperparamPacket {
            lr: f32::NAN,
            ..pkt
        },
        crate::types::AdamWHyperparamPacket { lr: 0.0, ..pkt },
        crate::types::AdamWHyperparamPacket { b1_inv: 0.0, ..pkt },
        crate::types::AdamWHyperparamPacket { b2_inv: 0.0, ..pkt },
        crate::types::AdamWHyperparamPacket { eps: 0.0, ..pkt },
    ] {
        assert!(
            eval_fused_outer_product_into_adamw_in_place(
                crate::types::FusedBackwardUpdateKind::StreamingOuterProductIntoFp32MasterAdamW,
                &bad_pkt,
                &act_x,
                &grad_dy,
                4,
                70,
                68,
                &mut mw,
                &mut kc,
                &mut em,
                &mut ev,
                &mut bf,
            )
            .is_err()
        );
    }
    Ok(())
}
