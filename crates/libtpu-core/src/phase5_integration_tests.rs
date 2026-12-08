//! Phase 5 unit and integration tests covering optical ICI hardware RDMA, physical `SparseCore` V2/V3
//! silicon dispatch across all 19 gradient optimizers, and `TpuScheduleAutotuner` / VMEM pipelining.

#![allow(clippy::too_many_lines)]

use crate::compiler::{
    AutotuneLevel, CompiledProgram, CooSparseEntry, EmbeddingCombiner, EmbeddingGatherDedupEngine,
    InstructionAttrs, LatencyHidingSchedulerPass, LloBundle, PufferfishIsaCodec,
    SparseCoreGradientOptimizer, SparseCoreOp, SparseCoreOptimizerConfig, SparseCoreSubcoreKind,
    SparseCoreTensorCoreSyncPipeline, SparseCoreV2Codec, SparseCoreV2Instruction,
    SparseCoreV3Codec, SparseCoreV3Instruction, SwingModuloPipeliner, TpuOpCode,
    encode_bundle_for_generation,
};
use crate::config::TpuInitConfig;
use crate::distributed::{
    DeadlockFreeIciRouter, IciCollectiveEngine, IciHardwareCollectiveKind, IciPortHealthTelemetry,
    IciSwitchCsrWord, MegaScaleMultiSocketTransport, MegascaleCongestionController,
};
use crate::error::LibTpuResult;
use crate::hal::{
    ArchitecturalBitStreamEngine, BAR0_CSR_ICI_PORT_HEALTH_BASE, BAR0_CSR_ICI_ROUTING_TABLE_CTRL,
    BAR0_CSR_SPARSECORE_RUN_CONTROL, BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE,
    BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, BAR0_CSR_TENSORCORE_STATUS, ChipRegisterMap,
    ClockIslandPowerFlags, HBM_CMEM_RODATA_BASE, HBM_IMEM_SPARSECORE_BASE,
    HBM_IMEM_TENSORCORE_BASE, IciLinkHealthFlags, KernelDriverMode, LinuxDeviceHal,
    MockKernelSyscalls, PllLockStatusFlags, SparseHbmStore, SpmdCollectiveRendezvousEngine,
    TensorCoreStatusFlags, TpuHal as _, VirtualIciTorusFabric,
};
use crate::proto::{
    DeepseaVirtualChannelControlProto, HloComputationProto, HloInstructionProto, HloModuleProto,
    PrimitiveType, ShapeProto,
};
use crate::types::{
    ByteSize, ChipCoordinates, CollectiveReductionOp, DeviceId, ElementType, IciPortId, MemoryKind,
    MmioOffset, SyncFlagId, TpuGeneration,
};
use parking_lot::Mutex;
use std::sync::Arc;

/// Verifies optical ICI switch CSR table encoding, port link-health telemetry polling, live BFS
/// fault-bypass re-routing, and hardware `PufferfishOpticalDmaDescriptor` RDMA ring emission.
#[test]
fn test_phase5_optical_ici_switch_csrs_health_reroute_and_rdma_programs() -> LibTpuResult<()> {
    let mut router = DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(4, 4, 8));
    let origin = ChipCoordinates::new(0, 0, 0);
    for p in 0..6_u8 {
        assert!(router.neighbor_along_port(origin, IciPortId(p)).is_some());
    }
    assert!(router.neighbor_along_port(origin, IciPortId(9)).is_none());

    // Non-wrapped 2x2x1 boundary check across all 6 ports
    let small_router =
        DeadlockFreeIciRouter::new(TpuGeneration::V5e, ChipCoordinates::new(2, 2, 1));
    assert!(
        small_router
            .neighbor_along_port(ChipCoordinates::new(1, 1, 0), IciPortId(0))
            .is_none()
    );
    assert!(
        small_router
            .neighbor_along_port(ChipCoordinates::new(0, 0, 0), IciPortId(1))
            .is_none()
    );
    assert!(
        small_router
            .neighbor_along_port(ChipCoordinates::new(1, 1, 0), IciPortId(2))
            .is_none()
    );
    assert!(
        small_router
            .neighbor_along_port(ChipCoordinates::new(0, 0, 0), IciPortId(3))
            .is_none()
    );
    assert!(
        small_router
            .neighbor_along_port(ChipCoordinates::new(0, 0, 0), IciPortId(4))
            .is_none()
    );
    assert!(
        small_router
            .neighbor_along_port(ChipCoordinates::new(0, 0, 0), IciPortId(5))
            .is_none()
    );

    let (rtable, csr_words) = router.encode_hardware_switch_csr_table(origin)?;
    assert_eq!(rtable.entries.len(), 128);
    assert_eq!(csr_words.len(), 128);
    let mut saw_vc_high = false;
    for &word in &csr_words {
        let (dst_id, target, vc) = word.unpack();
        let repacked = IciSwitchCsrWord::pack(dst_id, &target);
        assert_eq!(repacked, word);
        if target.vc_control == Some(DeepseaVirtualChannelControlProto::VcForceHigh as i32) {
            assert_eq!(vc.0, 1);
            saw_vc_high = true;
        }
    }
    assert!(saw_vc_high);

    // Degrade port 0 (+X) with high FEC errors -> triggers live BFS fault-bypass re-routing
    let nominal = IciLinkHealthFlags::nominal_healthy_for_generation(TpuGeneration::V4);
    let degraded = [
        IciPortHealthTelemetry {
            port_id: IciPortId(0),
            health_flags: nominal | IciLinkHealthFlags::FEC_SYMBOL_WARN,
            fec_symbol_errors: 2_000_000,
            credit_stall_cycles: 5,
        },
        IciPortHealthTelemetry {
            port_id: IciPortId(1),
            health_flags: nominal,
            fec_symbol_errors: 0,
            credit_stall_cycles: 0,
        },
    ];
    let newly_faulted = router.ingest_port_health_telemetry(origin, &degraded)?;
    assert_eq!(newly_faulted, 1);
    let bypass = router.compute_deadlock_free_route(origin, ChipCoordinates::new(1, 0, 0))?;
    assert!(bypass.len() > 1);

    // Recover port 0 back to nominal healthy
    let recovered = [IciPortHealthTelemetry {
        port_id: IciPortId(0),
        health_flags: nominal,
        fec_symbol_errors: 0,
        credit_stall_cycles: 0,
    }];
    assert_eq!(router.ingest_port_health_telemetry(origin, &recovered)?, 0);
    assert_eq!(
        router
            .compute_deadlock_free_route(origin, ChipCoordinates::new(1, 0, 0))?
            .len(),
        1
    );

    // Emit optical RDMA ring programs across all 6 collective kinds & generations
    let rank_coords = [
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(1, 0, 0),
        ChipCoordinates::new(1, 1, 0),
        ChipCoordinates::new(0, 1, 0),
    ];
    for (kind, red_op) in [
        (
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
        ),
        (
            IciHardwareCollectiveKind::ReduceScatter,
            CollectiveReductionOp::Product,
        ),
        (
            IciHardwareCollectiveKind::AllGather,
            CollectiveReductionOp::Max,
        ),
        (
            IciHardwareCollectiveKind::AllToAll,
            CollectiveReductionOp::Min,
        ),
        (
            IciHardwareCollectiveKind::CollectivePermute,
            CollectiveReductionOp::Sum,
        ),
        (
            IciHardwareCollectiveKind::RaggedAllToAll,
            CollectiveReductionOp::Sum,
        ),
    ] {
        let prog = IciCollectiveEngine::emit_optical_rdma_collective_program(
            &router,
            kind,
            red_op,
            0,
            &rank_coords,
            SyncFlagId(4),
        )?;
        assert!(!prog.bundles.is_empty(), "expected >= 1 RDMA bundle");
        if let Some(first_40) = prog.encoded_imem.get(..40) {
            let opt = PufferfishIsaCodec::decode_optical_descriptor(first_40)?;
            assert_eq!(
                opt.cmem_enabled,
                matches!(
                    kind,
                    IciHardwareCollectiveKind::AllReduce | IciHardwareCollectiveKind::ReduceScatter
                )
            );
        }
    }
    for p in 0..=6_u32 {
        let _ = IciCollectiveEngine::optical_descriptor_for_port(p, true);
    }
    let single_prog = IciCollectiveEngine::emit_optical_rdma_collective_program(
        &small_router,
        IciHardwareCollectiveKind::AllReduce,
        CollectiveReductionOp::Sum,
        0,
        &[origin],
        SyncFlagId(1),
    )?;
    assert_eq!(single_prog.bundles.len(), 1);
    assert!(
        IciCollectiveEngine::emit_optical_rdma_collective_program(
            &router,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            4,
            &rank_coords,
            SyncFlagId(1),
        )
        .is_err()
    );

    // Fatal fault on all 6 ports isolates node and returns IciOpticalLinkError
    let fatal_all: Vec<IciPortHealthTelemetry> = (0..6_u8)
        .map(|p| IciPortHealthTelemetry {
            port_id: IciPortId(p),
            health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT
                | IciLinkHealthFlags::CREDIT_STALL_FAULT,
            fec_symbol_errors: 50,
            credit_stall_cycles: 999,
        })
        .collect();
    assert!(
        router
            .ingest_port_health_telemetry(origin, &fatal_all)
            .is_err()
    );
    Ok(())
}

/// Verifies native zero-`f64` collective reductions (`F32`, `Bf16`, `S32`, `U32`),
/// `VirtualIciTorusFabric::execute_optical_rdma_ring_program`, and pooled `PinnedDmaBuffer`
/// framing in `MegaScaleMultiSocketTransport`.
#[test]
fn test_phase5_native_collectives_virtual_fabric_and_megascale_pinned_pool() -> LibTpuResult<()> {
    for et in [
        ElementType::F32,
        ElementType::Bf16,
        ElementType::S32,
        ElementType::U32,
    ] {
        let a = if et.is_integer() {
            et.pack_from_i64_slice(&[2, 4, 6, 8])
        } else {
            et.pack_from_f64_slice(&[1.5, 2.0, 3.0, 4.0])
        };
        let b = if et.is_integer() {
            et.pack_from_i64_slice(&[3, 1, 5, 2])
        } else {
            et.pack_from_f64_slice(&[0.5, 4.0, 1.0, 2.0])
        };
        for op in [
            CollectiveReductionOp::Sum,
            CollectiveReductionOp::Product,
            CollectiveReductionOp::Min,
            CollectiveReductionOp::Max,
        ] {
            let reduced = IciCollectiveEngine::reduce_pair_typed(&a, &b, et, op);
            assert_eq!(reduced.len(), a.len());
            if matches!(et, ElementType::F32 | ElementType::Bf16 | ElementType::S32) {
                let attrs = InstructionAttrs {
                    reduce_op_kind: op,
                    ..InstructionAttrs::default()
                };
                let outs = SpmdCollectiveRendezvousEngine::execute_rendezvous(
                    TpuOpCode::AllReduceSumF32,
                    et,
                    &[a.clone(), b.clone()],
                    &attrs,
                );
                assert_eq!(outs.len(), 2);
            }
        }
        if matches!(et, ElementType::F32 | ElementType::Bf16 | ElementType::S32) {
            for opcode in [
                TpuOpCode::AllGather,
                TpuOpCode::ReduceScatter,
                TpuOpCode::AllToAll,
                TpuOpCode::CollectivePermute,
            ] {
                let outs = SpmdCollectiveRendezvousEngine::execute_rendezvous(
                    opcode,
                    et,
                    &[a.clone(), b.clone()],
                    &InstructionAttrs::default(),
                );
                assert_eq!(outs.len(), 2);
            }
            let perm_attrs = InstructionAttrs {
                source_target_pairs: vec![(0, 1), (1, 0)],
                ..InstructionAttrs::default()
            };
            let swapped = SpmdCollectiveRendezvousEngine::execute_rendezvous(
                TpuOpCode::CollectivePermute,
                et,
                &[a, b.clone()],
                &perm_attrs,
            );
            assert_eq!(swapped.first(), Some(&b));
        }
    }

    // VirtualIciTorusFabric direct HBM-to-HBM optical RDMA ring execution
    let fabric = VirtualIciTorusFabric::new();
    let hbm0 = Arc::new(Mutex::new(SparseHbmStore::new()));
    let hbm1 = Arc::new(Mutex::new(SparseHbmStore::new()));
    hbm0.lock()
        .write_bytes(0x1000, &ElementType::F32.pack_from_f64_slice(&[2.0, 6.0]));
    hbm1.lock()
        .write_bytes(0x1000, &ElementType::F32.pack_from_f64_slice(&[4.0, 10.0]));
    fabric.register_chip(DeviceId(0), Arc::clone(&hbm0));
    fabric.register_chip(DeviceId(1), Arc::clone(&hbm1));
    let _ = fabric.post_and_reduce_collective(
        9,
        DeviceId(0),
        15,
        ElementType::F32,
        &ElementType::F32.pack_from_f64_slice(&[2.0, 3.0]),
    );
    let prod_res = fabric.post_and_reduce_collective(
        9,
        DeviceId(1),
        15,
        ElementType::F32,
        &ElementType::F32.pack_from_f64_slice(&[4.0, 5.0]),
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&prod_res),
        vec![8.0, 15.0]
    );

    let router = DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(2, 1, 1));
    let coords = [ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(1, 0, 0)];
    for kind in [
        IciHardwareCollectiveKind::AllReduce,
        IciHardwareCollectiveKind::ReduceScatter,
        IciHardwareCollectiveKind::AllGather,
        IciHardwareCollectiveKind::AllToAll,
        IciHardwareCollectiveKind::CollectivePermute,
    ] {
        let prog = IciCollectiveEngine::emit_optical_rdma_collective_program(
            &router,
            kind,
            CollectiveReductionOp::Sum,
            0,
            &coords,
            SyncFlagId(7),
        )?;
        let sf = fabric.execute_optical_rdma_ring_program(
            &prog,
            &[(DeviceId(0), 0x1000, 0x2000), (DeviceId(1), 0x1000, 0x2000)],
            8,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert!(sf >= 7);
    }
    let bad_prog = IciCollectiveEngine::emit_optical_rdma_collective_program(
        &router,
        IciHardwareCollectiveKind::AllReduce,
        CollectiveReductionOp::Sum,
        0,
        &coords,
        SyncFlagId(1),
    )?;
    assert!(
        fabric
            .execute_optical_rdma_ring_program(
                &bad_prog,
                &[(DeviceId(99), 0x1000, 0x2000)],
                8,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
    );

    // MegaScaleMultiSocketTransport pooled PinnedDmaBuffer socket framing
    let transport =
        MegaScaleMultiSocketTransport::new(2, false, MegascaleCongestionController::default());
    let payload = vec![0xAB_u8; 8192];
    let rx = transport.striped_send_receive("phase5_pinned_key", 0, 0, &payload)?;
    assert_eq!(rx, payload);
    assert!(transport.pooled_pinned_buffer_count() >= 1);
    let rx2 = transport.striped_send_receive("phase5_pinned_key_2", 0, 0, &payload)?;
    assert_eq!(rx2, payload);
    Ok(())
}

/// Verifies `SparseCore` raw `F32`/`BF16` row gather & scatter, `ArchitecturalBitStreamEngine` V2/V3
/// `SparseCore` stream execution, and `SparseCoreTensorCoreSyncPipeline` across all 19 optimizers.
#[test]
fn test_phase5_sparsecore_raw_rows_and_all_19_optimizers_handshake() -> LibTpuResult<()> {
    assert_eq!(
        EmbeddingGatherDedupEngine::forward_gather_raw_rows(&[], &[], ElementType::F32, 0),
        Vec::<u8>::new()
    );
    let mut f32_tbl = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 10.0, 20.0, 100.0, 200.0]);
    let idx_bytes = ElementType::S32.pack_from_i64_slice(&[2, 0]);
    let gathered_f32 = EmbeddingGatherDedupEngine::forward_gather_raw_rows(
        &f32_tbl,
        &idx_bytes,
        ElementType::F32,
        2,
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&gathered_f32),
        vec![100.0, 200.0, 1.0, 2.0]
    );
    let upd_f32 = ElementType::F32.pack_from_f64_slice(&[5.0, 5.0, 1.0, 1.0]);
    EmbeddingGatherDedupEngine::scatter_add_raw_rows(
        &mut f32_tbl,
        &idx_bytes,
        &upd_f32,
        ElementType::F32,
        2,
    );
    assert_eq!(
        ElementType::F32.unpack_to_f64_vec(&f32_tbl),
        vec![2.0, 3.0, 10.0, 20.0, 105.0, 205.0]
    );

    let mut bf16_tbl = ElementType::Bf16.pack_from_f64_slice(&[1.0, 2.0, 4.0, 8.0]);
    let idx_bf16 = ElementType::S32.pack_from_i64_slice(&[1, 0]);
    let gathered_bf16 = EmbeddingGatherDedupEngine::forward_gather_raw_rows(
        &bf16_tbl,
        &idx_bf16,
        ElementType::Bf16,
        0,
    );
    assert_eq!(
        ElementType::Bf16.unpack_to_f64_vec(&gathered_bf16),
        vec![4.0, 8.0, 1.0, 2.0]
    );
    let upd_bf16 = ElementType::Bf16.pack_from_f64_slice(&[2.0, 2.0, 3.0, 3.0]);
    EmbeddingGatherDedupEngine::scatter_add_raw_rows(
        &mut bf16_tbl,
        &idx_bf16,
        &upd_bf16,
        ElementType::Bf16,
        2,
    );
    assert_eq!(
        ElementType::Bf16.unpack_to_f64_vec(&bf16_tbl),
        vec![4.0, 5.0, 6.0, 10.0]
    );
    EmbeddingGatherDedupEngine::scatter_add_raw_rows(
        &mut [],
        &idx_bf16,
        &upd_bf16,
        ElementType::F32,
        2,
    );
    EmbeddingGatherDedupEngine::scatter_add_raw_rows(
        &mut bf16_tbl,
        &idx_bf16,
        &[],
        ElementType::Bf16,
        2,
    );

    // ArchitecturalBitStreamEngine V2 & V3 BF16 SparseCore raw gather
    let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
    let tc_bundle = encode_bundle_for_generation(TpuGeneration::V5p, &LloBundle::default());
    let sc_v2 = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
        subcore: SparseCoreSubcoreKind::Tac,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        spmem_offset: 0,
        hbm_page_offset: 0x100,
        transfer_bytes: 16,
        sync_flag_id: 3,
    });
    hbm.lock().write_bytes(HBM_IMEM_TENSORCORE_BASE, &tc_bundle);
    hbm.lock().write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_v2);
    hbm.lock().write_bytes(0x2000, &f32_tbl);
    hbm.lock().write_bytes(0x3000, &idx_bytes);
    let mut cursor = 0_u32;
    let sum_v2 = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V5p,
        DeviceId(0),
        &hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        tc_bundle.len(),
        0,
        sc_v2.len(),
        &[(0x2000, f32_tbl.len()), (0x3000, idx_bytes.len())],
        &[(0x4000, 16)],
        0,
        &mut cursor,
    )?;
    assert_eq!(sum_v2.sc_instructions_retired, 1);

    let tc_v7 = encode_bundle_for_generation(TpuGeneration::V7x, &LloBundle::default());
    let sc_v3_bf16 = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
        subcore: SparseCoreSubcoreKind::Tac,
        op: SparseCoreOp::SpmemGatherDma,
        optimizer_id: 0,
        quant_mode: 1,
        vector_lanes: 16,
        spmem_offset: 0,
        hbm3e_byte_address: 0x2000,
        sync_flag_id: 5,
    });
    hbm.lock().write_bytes(HBM_IMEM_TENSORCORE_BASE, &tc_v7);
    hbm.lock()
        .write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc_v3_bf16);
    hbm.lock().write_bytes(0x2500, &bf16_tbl);
    hbm.lock().write_bytes(0x3500, &idx_bf16);
    let sum_v3 = ArchitecturalBitStreamEngine::execute_from_hbm(
        TpuGeneration::V7x,
        DeviceId(0),
        &hbm,
        None,
        HBM_IMEM_TENSORCORE_BASE,
        tc_v7.len(),
        0,
        sc_v3_bf16.len(),
        &[(0x2500, bf16_tbl.len()), (0x3500, idx_bf16.len())],
        &[(0x4500, 8)],
        0,
        &mut cursor,
    )?;
    assert_eq!(sum_v3.sc_instructions_retired, 1);

    // SparseCore <-> TensorCore SyncFlag producer-consumer handshake across all 19 optimizers
    let all_19_optimizers = [
        SparseCoreGradientOptimizer::Sgd,
        SparseCoreGradientOptimizer::Adagrad { epsilon: 1e-6 },
        SparseCoreGradientOptimizer::AdagradMomentum {
            momentum: 0.9,
            use_nesterov: true,
            exponent: 2.0,
            beta2: 0.99,
            epsilon: 1e-6,
        },
        SparseCoreGradientOptimizer::BoundedAdagrad {
            update_accumulator_first: true,
            max_var_update: 1.0,
            max_accumulator: 10.0,
        },
        SparseCoreGradientOptimizer::MdlAdagradLight {
            l2: 1e-4,
            lr_power: -0.5,
            min_servable_mdl_benefit: 0.01,
            mdl_benefit_rampup_coeff: 0.5,
        },
        SparseCoreGradientOptimizer::FrequencyAwareAdagrad {
            l1_regularization_strength: 1e-4,
            l2_regularization_strength: 1e-4,
            probability_exponent: 0.5,
            max_lr_multiplier: 2.0,
            accumulator_decay: 0.99,
        },
        SparseCoreGradientOptimizer::ProximalAdagrad { l1: 1e-4, l2: 1e-4 },
        SparseCoreGradientOptimizer::Adam {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            use_non_lazy_adam: false,
            use_sum_inside_sqrt: true,
        },
        SparseCoreGradientOptimizer::Ftrl {
            lr_power: -0.5,
            l1: 1e-4,
            l2: 1e-4,
            beta: 1.0,
            multiply_linear_by_lr: false,
        },
        SparseCoreGradientOptimizer::Lion {
            beta1: 0.9,
            beta2: 0.99,
        },
        SparseCoreGradientOptimizer::Momentum {
            momentum: 0.9,
            use_nesterov: false,
        },
        SparseCoreGradientOptimizer::RmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 1e-6,
        },
        SparseCoreGradientOptimizer::CenteredRmsProp {
            rho: 0.9,
            momentum: 0.1,
            epsilon: 1e-6,
        },
        SparseCoreGradientOptimizer::OnlineYogi {
            l1: 1e-4,
            l2: 1e-4,
            beta2: 0.99,
        },
        SparseCoreGradientOptimizer::ProximalYogi {
            l1: 1e-4,
            l2: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-6,
        },
        SparseCoreGradientOptimizer::Assign,
        SparseCoreGradientOptimizer::FrequencyEstimator {
            tau: 2.0,
            max_delta: 10.0,
            outlier_threshold: 5.0,
            weight_exponent: 0.5,
        },
        SparseCoreGradientOptimizer::UserDefinedProgram {
            program: Box::new(HloModuleProto::default()),
        },
        SparseCoreGradientOptimizer::Adadelta {
            rho: 0.95,
            epsilon: 1e-6,
        },
    ];

    let entries = [
        CooSparseEntry {
            sample_id: 0,
            row_id: 1,
            weight: 1.0,
        },
        CooSparseEntry {
            sample_id: 0,
            row_id: 3,
            weight: 0.5,
        },
        CooSparseEntry {
            sample_id: 1,
            row_id: 1,
            weight: 1.0,
        },
    ];
    for (idx, opt) in all_19_optimizers.into_iter().enumerate() {
        let target_gen = if idx % 2 == 0 {
            TpuGeneration::V5p
        } else {
            TpuGeneration::V7x
        };
        let pipeline = SparseCoreTensorCoreSyncPipeline::new(target_gen);
        let cfg = SparseCoreOptimizerConfig::new(opt, 0.05);
        let mut table = vec![0.5_f32; 8 * 4];
        let mut s0 = vec![0.1_f32; 8 * 4];
        let mut s1 = vec![0.1_f32; 8 * 4];
        let mut s2 = vec![0.1_f32; 8 * 4];
        let rep = pipeline.execute_forward_backward_handshake(
            8,
            4,
            2,
            &entries,
            EmbeddingCombiner::Mean,
            &cfg,
            &mut table,
            &mut s0,
            &mut s1,
            &mut s2,
            SyncFlagId(10),
            |fwd| fwd.iter().map(|&x| x * 0.25).collect(),
        )?;
        assert_eq!(rep.forward_activations.len(), 8);
        assert_eq!(rep.forward_gather_sync_flag, SyncFlagId(10));
        assert_eq!(rep.backward_grad_sync_flag, SyncFlagId(11));
        assert_eq!(rep.optimizer_done_sync_flag, SyncFlagId(12));
        assert!(rep.active_subcore_mask > 0);
    }

    // Error paths on SparseCoreTensorCoreSyncPipeline
    let v2_pipe = SparseCoreTensorCoreSyncPipeline::new(TpuGeneration::V2);
    let sgd_cfg = SparseCoreOptimizerConfig::new(SparseCoreGradientOptimizer::Sgd, 0.01);
    let mut dummy = vec![0.0_f32; 16];
    assert!(
        v2_pipe
            .execute_forward_backward_handshake(
                4,
                4,
                1,
                &[],
                EmbeddingCombiner::Sum,
                &sgd_cfg,
                &mut dummy,
                &mut [],
                &mut [],
                &mut [],
                SyncFlagId(1),
                |_| vec![0.0; 4],
            )
            .is_err()
    );
    let v5_pipe = SparseCoreTensorCoreSyncPipeline::new(TpuGeneration::V5p);
    assert!(
        v5_pipe
            .execute_forward_backward_handshake(
                4,
                4,
                1,
                &[],
                EmbeddingCombiner::Sum,
                &sgd_cfg,
                &mut dummy,
                &mut [],
                &mut [],
                &mut [],
                SyncFlagId(0),
                |_| vec![0.0; 4],
            )
            .is_err()
    );
    assert!(
        v5_pipe
            .execute_forward_backward_handshake(
                0,
                4,
                1,
                &[],
                EmbeddingCombiner::Sum,
                &sgd_cfg,
                &mut dummy,
                &mut [],
                &mut [],
                &mut [],
                SyncFlagId(1),
                |_| vec![0.0; 4],
            )
            .is_err()
    );
    assert!(
        v5_pipe
            .execute_forward_backward_handshake(
                4,
                4,
                1,
                &[],
                EmbeddingCombiner::Sum,
                &sgd_cfg,
                &mut dummy,
                &mut [],
                &mut [],
                &mut [],
                SyncFlagId(1),
                |_| vec![0.0; 2],
            )
            .is_err()
    );
    Ok(())
}

/// Verifies `LinuxDeviceHal` optical ICI switch CSR programming, link-health polling + live rerouting,
/// physical `SparseCore` V2/V3 `HBM_IMEM_SPARSECORE_BASE` + `SC0..SC3` dispatch, `LatencyHidingSchedulerPass`,
/// and `SwingModuloPipeliner::pipeline_multi_tile_mxu_dma_loop`.
#[test]
fn test_phase5_linux_hal_ici_sparsecore_and_latency_pipeliner() -> LibTpuResult<()> {
    let mut cfg = TpuInitConfig::default();
    cfg.apply_init_args(
        "--tpu_generation=v6e --tpu_chips_per_host_bounds=2,2,1 --xla_tpu_autotune_level=2",
    )?;
    assert_eq!(
        cfg.autotune_level(),
        AutotuneLevel::Level2ExhaustiveHardware
    );

    let hal = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        MockKernelSyscalls::new(0x0010_0000),
        &cfg,
    )?;
    assert_ne!(hal.read_bar0_csr(BAR0_CSR_ICI_ROUTING_TABLE_CTRL), 0);

    let mut router = DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
    router.mark_chip_faulty(ChipCoordinates::new(1, 1, 0));
    let programmed = hal.program_optical_ici_router_tables(&router)?;
    assert!(programmed >= 9);

    let mut healthy_router =
        DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
    let samples =
        hal.poll_ici_link_health_and_reroute(&mut healthy_router, ChipCoordinates::new(0, 0, 0))?;
    assert_eq!(samples.len(), 4);

    // Inject FEC error spike on port 0 in BAR0 CSR -> poll triggers live BFS fault-bypass reroute
    hal.write_bar0_csr(BAR0_CSR_ICI_PORT_HEALTH_BASE + 8, 5_000_000);
    let _ =
        hal.poll_ici_link_health_and_reroute(&mut healthy_router, ChipCoordinates::new(0, 0, 0))?;
    assert!(!healthy_router.faulted_links.is_empty());

    let rank_coords = [ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(0, 1, 0)];
    let rdma_prog = hal.dispatch_optical_ici_collective_rdma(
        DeviceId(0),
        &healthy_router,
        IciHardwareCollectiveKind::AllReduce,
        CollectiveReductionOp::Sum,
        0,
        &rank_coords,
        4096,
        SyncFlagId(3),
    )?;
    assert!(rdma_prog.encoded_imem.len() >= 32);

    // SparseCore V3 physical ASIC staging & SC0..SC3 doorbell dispatch on V6e
    let rmap = ChipRegisterMap::for_generation(TpuGeneration::V6e);
    let bar2_span = usize::try_from(rmap.tc0_vwait_sync_flag_state_csr.saturating_add(4096))
        .unwrap_or(16 * 1024 * 1024);
    let sc_prog = CompiledProgram::compile(
        "mlir",
        br#"module @sc_gather {
  func.func @main(%tbl: tensor<4x4xf32>, %idx: tensor<2xi32>) -> tensor<2x4xf32> {
    %0 = "stablehlo.gather"(%tbl, %idx) : (tensor<4x4xf32>, tensor<2xi32>) -> tensor<2x4xf32>
    return %0 : tensor<2x4xf32>
  }
}"#,
        b"",
    )?;
    let in0 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let in1 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let out0 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(32))?;
    let _ = hal.preload_physical_asic_executable(DeviceId(0), &sc_prog, &[in0, in1], &[out0])?;
    assert_ne!(hal.read_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL), 0);
    assert_eq!(hal.read_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE), 2);
    assert!(
        hal.read_bar0_csr(BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE + 8) > 0,
        "SPMEM tile window size must be programmed"
    );

    // Also test V4 SparseCore V2 physical ASIC submission end-to-end with BAR2 mapped!
    let mut cfg_v4 = TpuInitConfig::default();
    cfg_v4.apply_init_args("--tpu_generation=v4 --tpu_chips_per_host_bounds=1,1,1")?;
    let hal_v4 = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        MockKernelSyscalls::new(0x0010_0000),
        &cfg_v4,
    )?;
    let rmap_v4 = ChipRegisterMap::for_generation(TpuGeneration::V4);
    let span_v4 = usize::try_from(rmap_v4.tc0_vwait_sync_flag_state_csr.saturating_add(4096))
        .unwrap_or(bar2_span);
    let ap0 = hal_v4.attach_bar0_mmap(ByteSize(0x0010_0000))?;
    let ap2 = hal_v4.attach_bar2_mmap(ByteSize(span_v4))?;
    ap0.write_csr_u64(
        MmioOffset(rmap_v4.hib_revision_csr),
        (u64::from(TpuGeneration::V4.pcie_device_id()) << 16) | 0x0101,
    )?;
    ap0.write_csr_u64(
        MmioOffset(rmap_v4.pll_lock_status_csr),
        PllLockStatusFlags::required_for_generation(TpuGeneration::V4).bits(),
    )?;
    ap0.write_csr_u64(
        MmioOffset(rmap_v4.clock_island_status_csr),
        ClockIslandPowerFlags::required_for_generation(TpuGeneration::V4).bits(),
    )?;
    ap2.write_csr_u64(MmioOffset(rmap_v4.tc0_run_status_csr), 1)?;
    let _ = hal_v4.bring_up_physical_asic_sequencer(DeviceId(0), None)?;
    assert!(
        hal_v4
            .runtime_state()
            .is_device_sequencer_ready(DeviceId(0))
    );
    let v4_in0 = hal_v4.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
    let v4_in1 = hal_v4.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
    let v4_out = hal_v4.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(32))?;
    ap2.write_csr_u64(MmioOffset(rmap_v4.tc0_vwait_sync_flag_state_csr), 16)?;
    hal_v4.write_bar0_csr(
        BAR0_CSR_TENSORCORE_STATUS,
        TensorCoreStatusFlags::COMPLETED.bits(),
    );
    hal_v4.submit_physical_asic_program(DeviceId(0), &sc_prog, &[v4_in0, v4_in1], &[v4_out], 25)?;
    assert!(hal_v4.runtime_state().sparsecore_telemetry().1 >= 1);
    let _ = hal_v4.close();
    assert!(
        !hal_v4
            .runtime_state()
            .is_device_sequencer_ready(DeviceId(0))
    );

    // V2 chip without SparseCore returns subcore_mask == 0 cleanly
    let mut cfg_v2 = TpuInitConfig::default();
    cfg_v2.apply_init_args("--tpu_generation=v2 --tpu_chips_per_host_bounds=1,1,1")?;
    let hal_v2 = LinuxDeviceHal::open(
        KernelDriverMode::Gasket,
        MockKernelSyscalls::new(0x0010_0000),
        &cfg_v2,
    )?;
    assert_eq!(hal_v2.program_sparsecore_subcore_csrs(&[1; 16])?, 0);
    let _ = HBM_CMEM_RODATA_BASE;

    // LatencyHidingSchedulerPass overlapping both CopyStart/CopyDone and AllReduceStart/AllReduceDone with MXU Dot
    let mat_shape = ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: vec![128, 128],
        is_dynamic_dimension: vec![false, false],
        ..ShapeProto::default()
    };
    let mut hlo_mod = HloModuleProto {
        name: String::from("overlap_test"),
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 8,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    shape: Some(mat_shape.clone()),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("p1"),
                    opcode: String::from("parameter"),
                    shape: Some(mat_shape.clone()),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("cs"),
                    opcode: String::from("copy-start"),
                    shape: Some(mat_shape.clone()),
                    operand_ids: vec![1],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 4,
                    name: String::from("cd"),
                    opcode: String::from("copy-done"),
                    shape: Some(mat_shape.clone()),
                    operand_ids: vec![3],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 5,
                    name: String::from("ars"),
                    opcode: String::from("all-reduce-start"),
                    shape: Some(mat_shape.clone()),
                    operand_ids: vec![2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 6,
                    name: String::from("ard"),
                    opcode: String::from("all-reduce-done"),
                    shape: Some(mat_shape.clone()),
                    operand_ids: vec![5],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 7,
                    name: String::from("mxu_dot"),
                    opcode: String::from("dot"),
                    shape: Some(mat_shape.clone()),
                    operand_ids: vec![1, 2],
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 8,
                    name: String::from("combine"),
                    opcode: String::from("add"),
                    shape: Some(mat_shape),
                    operand_ids: vec![4, 6, 7],
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let lhs_rep = LatencyHidingSchedulerPass.run(&mut hlo_mod);
    assert!(lhs_rep.overlapped_mxu_contractions >= 1);
    assert!(lhs_rep.hidden_vmem_dma_bytes > 0);
    assert!(lhs_rep.hidden_collective_bytes > 0);

    // SwingModuloPipeliner multi-tile MXU0..3 + DMA + AllReduce overlap
    let pipeliner = SwingModuloPipeliner::new(TpuGeneration::V7x);
    assert!(
        pipeliner
            .pipeline_multi_tile_mxu_dma_loop("empty", 0, false)
            .is_err()
    );
    let piped = pipeliner.pipeline_multi_tile_mxu_dma_loop("gemm_4tile", 4, true)?;
    assert_eq!(piped.overlapped_dma_ops, 4);
    assert_eq!(piped.overlapped_collective_ops, 1);
    assert_eq!(piped.active_mxu_units, 4);
    Ok(())
}

/// Verifies Phase 6.1 `PrecisionConfig` lowering and execution across `ast`, `parser`,
/// `hlo_parser`, `hlo_bridge`, `lexer`, `TpuCoreVmState`, and `SimulatedTpuHal`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_phase6_precision_config_frontends_vm_and_eval_end_to_end() -> LibTpuResult<()> {
    use crate::compiler::ast::{MlirAttribute, PrecisionLevel};
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode, hlo_parser};
    use crate::hal::{SimulatedTpuHal, TpuCoreVmState};
    use crate::proto::{DotDimensionNumbers, PrecisionConfig, ProtoSchemaMessage as _};
    use crate::types::{ElementType, PrecisionMode};

    assert_eq!(
        PrecisionLevel::from_ident("default"),
        Some(PrecisionLevel::Default)
    );
    assert_eq!(
        PrecisionLevel::from_ident("HIGH"),
        Some(PrecisionLevel::High)
    );
    assert_eq!(
        PrecisionLevel::from_ident("Highest"),
        Some(PrecisionLevel::Highest)
    );
    assert_eq!(PrecisionLevel::from_ident("unknown"), None);
    assert_eq!(PrecisionLevel::Default.to_xla_proto_i32(), 0);
    assert_eq!(PrecisionLevel::High.to_xla_proto_i32(), 1);
    assert_eq!(PrecisionLevel::Highest.to_xla_proto_i32(), 2);
    assert_eq!(
        PrecisionLevel::to_precision_mode(&[], ElementType::F64),
        PrecisionMode::ExactF64
    );
    assert_eq!(
        PrecisionLevel::to_precision_mode(&[PrecisionLevel::Default], ElementType::F32),
        PrecisionMode::DefaultBf16
    );
    assert_eq!(
        PrecisionLevel::to_precision_mode(&[PrecisionLevel::High], ElementType::F32),
        PrecisionMode::HighBf16ThreePass
    );
    assert_eq!(
        PrecisionLevel::to_precision_mode(
            &[PrecisionLevel::High, PrecisionLevel::Highest],
            ElementType::F32
        ),
        PrecisionMode::HighestF32
    );
    assert_eq!(
        MlirAttribute::Bool(true).as_precision_levels(),
        Vec::<PrecisionLevel>::new()
    );
    assert_eq!(
        MlirAttribute::String(String::from("HIGH, DEFAULT")).as_precision_levels(),
        vec![PrecisionLevel::High, PrecisionLevel::Default]
    );

    // 1. MLIR `#stablehlo.precision<...>`, `#mhlo.precision<...>`, `#vhlo.precision_v1<...>`, F32, BF16, and F64
    let mlir_src = br#"module @prec_modes {
  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>, %abf: tensor<2x2xbf16>, %bbf: tensor<2x2xbf16>, %ad: tensor<2x2xf64>, %bd: tensor<2x2xf64>) -> (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xbf16>, tensor<2x2xf64>) {
    %0 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#vhlo.precision_v1<DEFAULT>, #vhlo.precision_v1<DEFAULT>]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo.precision<HIGH>, #stablehlo.precision<HIGH>]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %2 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#mhlo.precision<HIGHEST>, #mhlo.precision<HIGHEST>]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %3 = "stablehlo.dot_general"(%abf, %bbf) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x2xbf16>, tensor<2x2xbf16>) -> tensor<2x2xbf16>
    %4 = "stablehlo.dot_general"(%ad, %bd) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    return %0, %1, %2, %3, %4 : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xbf16>, tensor<2x2xf64>
  }
}"#;
    let prog = CompiledProgram::compile("mlir", mlir_src, b"")?;
    let modes: Vec<PrecisionMode> = prog
        .instruction_bundles
        .iter()
        .filter(|b| b.opcode == TpuOpCode::DotGeneralF32)
        .map(|b| b.attrs.precision_mode)
        .collect();
    assert_eq!(
        modes,
        vec![
            PrecisionMode::DefaultBf16,
            PrecisionMode::HighBf16ThreePass,
            PrecisionMode::HighestF32,
            PrecisionMode::DefaultBf16,
            PrecisionMode::ExactF64,
        ]
    );
    // Verify TpuExecutableProto round-trip preserves PrecisionMode on root contraction
    let single_hi = CompiledProgram::compile(
        "mlir",
        br#"module @hi_mod {
  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = "stablehlo.dot_general"(%a, %b) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo.precision<HIGH>, #stablehlo.precision<HIGH>]} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    return %0 : tensor<2x2xf32>
  }
}"#,
        b"",
    )?;
    let tpu_exec_bytes = single_hi.to_tpu_executable_proto().encode_proto();
    let roundtrip_prog = CompiledProgram::deserialize(&tpu_exec_bytes)?;
    assert!(
        roundtrip_prog
            .instruction_bundles
            .iter()
            .any(|b| b.opcode == TpuOpCode::DotGeneralF32
                && b.attrs.precision_mode == PrecisionMode::HighBf16ThreePass)
    );

    // Execute through TpuCoreVmState (hitting both F32 typed fast path, epilogue path, and Bf16 path) & SimulatedTpuHal
    let a_bytes = ElementType::F32.pack_from_f64_slice(&[
        1.123_456_7,
        -0.765_432_1,
        0.333_333_3,
        1.987_654_3,
    ]);
    let b_bytes = ElementType::F32.pack_from_f64_slice(&[
        0.543_210_9,
        1.234_567_8,
        -0.876_543_2,
        0.456_789_1,
    ]);
    let abf_bytes = ElementType::Bf16.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let f64_bytes = ElementType::F64.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
    let mut vm = TpuCoreVmState::new();
    let vm_outs = vm.execute_compiled_program(
        &prog,
        vec![
            a_bytes.clone(),
            b_bytes.clone(),
            abf_bytes.clone(),
            abf_bytes.clone(),
            f64_bytes.clone(),
            f64_bytes,
        ],
        5,
    );
    assert_eq!(vm_outs.len(), 5);

    // Exercise vm.rs transposed DotGeneralF32 path (`lhs_contracting_dimensions = [0]`) for both F32 and BF16
    let mlir_tr = br"module @tr_dot {
  func.func @main(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>, %abf: tensor<2x2xbf16>, %bbf: tensor<2x2xbf16>) -> (tensor<2x2xf32>, tensor<2x2xbf16>) {
    %0 = stablehlo.dot_general %a, %b, #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>, precision = [HIGH, HIGH] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %1 = stablehlo.dot_general %abf, %bbf, #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]> : (tensor<2x2xbf16>, tensor<2x2xbf16>) -> tensor<2x2xbf16>
    return %0, %1 : tensor<2x2xf32>, tensor<2x2xbf16>
  }
}";
    let tr_prog = CompiledProgram::compile("mlir", mlir_tr, b"")?;
    let tr_outs = vm.execute_compiled_program(
        &tr_prog,
        vec![
            a_bytes.clone(),
            b_bytes,
            abf_bytes.clone(),
            abf_bytes.clone(),
        ],
        2,
    );
    assert_eq!(tr_outs.len(), 2);

    // Exercise SimulatedTpuHal unannotated DotGeneralF32 fallback (ExactF64 + Bf16 + F32)
    for (et, pm, raw) in [
        (
            ElementType::F32,
            PrecisionMode::ExactF64,
            a_bytes.as_slice(),
        ),
        (
            ElementType::F32,
            PrecisionMode::DefaultBf16,
            a_bytes.as_slice(),
        ),
        (
            ElementType::Bf16,
            PrecisionMode::DefaultBf16,
            abf_bytes.as_slice(),
        ),
    ] {
        let fb_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                precision_mode: pm,
                ..InstructionAttrs::default()
            },
        };
        let sim_out = SimulatedTpuHal::eval_bundle_with_attrs(&fb_bundle, et, &[raw, raw]);
        assert!(sim_out.len() >= 8);
    }

    // 2. Textual XLA HLO + subcomputation + hlo_ast_to_proto round-trip + HloModuleProto DEFAULT/HIGH/HIGHEST
    let hlo_txt = r"HloModule prec_hlo
%sub (x: f32[2,2], y: f32[2,2]) -> f32[2,2] {
  %x = f32[2,2] parameter(0)
  %y = f32[2,2] parameter(1)
  ROOT %sd = f32[2,2] dot(%x, %y), lhs_contracting_dims={1}, rhs_contracting_dims={0}, precision_config={HIGH,HIGH}
}
ENTRY %main (a: f32[2,2], b: f32[2,2]) -> f32[2,2] {
  %a = f32[2,2] parameter(0)
  %b = f32[2,2] parameter(1)
  %c = f32[2,2] call(%a, %b), to_apply=%sub
  ROOT %d = f32[2,2] dot(%c, %b), lhs_contracting_dims={1}, rhs_contracting_dims={0}, precision_config={HIGHEST,HIGHEST}
}";
    let hlo_ast = hlo_parser::parse_unified_ast_module(hlo_txt)?;
    let hlo_proto = hlo_parser::hlo_ast_to_proto(&hlo_ast);
    let back_ast = hlo_parser::hlo_proto_to_ast(&hlo_proto);
    let lowered = hlo_parser::lower_ast_module_to_parsed_hlo(&back_ast)?;
    assert!(
        lowered
            .bundles
            .iter()
            .any(|b| b.attrs.precision_mode == PrecisionMode::HighestF32)
    );
    assert!(
        lowered
            .bundles
            .iter()
            .flat_map(|b| b.attrs.sub_computations.iter().flatten())
            .any(|sb| sb.attrs.precision_mode == PrecisionMode::HighBf16ThreePass)
    );

    // Explicit HloModuleProto DEFAULT precision_config branch (`operand_precision = [0, 0]`)
    let s22 = ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: vec![2, 2],
        is_dynamic_dimension: vec![false, false],
        ..ShapeProto::default()
    };
    let def_proto = HloModuleProto {
        name: String::from("def_prec"),
        entry_computation_id: 1,
        computations: vec![HloComputationProto {
            id: 1,
            name: String::from("main"),
            root_id: 3,
            instructions: vec![
                HloInstructionProto {
                    id: 1,
                    name: String::from("p0"),
                    opcode: String::from("parameter"),
                    shape: Some(s22.clone()),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 2,
                    name: String::from("p1"),
                    opcode: String::from("parameter"),
                    parameter_number: 1,
                    shape: Some(s22.clone()),
                    ..HloInstructionProto::default()
                },
                HloInstructionProto {
                    id: 3,
                    name: String::from("d"),
                    opcode: String::from("dot"),
                    shape: Some(s22),
                    operand_ids: vec![1, 2],
                    dot_dimension_numbers: Some(DotDimensionNumbers {
                        lhs_contracting_dimensions: vec![1],
                        rhs_contracting_dimensions: vec![0],
                        ..DotDimensionNumbers::default()
                    }),
                    precision_config: Some(PrecisionConfig {
                        operand_precision: vec![0, 0],
                        algorithm: 0,
                    }),
                    ..HloInstructionProto::default()
                },
            ],
            ..HloComputationProto::default()
        }],
        ..HloModuleProto::default()
    };
    let def_prog = CompiledProgram::compile("hlo", &def_proto.encode_proto(), b"")?;
    assert!(
        def_prog
            .instruction_bundles
            .iter()
            .any(|b| b.opcode == TpuOpCode::DotGeneralF32
                && b.attrs.precision_mode == PrecisionMode::DefaultBf16)
    );
    let _ = CompiledProgram::lower_from_hlo_proto(&hlo_proto)?;
    let _ = CompiledProgram::lower_from_hlo_proto(&def_proto)?;

    // 3. CompiledProgram::parse_instruction_attrs precision_config branches
    let lex_hi = CompiledProgram::parse_instruction_attrs(
        "%0 = dot_general %a, %b, precision_config={HIGH,HIGH} -> tensor<2x2xf32>",
        &[],
        ElementType::F32,
    );
    assert_eq!(lex_hi.precision_mode, PrecisionMode::HighBf16ThreePass);
    let lex_highest = CompiledProgram::parse_instruction_attrs(
        "%0 = dot_general %a, %b, precision = [HIGHEST, HIGHEST] -> tensor<2x2xf32>",
        &[],
        ElementType::F32,
    );
    assert_eq!(lex_highest.precision_mode, PrecisionMode::HighestF32);
    let lex_f64 = CompiledProgram::parse_instruction_attrs(
        "%0 = dot_general %a, %b -> tensor<2x2xf64>",
        &[],
        ElementType::F64,
    );
    assert_eq!(lex_f64.precision_mode, PrecisionMode::ExactF64);

    Ok(())
}
