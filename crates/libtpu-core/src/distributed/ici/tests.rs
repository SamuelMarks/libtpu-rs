//! Unit tests for 2D/3D twisted-torus ICI routing, link health, and OCS pod error paths.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[test]
#[allow(clippy::too_many_lines)]
fn test_neighbor_along_port_wraps_subslice_and_health_edge_cases() -> LibTpuResult<()> {
    let mut router_3d =
        DeadlockFreeIciRouter::new(TpuGeneration::V7x, ChipCoordinates::new(4, 4, 4));
    // +X wrap at x = 3 and -X interior at x = 2
    assert_eq!(
        router_3d.neighbor_along_port(ChipCoordinates::new(3, 1, 1), IciPortId(0)),
        Some((ChipCoordinates::new(0, 1, 1), true))
    );
    assert_eq!(
        router_3d.neighbor_along_port(ChipCoordinates::new(2, 1, 1), IciPortId(1)),
        Some((ChipCoordinates::new(1, 1, 1), false))
    );
    // +Y wrap at y = 3 and -Y interior at y = 2
    assert_eq!(
        router_3d.neighbor_along_port(ChipCoordinates::new(1, 3, 1), IciPortId(2)),
        Some((ChipCoordinates::new(1, 0, 1), true))
    );
    assert_eq!(
        router_3d.neighbor_along_port(ChipCoordinates::new(1, 2, 1), IciPortId(3)),
        Some((ChipCoordinates::new(1, 1, 1), false))
    );
    // +Z twisted wrap at z = 3 and -Z interior at z = 2
    let z_wrap = router_3d.neighbor_along_port(ChipCoordinates::new(1, 1, 3), IciPortId(4));
    assert!(z_wrap.is_some_and(|(_, is_wrap)| is_wrap));
    assert_eq!(
        router_3d.neighbor_along_port(ChipCoordinates::new(1, 1, 2), IciPortId(5)),
        Some((ChipCoordinates::new(1, 1, 1), false))
    );

    // Subslice neighbor lookup covering `|sub| (sub.origin, sub.bounds)`
    router_3d.set_subslice_window(SubsliceWindow::new(
        ChipCoordinates::new(1, 1, 1),
        ChipCoordinates::new(2, 2, 2),
    ))?;
    assert_eq!(
        router_3d.neighbor_along_port(ChipCoordinates::new(1, 1, 1), IciPortId(0)),
        Some((ChipCoordinates::new(2, 1, 1), false))
    );

    // 2-chip router where port 0 loses lock (non-fatal flags) twice:
    // covers `!contains(required_lock)`, duplicate `faulted_links.insert == false`,
    // and `outgoing_healthy_edges.is_empty() && first_fatal.is_none()`.
    let mut two_chip = DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(2, 1, 1));
    let unlocked_sample = IciPortHealthTelemetry {
        port_id: IciPortId(0),
        health_flags: IciLinkHealthFlags::empty(),
        fec_symbol_errors: 0,
        credit_stall_cycles: 0,
    };
    let newly = two_chip.ingest_port_health_telemetry(
        ChipCoordinates::new(0, 0, 0),
        &[unlocked_sample, unlocked_sample],
    )?;
    assert_eq!(newly, 1);

    // Single-chip router (`active_peers.len() == 1`)
    let mut single_chip =
        DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(1, 1, 1));
    assert_eq!(
        single_chip.ingest_port_health_telemetry(ChipCoordinates::new(0, 0, 0), &[])?,
        0
    );

    // Optical RDMA collective program error on out-of-range rank + single-rank (`n == 1`) fallback
    assert!(
        IciCollectiveEngine::emit_optical_rdma_collective_program(
            &single_chip,
            IciHardwareCollectiveKind::AllGather,
            CollectiveReductionOp::Sum,
            0,
            &[],
            SyncFlagId(1),
        )
        .is_err()
    );
    let single_prog = IciCollectiveEngine::emit_optical_rdma_collective_program(
        &single_chip,
        IciHardwareCollectiveKind::ReduceScatter,
        CollectiveReductionOp::Sum,
        0,
        &[ChipCoordinates::new(0, 0, 0)],
        SyncFlagId(1),
    )?;
    assert_eq!(single_prog.bundles.len(), 1);

    // Exercise `build_hardware_ring_schedule` across 4-chip mesh (`AllReduce` 3+3, `ReduceScatter`,
    // `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`), single-rank, and all fault branches
    let router_4 = DeadlockFreeIciRouter::new(TpuGeneration::V5e, ChipCoordinates::new(2, 2, 1));
    let coords_4 = [
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(1, 0, 0),
        ChipCoordinates::new(1, 1, 0),
        ChipCoordinates::new(0, 1, 0),
    ];
    let iovas_4 = [0x1000_0000_u64, 0x2000_0000, 0x3000_0000, 0x4000_0000];
    for kind in [
        IciHardwareCollectiveKind::AllReduce,
        IciHardwareCollectiveKind::ReduceScatter,
        IciHardwareCollectiveKind::AllGather,
        IciHardwareCollectiveKind::AllToAll,
        IciHardwareCollectiveKind::CollectivePermute,
        IciHardwareCollectiveKind::RaggedAllToAll,
    ] {
        let sched = IciCollectiveEngine::build_hardware_ring_schedule(
            &router_4,
            kind,
            CollectiveReductionOp::Sum,
            IciRingEpochId(1),
            0,
            &coords_4,
            &iovas_4,
            65_536,
            SyncFlagId(4),
            0,
            false,
        )?;
        if kind == IciHardwareCollectiveKind::AllReduce {
            assert_eq!(sched.reduce_scatter_steps, 3);
            assert_eq!(sched.all_gather_steps, 3);
            assert_eq!(sched.chunk_descriptors.len(), 6);
        }
    }
    let single_sched = IciCollectiveEngine::build_hardware_ring_schedule(
        &single_chip,
        IciHardwareCollectiveKind::AllReduce,
        CollectiveReductionOp::Max,
        IciRingEpochId(2),
        0,
        &[ChipCoordinates::new(0, 0, 0)],
        &[0x1000_0000],
        1024,
        SyncFlagId(1),
        0,
        false,
    )?;
    assert_eq!(single_sched.chunk_descriptors.len(), 1);
    assert!(matches!(
        IciCollectiveEngine::build_hardware_ring_schedule(
            &router_4,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(3),
            9,
            &coords_4,
            &iovas_4,
            4096,
            SyncFlagId(1),
            0,
            false,
        ),
        Err(LibTpuError::IciHardwareRingCollectiveError(_))
    ));
    assert!(matches!(
        IciCollectiveEngine::build_hardware_ring_schedule(
            &router_4,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(3),
            0,
            &[],
            &[],
            4096,
            SyncFlagId(1),
            0,
            false,
        ),
        Err(LibTpuError::IciHardwareRingCollectiveError(_))
    ));
    assert!(matches!(
        IciCollectiveEngine::build_hardware_ring_schedule(
            &router_4,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(3),
            0,
            &coords_4,
            &[0x1000],
            4096,
            SyncFlagId(1),
            0,
            false,
        ),
        Err(LibTpuError::IciHardwareRingCollectiveError(_))
    ));
    assert!(matches!(
        IciCollectiveEngine::build_hardware_ring_schedule(
            &router_4,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Min,
            IciRingEpochId(4),
            0,
            &coords_4,
            &iovas_4,
            4096,
            SyncFlagId(1),
            0xDEAD,
            false,
        ),
        Err(LibTpuError::IciHardwareRingCollectiveError(_))
    ));
    assert!(matches!(
        IciCollectiveEngine::build_hardware_ring_schedule(
            &router_4,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Product,
            IciRingEpochId(5),
            0,
            &coords_4,
            &iovas_4,
            4096,
            SyncFlagId(1),
            0,
            true,
        ),
        Err(LibTpuError::IciHardwareRingCollectiveError(_))
    ));

    // Exercise `schedule_pipelined_compute_collective_overlap` across all 3 granularities,
    // 4-chip & 8-chip topologies, zero-arg rejection, and chunk timeout rejection
    assert!(matches!(
        IciCollectiveEngine::schedule_pipelined_compute_collective_overlap(
            &router_4,
            crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(10),
            0,
            &coords_4,
            &iovas_4,
            0,
            65_536,
            SyncFlagId(2),
            None,
        ),
        Err(LibTpuError::IciHardwareRingCollectiveError(_))
    ));
    for gran in [
        crate::types::ComputeCollectiveOverlapGranularity::FullTensorBarrier,
        crate::types::ComputeCollectiveOverlapGranularity::TilePanelPipelined,
        crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
    ] {
        let ov = IciCollectiveEngine::schedule_pipelined_compute_collective_overlap(
            &router_4,
            gran,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(20),
            0,
            &coords_4,
            &iovas_4,
            64,
            262_144,
            SyncFlagId(2),
            None,
        )?;
        if gran == crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing {
            assert_eq!(ov.num_pipeline_chunks, 4);
            assert!(ov.hidden_ici_latency_bps.as_u16() >= 8_500);
        }
    }
    let router_8 = DeadlockFreeIciRouter::new(TpuGeneration::V5p, ChipCoordinates::new(2, 2, 2));
    let coords_8 = [
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(1, 0, 0),
        ChipCoordinates::new(1, 1, 0),
        ChipCoordinates::new(0, 1, 0),
        ChipCoordinates::new(0, 1, 1),
        ChipCoordinates::new(1, 1, 1),
        ChipCoordinates::new(1, 0, 1),
        ChipCoordinates::new(0, 0, 1),
    ];
    let iovas_8 = [0x1000_0000_u64; 8];
    let ov8 = IciCollectiveEngine::schedule_pipelined_compute_collective_overlap(
        &router_8,
        crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
        IciHardwareCollectiveKind::ReduceScatter,
        CollectiveReductionOp::Sum,
        IciRingEpochId(30),
        0,
        &coords_8,
        &iovas_8,
        128,
        524_288,
        SyncFlagId(2),
        None,
    )?;
    assert_eq!(ov8.num_pipeline_chunks, 8);
    let ov_single = IciCollectiveEngine::schedule_pipelined_compute_collective_overlap(
        &single_chip,
        crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
        IciHardwareCollectiveKind::AllGather,
        CollectiveReductionOp::Sum,
        IciRingEpochId(31),
        0,
        &[ChipCoordinates::new(0, 0, 0)],
        &[0x1000_0000],
        8,
        4096,
        SyncFlagId(2),
        None,
    )?;
    assert_eq!(ov_single.num_pipeline_chunks, 2);
    assert!(matches!(
        IciCollectiveEngine::schedule_pipelined_compute_collective_overlap(
            &router_4,
            crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(40),
            0,
            &coords_4,
            &iovas_4,
            64,
            65_536,
            SyncFlagId(2),
            Some(2),
        ),
        Err(LibTpuError::IciHardwareRingCollectiveError(_))
    ));
    assert!(
        IciCollectiveEngine::schedule_pipelined_compute_collective_overlap(
            &router_4,
            crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(41),
            0,
            &coords_4,
            &iovas_4,
            64,
            0,
            SyncFlagId(2),
            None,
        )
        .is_err()
    );
    assert!(
        IciCollectiveEngine::schedule_pipelined_compute_collective_overlap(
            &router_4,
            crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(42),
            0,
            &[],
            &[],
            64,
            65_536,
            SyncFlagId(2),
            None,
        )
        .is_err()
    );

    // Exercise subslice boundary & faulted-chip guards in `build_chip_ici_config`
    let mut sub_router =
        DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 3, 1));
    sub_router.set_subslice_window(SubsliceWindow::new(
        ChipCoordinates::new(0, 0, 0),
        ChipCoordinates::new(1, 3, 1),
    ))?;
    let (_, sub_words) =
        sub_router.encode_hardware_switch_csr_table(ChipCoordinates::new(0, 0, 0))?;
    assert_ne!(sub_words.len(), 0);
    assert!(
        sub_router
            .encode_hardware_switch_csr_table(ChipCoordinates::new(1, 0, 0))
            .is_err()
    );
    assert!(
        sub_router
            .build_chip_ici_config(
                ChipCoordinates::new(0, 0, 0),
                &[ChipCoordinates::new(1, 0, 0)],
            )
            .is_err()
    );
    let mut fault_router =
        DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
    fault_router
        .faulted_chips
        .insert(ChipCoordinates::new(1, 1, 0));
    assert!(
        fault_router
            .encode_hardware_switch_csr_table(ChipCoordinates::new(1, 1, 0))
            .is_err()
    );
    assert!(
        fault_router
            .build_chip_ici_config(
                ChipCoordinates::new(0, 0, 0),
                &[ChipCoordinates::new(1, 1, 0)],
            )
            .is_err()
    );

    // Phase 4 §7.2: 16/64/256/4096-chip multi-host OCS 4-VC routing, wrap-link BFS rerouting, and severed `OpticalOcsTopologyReconfigError`
    let (b64, pod_64_list) = MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
        SliceId(0),
        TpuGeneration::V4,
        PodHostCount::new(16)?,
        4,
    )?;
    assert_eq!(b64, ChipCoordinates::new(4, 4, 4));
    assert_eq!(pod_64_list.len(), 64);

    let (b256_2d, pod_256_list) = MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
        SliceId(1),
        TpuGeneration::V6e,
        PodHostCount::new(64)?,
        4,
    )?;
    assert_eq!(b256_2d, ChipCoordinates::new(16, 16, 1));
    assert_eq!(pod_256_list.len(), 256);

    let mut ocs_router = DeadlockFreeIciRouter::new(TpuGeneration::V4, b64);
    let mut ocs_port = SimulatedOpticalOcsPodPort::new(TpuGeneration::V4);
    let c_src = pod_64_list
        .first()
        .copied()
        .unwrap_or(MultiSlicePodCoordinate::new(
            SliceId(0),
            crate::types::HostId(0),
            ChipCoordinates::new(0, 0, 0),
        ));
    let c_zwrap = MultiSlicePodCoordinate::new(
        SliceId(0),
        crate::types::HostId(15),
        ChipCoordinates::new(0, 0, 3),
    );
    // Nominal Z-wrap across 4x4x4 twisted torus promotes VC0 -> VC2
    let nom_route = ocs_router.compute_four_vc_ocs_pod_route(
        SliceId(0),
        PodHostCount::new(16)?,
        OcsCircuitSwitchId(2),
        &mut ocs_port,
        c_zwrap,
        c_src,
        false,
    )?;
    assert!(nom_route.iter().any(|(_, vc)| vc.as_u8() == 2));
    let tx_bytes = ocs_port.transmit_vc_credit_rdma_stripe(
        c_zwrap,
        c_src,
        VirtualChannelId(2),
        &[0x55_u8; 128],
    )?;
    assert_eq!(tx_bytes, 128);
    assert!(
        ocs_port
            .transmit_vc_credit_rdma_stripe(c_zwrap, c_src, VirtualChannelId(7), &[1])
            .is_err()
    );

    // Inject single optical PCS link fault WITH ready mask set on `+X` port (`port 0`) ->
    // exercises `!pcs.contains(req_pcs) == false` && `pcs.has_fault() == true`, rerouting on `VC3`
    ocs_port.inject_pcs_override(
        c_src.torus_xyz,
        IciPortId(0),
        crate::hal::OpticalPcsLockFlags::required_ready_mask()
            | crate::hal::OpticalPcsLockFlags::LINK_FAULT,
    );
    let c_x1 = MultiSlicePodCoordinate::new(
        SliceId(0),
        crate::types::HostId(0),
        ChipCoordinates::new(1, 0, 0),
    );
    let bypass_route = ocs_router.compute_four_vc_ocs_pod_route(
        SliceId(0),
        PodHostCount::new(16)?,
        OcsCircuitSwitchId(2),
        &mut ocs_port,
        c_src,
        c_x1,
        false,
    )?;
    assert_eq!(ocs_port.ocs_reconfigurations.len(), 1);
    assert!(bypass_route.iter().all(|(_, vc)| vc.as_u8() == 3));

    // Sever all 6 outgoing links from `c_src`: `!allow_dcn_failover` -> `OpticalOcsTopologyReconfigError`,
    // `allow_dcn_failover` -> `IciRoutingError`
    for p_u8 in 0..6_u8 {
        ocs_port.inject_pcs_override(
            c_src.torus_xyz,
            IciPortId(p_u8),
            crate::hal::OpticalPcsLockFlags::LINK_FAULT,
        );
    }
    assert!(matches!(
        ocs_router.compute_four_vc_ocs_pod_route(
            SliceId(0),
            PodHostCount::new(16)?,
            OcsCircuitSwitchId(2),
            &mut ocs_port,
            c_src,
            c_x1,
            false,
        ),
        Err(LibTpuError::OpticalOcsTopologyReconfigError(_))
    ));
    assert!(matches!(
        ocs_router.compute_four_vc_ocs_pod_route(
            SliceId(0),
            PodHostCount::new(16)?,
            OcsCircuitSwitchId(2),
            &mut ocs_port,
            c_src,
            c_x1,
            true,
        ),
        Err(LibTpuError::IciRoutingError { .. })
    ));

    // Bidirectional 3D twisted-torus ring + Rabenseifner recursive-halving/doubling across
    // 16, 64, 256, and 1024-chip multi-host optical OCS pod topologies (`AllReduce`,
    // `ReduceScatter`, `AllGather`, `AllToAll`) + validation & bypass branches
    for (tpu_gen, host_cnt) in [
        (TpuGeneration::V4, 4_u32),    // 16 chips (`v4-16`)
        (TpuGeneration::V4, 16_u32),   // 64 chips (`v4-64`)
        (TpuGeneration::V6e, 64_u32),  // 256 chips (`v6e-256`)
        (TpuGeneration::V5p, 256_u32), // 1024 chips (`v5p-1024`)
    ] {
        let ph = PodHostCount::new(host_cnt)?;
        let (bounds, coords) = MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
            SliceId(0),
            tpu_gen,
            ph,
            4,
        )?;
        assert_eq!(coords.len(), (host_cnt as usize) * 4);
        let mut r_pod = DeadlockFreeIciRouter::new(tpu_gen, bounds);
        let mut p_pod = SimulatedOpticalOcsPodPort::new(tpu_gen);
        for sched_kind in [
            OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
            OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
        ] {
            for coll_kind in [
                IciHardwareCollectiveKind::AllReduce,
                IciHardwareCollectiveKind::ReduceScatter,
                IciHardwareCollectiveKind::AllGather,
                IciHardwareCollectiveKind::AllToAll,
            ] {
                let plan = r_pod.plan_ocs_pod_collective_schedule(
                    SliceId(0),
                    ph,
                    OcsCircuitSwitchId(1),
                    &mut p_pod,
                    sched_kind,
                    coll_kind,
                    &coords,
                    16_777_216,
                    false,
                )?;
                assert_eq!(plan.num_chips, coords.len());
                assert!(plan.num_phase_steps >= 1);
                assert!(!plan.rank0_phase_steps.is_empty(), "expected phase steps");
            }
        }
    }
    // Bypass on single degraded link + validation rejections (<2 chips, 0 bytes, non-pow2 Rabenseifner)
    let mut r16 = DeadlockFreeIciRouter::new(TpuGeneration::V4, b64);
    let mut p16 = SimulatedOpticalOcsPodPort::new(TpuGeneration::V4);
    p16.inject_pcs_override(
        ChipCoordinates::new(0, 0, 0),
        IciPortId(0),
        crate::hal::OpticalPcsLockFlags::LINK_FAULT,
    );
    for sk in [
        OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
        OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
    ] {
        let bp_plan = r16.plan_ocs_pod_collective_schedule(
            SliceId(0),
            PodHostCount::new(16)?,
            OcsCircuitSwitchId(3),
            &mut p16,
            sk,
            IciHardwareCollectiveKind::AllReduce,
            &pod_64_list,
            1_048_576,
            false,
        )?;
        assert!(bp_plan.ocs_bypass_reconfigurations >= 1);
    }
    assert!(
        r16.plan_ocs_pod_collective_schedule(
            SliceId(0),
            PodHostCount::new(1)?,
            OcsCircuitSwitchId(3),
            &mut p16,
            OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
            IciHardwareCollectiveKind::AllReduce,
            pod_64_list.get(..1).unwrap_or(&[]),
            1024,
            false,
        )
        .is_err()
    );
    assert!(
        r16.plan_ocs_pod_collective_schedule(
            SliceId(0),
            PodHostCount::new(16)?,
            OcsCircuitSwitchId(3),
            &mut p16,
            OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
            IciHardwareCollectiveKind::AllReduce,
            &pod_64_list,
            0,
            false,
        )
        .is_err()
    );
    assert!(
        r16.plan_ocs_pod_collective_schedule(
            SliceId(0),
            PodHostCount::new(3)?,
            OcsCircuitSwitchId(3),
            &mut p16,
            OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
            IciHardwareCollectiveKind::AllReduce,
            pod_64_list.get(..12).unwrap_or(&[]),
            1024,
            false,
        )
        .is_err()
    );

    // Cover `fwd_has_bypass == false && rev_has_bypass == true` (L2940) via 0-hop forward & faulted reverse.
    if let (Some(&first_coord), Some(&second_coord)) = (pod_64_list.first(), pod_64_list.get(1)) {
        let rev_bypass_plan = r16.plan_ocs_pod_collective_schedule(
            SliceId(0),
            PodHostCount::new(16)?,
            OcsCircuitSwitchId(3),
            &mut p16,
            OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
            IciHardwareCollectiveKind::AllReduce,
            &[first_coord, first_coord, second_coord],
            1024,
            false,
        )?;
        assert!(rev_bypass_plan.ocs_bypass_reconfigurations >= 1);

        // Cover `rev_hops` routing error after `fwd_hops` succeeds (L2937).
        let oob_coord = MultiSlicePodCoordinate::new(
            SliceId(0),
            crate::types::HostId(0),
            ChipCoordinates::new(99, 99, 99),
        );
        assert!(
            r16.plan_ocs_pod_collective_schedule(
                SliceId(0),
                PodHostCount::new(16)?,
                OcsCircuitSwitchId(3),
                &mut p16,
                OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
                IciHardwareCollectiveKind::AllReduce,
                &[first_coord, second_coord, oob_coord],
                1024,
                false,
            )
            .is_err()
        );
    }

    // Cover `emit_optical_rdma_collective_program` error propagation inside `build_hardware_ring_schedule` (L2156).
    let small_router = DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(2, 2, 1));
    assert!(
        IciCollectiveEngine::build_hardware_ring_schedule(
            &small_router,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            IciRingEpochId(77),
            0,
            &[ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(9, 9, 9)],
            &[0x1000, 0x2000],
            4096,
            SyncFlagId(1),
            0,
            false,
        )
        .is_err()
    );
    Ok(())
}

/// Fault-injecting [`OpticalOcsPodTransportPort`] exercising `reconfigure_ocs_wrap_bypass` and `transmit_vc_credit_rdma_stripe` error propagation paths across all
///
/// collective schedules.
#[derive(Debug)]
struct FaultInjectingOcsPodPort {
    /// Whether `reconfigure_ocs_wrap_bypass` should return an error.
    fail_reconfigure: bool,
    /// 1-based call index on which `transmit_vc_credit_rdma_stripe` returns an error.
    fail_tx_on_call: Option<usize>,
    /// Number of `transmit_vc_credit_rdma_stripe` calls observed so far.
    tx_calls: usize,
}

impl OpticalOcsPodTransportPort for FaultInjectingOcsPodPort {
    fn query_ocs_wrap_link_pcs_status(
        &self,
        _ocs_switch: OcsCircuitSwitchId,
        _wrap_src: MultiSlicePodCoordinate,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags> {
        if self.fail_reconfigure && port_id.0 == 0 {
            Ok(crate::hal::OpticalPcsLockFlags::LINK_FAULT)
        } else {
            Ok(crate::hal::OpticalPcsLockFlags::required_ready_mask())
        }
    }

    fn reconfigure_ocs_wrap_bypass(
        &mut self,
        _ocs_switch: OcsCircuitSwitchId,
        _degraded_src: ChipCoordinates,
        _degraded_dst: ChipCoordinates,
        _virtual_channel: VirtualChannelId,
    ) -> LibTpuResult<usize> {
        Err(LibTpuError::InvalidArgument {
            parameter: "ocs_switch",
            reason: String::from("injected OCS wrap bypass reconfiguration error"),
        })
    }

    fn transmit_vc_credit_rdma_stripe(
        &mut self,
        _src: MultiSlicePodCoordinate,
        _dst: MultiSlicePodCoordinate,
        _vc: VirtualChannelId,
        payload: &[u8],
    ) -> LibTpuResult<usize> {
        self.tx_calls = self.tx_calls.saturating_add(1);
        if self.fail_tx_on_call == Some(self.tx_calls) {
            return Err(LibTpuError::InvalidArgument {
                parameter: "vc",
                reason: String::from("injected VC RDMA stripe transmit failure"),
            });
        }
        Ok(payload.len())
    }
}

/// Verifies `reconfigure_ocs_wrap_bypass` and `transmit_vc_credit_rdma_stripe` error propagation in [`DeadlockFreeIciRouter::compute_four_vc_ocs_pod_route`] and
///
/// [`DeadlockFreeIciRouter::plan_ocs_pod_collective_schedule`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if baseline pod coordinate discovery fails.
#[test]
#[allow(clippy::too_many_lines)]
fn test_ocs_pod_port_reconfigure_and_rdma_stripe_error_propagation() -> LibTpuResult<()> {
    let ph = PodHostCount::new(4)?;
    let (bounds, coords) = MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
        SliceId(0),
        TpuGeneration::V4,
        ph,
        4,
    )?;
    let (Some(&src_coord), Some(&dst_coord)) = (coords.first(), coords.get(1)) else {
        return Err(LibTpuError::InvalidArgument {
            parameter: "coords",
            reason: String::from("expected >= 2 coordinates"),
        });
    };

    // Cover `reconfigure_ocs_wrap_bypass(...)?` error propagation (L490).
    let mut r_reconf = DeadlockFreeIciRouter::new(TpuGeneration::V4, bounds);
    let mut p_reconf = FaultInjectingOcsPodPort {
        fail_reconfigure: true,
        fail_tx_on_call: None,
        tx_calls: 0,
    };
    assert!(
        r_reconf
            .compute_four_vc_ocs_pod_route(
                SliceId(0),
                ph,
                OcsCircuitSwitchId(1),
                &mut p_reconf,
                src_coord,
                dst_coord,
                false,
            )
            .is_err()
    );

    let mut r_sched = DeadlockFreeIciRouter::new(TpuGeneration::V4, bounds);
    assert!(
        r_sched
            .plan_ocs_pod_collective_schedule(
                SliceId(0),
                ph,
                OcsCircuitSwitchId(1),
                &mut p_reconf,
                OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
                IciHardwareCollectiveKind::AllReduce,
                &[],
                4096,
                false,
            )
            .is_err()
    );

    // Cover 1st and 2nd `transmit_vc_credit_rdma_stripe(...)?` in `BidirectionalTwistedTorusRing` (L2957, L2963).
    for fail_idx in [1_usize, 2_usize] {
        let mut p_tx = FaultInjectingOcsPodPort {
            fail_reconfigure: false,
            fail_tx_on_call: Some(fail_idx),
            tx_calls: 0,
        };
        assert!(
            r_sched
                .plan_ocs_pod_collective_schedule(
                    SliceId(0),
                    ph,
                    OcsCircuitSwitchId(1),
                    &mut p_tx,
                    OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
                    IciHardwareCollectiveKind::AllReduce,
                    &coords,
                    4096,
                    false,
                )
                .is_err()
        );
    }

    // Cover `transmit_vc_credit_rdma_stripe(...)?` in Rabenseifner Phase 1 (`ReduceScatter`, L3021)
    // and Phase 2 (`AllGather`, L3065).
    for coll in [
        IciHardwareCollectiveKind::ReduceScatter,
        IciHardwareCollectiveKind::AllGather,
    ] {
        let mut p_tx = FaultInjectingOcsPodPort {
            fail_reconfigure: false,
            fail_tx_on_call: Some(1),
            tx_calls: 0,
        };
        assert!(
            r_sched
                .plan_ocs_pod_collective_schedule(
                    SliceId(0),
                    ph,
                    OcsCircuitSwitchId(1),
                    &mut p_tx,
                    OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
                    coll,
                    &coords,
                    4096,
                    false,
                )
                .is_err()
        );
    }
    Ok(())
}
