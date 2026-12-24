//! Unit tests for physical BAR0 `GTC`/`ICR` SerDes router bring-up and pod collectives.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[derive(Debug, Default)]
struct MockIciMmio {
    bar0_u32: parking_lot::Mutex<BTreeMap<u64, u32>>,
    bar0_u64: parking_lot::Mutex<BTreeMap<u64, u64>>,
    bar2_u64: parking_lot::Mutex<BTreeMap<u64, u64>>,
    fail_step: Option<usize>,
    cur_step: std::sync::atomic::AtomicUsize,
}

impl MockIciMmio {
    /// Checks whether the current synthetic MMIO step should inject `MmioOutOfBounds`.
    ///
    /// # Arguments
    ///
    /// * `bar` - Target `PCIe` BAR index.
    /// * `off` - Byte offset inside `bar`.
    fn check(&self, bar: u8, off: u64) -> LibTpuResult<()> {
        let s = self
            .cur_step
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.fail_step == Some(s) {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index: bar,
                offset: off,
                size: 8,
            });
        }
        Ok(())
    }
}

impl SiliconMmioTransport for MockIciMmio {
    fn bar_aperture_size(&self, _bar_index: u8) -> Option<crate::types::ByteSize> {
        Some(crate::types::ByteSize(64 * 1024 * 1024))
    }

    fn read_gcsr_u32(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u32> {
        self.check(bar_index, offset.0)?;
        Ok(self.bar0_u32.lock().get(&offset.0).copied().unwrap_or(0))
    }

    fn write_gcsr_u32(&self, bar_index: u8, offset: MmioOffset, value: u32) -> LibTpuResult<()> {
        self.check(bar_index, offset.0)?;
        self.bar0_u32.lock().insert(offset.0, value);
        Ok(())
    }

    fn read_gcsr_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        self.check(bar_index, offset.0)?;
        if bar_index == 0 {
            Ok(self.bar0_u64.lock().get(&offset.0).copied().unwrap_or(0))
        } else {
            Ok(self.bar2_u64.lock().get(&offset.0).copied().unwrap_or(0))
        }
    }

    fn write_gcsr_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.check(bar_index, offset.0)?;
        if bar_index == 0 {
            self.bar0_u64.lock().insert(offset.0, value);
        } else {
            self.bar2_u64.lock().insert(offset.0, value);
        }
        Ok(())
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase8_on_die_router_serdes_bypass_and_neighbor_ports() -> LibTpuResult<()> {
    // 1. Program 3D twisted-torus (`V5p` `4x4x4` so wrap-around & `VC1` dateline hops fire) across
    //    global leader (`chip 0`), local Z-plane leader (`(0,0,1)`), follower (`(1,2,1)`), and faulted chip
    let mut router_3d =
        DeadlockFreeIciRouter::new(TpuGeneration::V5p, ChipCoordinates::new(4, 4, 4));
    router_3d.mark_chip_faulty(ChipCoordinates::new(3, 3, 3));
    let mmio = MockIciMmio::default();

    let b_leader = PhysicalIciRouterHardwareDriver::program_on_die_router(
        &mmio,
        &router_3d,
        0,
        ChipCoordinates::new(0, 0, 0),
    )?;
    assert_eq!(b_leader.gtc_config.is_global_leader, Some(true));
    assert_eq!(b_leader.link_map.ici_connectors.len(), 6);
    assert_eq!(b_leader.programmed_unicast_entries, 63);

    let b_local_leader = PhysicalIciRouterHardwareDriver::program_on_die_router(
        &mmio,
        &router_3d,
        16,
        ChipCoordinates::new(0, 0, 1),
    )?;
    assert_eq!(b_local_leader.gtc_config.is_global_leader, Some(false));
    assert_eq!(
        b_local_leader.gtc_config.link_configs.first().copied(),
        Some(GtcConfiguration::GtcLocalLeader as i32)
    );

    let b_follower = PhysicalIciRouterHardwareDriver::program_on_die_router(
        &mmio,
        &router_3d,
        25,
        ChipCoordinates::new(1, 2, 1),
    )?;
    assert_eq!(
        b_follower.gtc_config.link_configs.first().copied(),
        Some(GtcConfiguration::GtcFollower as i32)
    );

    // Cover `neighbor_for_port` across interior, wrapped boundary (`4x4x4`), and unwrapped boundary (`2x2x1` V6e)
    for p in 0..6_u8 {
        assert!(
            PhysicalIciRouterHardwareDriver::neighbor_for_port(
                &router_3d,
                ChipCoordinates::new(0, 0, 0),
                p,
            )
            .is_some()
        );
        assert!(
            PhysicalIciRouterHardwareDriver::neighbor_for_port(
                &router_3d,
                ChipCoordinates::new(3, 3, 3),
                p,
            )
            .is_some()
        );
        assert!(
            PhysicalIciRouterHardwareDriver::neighbor_for_port(
                &router_3d,
                ChipCoordinates::new(1, 1, 1),
                p,
            )
            .is_some()
        );
    }
    let router_2d = DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
    for p in [1_u8, 3, 4, 5] {
        assert!(
            PhysicalIciRouterHardwareDriver::neighbor_for_port(
                &router_2d,
                ChipCoordinates::new(0, 0, 0),
                p,
            )
            .is_none()
        );
    }
    for p in [0_u8, 2] {
        assert!(
            PhysicalIciRouterHardwareDriver::neighbor_for_port(
                &router_2d,
                ChipCoordinates::new(1, 1, 0),
                p,
            )
            .is_none()
        );
    }
    let router_1x1 = DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(1, 1, 1));
    let _ = PhysicalIciRouterHardwareDriver::program_on_die_router(
        &mmio,
        &router_1x1,
        0,
        ChipCoordinates::new(0, 0, 0),
    )?;

    // 2. Poll SerDes PCS/PMA health: chip ID mismatch, all links down, partial degraded link bypass, all healthy
    mmio.bar0_u32.lock().insert(BAR0_CSR_GLOBAL_CHIP_ID, 99_u32);
    let mut r_poll = router_2d.clone();
    assert!(matches!(
        PhysicalIciRouterHardwareDriver::poll_serdes_and_reprogram_bypass_routes(
            &mmio,
            &mut r_poll,
            0,
            ChipCoordinates::new(0, 0, 0),
        ),
        Err(LibTpuError::PhysicalIciFabricError(_))
    ));

    mmio.bar0_u32.lock().insert(BAR0_CSR_GLOBAL_CHIP_ID, 0_u32);
    assert!(matches!(
        PhysicalIciRouterHardwareDriver::poll_serdes_and_reprogram_bypass_routes(
            &mmio,
            &mut r_poll,
            0,
            ChipCoordinates::new(0, 0, 0),
        ),
        Err(LibTpuError::PhysicalIciFabricError(_))
    ));

    // Healthy via `OpticalPcsLockFlags` on port 0, `IciLinkHealthFlags` on port 2, degraded on ports 1 & 3
    let pcs_ok = (OpticalPcsLockFlags::PCS_ALIGNED
        | OpticalPcsLockFlags::LANE_DESKEWED
        | OpticalPcsLockFlags::CREDIT_READY)
        .bits();
    let health_ok =
        (IciLinkHealthFlags::PCS_ALIGN_LOCKED | IciLinkHealthFlags::LLR_CREDITS_READY).bits();
    mmio.bar0_u64
        .lock()
        .insert(BAR0_CSR_ICI_PORT_HEALTH_BASE, pcs_ok);
    mmio.bar0_u64.lock().insert(
        BAR0_CSR_ICI_PORT_HEALTH_BASE + BAR0_CSR_ICI_PORT_HEALTH_STRIDE,
        pcs_ok | OpticalPcsLockFlags::LINK_FAULT.bits(),
    );
    mmio.bar0_u64.lock().insert(
        BAR0_CSR_ICI_PORT_HEALTH_BASE + 2 * BAR0_CSR_ICI_PORT_HEALTH_STRIDE,
        health_ok,
    );
    mmio.bar0_u64.lock().insert(
        BAR0_CSR_ICI_PORT_HEALTH_BASE + 2 * BAR0_CSR_ICI_PORT_HEALTH_STRIDE + 8,
        7,
    );
    mmio.bar0_u64.lock().insert(
        BAR0_CSR_ICI_PORT_HEALTH_BASE + 3 * BAR0_CSR_ICI_PORT_HEALTH_STRIDE,
        health_ok | IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT.bits(),
    );
    let mut r_partial =
        DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
    let rep_partial = PhysicalIciRouterHardwareDriver::poll_serdes_and_reprogram_bypass_routes(
        &mmio,
        &mut r_partial,
        0,
        ChipCoordinates::new(0, 0, 0),
    )?;
    assert_eq!(rep_partial.locked_ports, vec![0, 2]);
    assert_eq!(rep_partial.bypassed_ports, vec![1, 3]);
    assert_eq!(rep_partial.total_fec_corrected_symbols, 7);
    assert!(rep_partial.reprogrammed_bypass_routes >= 1);

    // All 4 ports healthy -> `reprogrammed_bypass_routes == 0`
    for p in 0..4_u64 {
        mmio.bar0_u64.lock().insert(
            BAR0_CSR_ICI_PORT_HEALTH_BASE + p * BAR0_CSR_ICI_PORT_HEALTH_STRIDE,
            pcs_ok,
        );
    }
    let mut r_healthy =
        DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
    let rep_ok = PhysicalIciRouterHardwareDriver::poll_serdes_and_reprogram_bypass_routes(
        &mmio,
        &mut r_healthy,
        0,
        ChipCoordinates::new(0, 0, 0),
    )?;
    assert_eq!(rep_ok.bypassed_ports, [] as [u8; 0]);
    assert_eq!(rep_ok.reprogrammed_bypass_routes, 0);

    // Disconnected graph error propagation in `program_on_die_router` + MMIO step failure injection
    let mut r_disconnected =
        DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 1, 1));
    r_disconnected.mark_link_faulty(ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(1, 0, 0));
    assert!(
        PhysicalIciRouterHardwareDriver::program_on_die_router(
            &mmio,
            &r_disconnected,
            0,
            ChipCoordinates::new(0, 0, 0),
        )
        .is_err()
    );

    for fail_s in 0..16 {
        let err_mmio = MockIciMmio {
            fail_step: Some(fail_s),
            ..MockIciMmio::default()
        };
        err_mmio.bar0_u32.lock().insert(BAR0_CSR_GLOBAL_CHIP_ID, 0);
        err_mmio
            .bar0_u64
            .lock()
            .insert(BAR0_CSR_ICI_PORT_HEALTH_BASE, pcs_ok);
        let _ = PhysicalIciRouterHardwareDriver::program_on_die_router(
            &err_mmio,
            &router_2d,
            0,
            ChipCoordinates::new(0, 0, 0),
        );
        let mut r_tmp = router_2d.clone();
        let _ = PhysicalIciRouterHardwareDriver::poll_serdes_and_reprogram_bypass_routes(
            &err_mmio,
            &mut r_tmp,
            0,
            ChipCoordinates::new(0, 0, 0),
        );
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_phase8_on_chip_collective_lowering_and_multihost_pod_coordination() -> LibTpuResult<()> {
    // 1. §11.2 Lower all 6 collective ops across all 3 strategies and generations
    assert!(
        PhysicalIciCollectiveLowerer::lower_on_chip_collective(
            TpuGeneration::V6e,
            PhysicalIciCollectiveOp::AllReduce,
            IciOnChipScheduleStrategy::BidirectionalRing1D,
            1,
            64,
            8,
        )
        .is_err()
    );
    assert!(
        PhysicalIciCollectiveLowerer::lower_on_chip_collective(
            TpuGeneration::V6e,
            PhysicalIciCollectiveOp::AllReduce,
            IciOnChipScheduleStrategy::BidirectionalRing1D,
            4,
            2,
            8,
        )
        .is_err()
    );

    for op in [
        PhysicalIciCollectiveOp::AllReduce,
        PhysicalIciCollectiveOp::ReduceScatter,
        PhysicalIciCollectiveOp::AllGather,
        PhysicalIciCollectiveOp::AllToAll,
        PhysicalIciCollectiveOp::CollectivePermute,
        PhysicalIciCollectiveOp::RaggedAllToAll,
    ] {
        for strat in [
            IciOnChipScheduleStrategy::BidirectionalRing1D,
            IciOnChipScheduleStrategy::RabenseifnerHalvingDoubling,
            IciOnChipScheduleStrategy::MegatronComputeOverlapped,
        ] {
            let lowered = PhysicalIciCollectiveLowerer::lower_on_chip_collective(
                TpuGeneration::V6e,
                op,
                strat,
                4,
                4096,
                16,
            )?;
            assert_ne!(lowered.hardware_imem_bytes, [] as [u8; 0]);
            assert!(
                lowered
                    .llo_annotations
                    .iter()
                    .any(|a| a.self_chip_id.is_some())
            );
            assert!(lowered.llo_annotations.iter().any(|a| {
                a.remote_sync_flag_locality
                    .as_ref()
                    .and_then(|r| r.is_chip_local)
                    == Some(false)
            }));
        }
    }

    // 2. §11.3 Physical BAR0 `GLOBAL_CHIP_ID` + `IciConnectorInfo` + `DistributedCoordinator` pod assembly
    let mmio_h0 = MockIciMmio::default();
    mmio_h0.bar0_u32.lock().insert(BAR0_CSR_GLOBAL_CHIP_ID, 0);
    // Port 0 = optical (`0x03`), Port 1 = copper (`0x01`), Port 2..5 = absent (`0x00`)
    mmio_h0
        .bar0_u32
        .lock()
        .insert(BAR0_CSR_ICI_CONNECTOR_INFO_BASE, 0x03);
    mmio_h0.bar0_u32.lock().insert(
        BAR0_CSR_ICI_CONNECTOR_INFO_BASE + BAR0_CSR_ICI_CONNECTOR_INFO_STRIDE,
        0x01,
    );
    let (cid0, conns0) =
        PhysicalPodTopologyAssembler::probe_chip_id_and_connectors(&mmio_h0, TpuGeneration::V5p)?;
    assert_eq!(cid0, 0);
    assert_eq!(conns0.len(), 6);

    for fail_s in 0..4 {
        let err_m = MockIciMmio {
            fail_step: Some(fail_s),
            ..MockIciMmio::default()
        };
        assert!(
            PhysicalPodTopologyAssembler::probe_chip_id_and_connectors(&err_m, TpuGeneration::V5p)
                .is_err()
        );
    }

    let coord = DistributedCoordinator::new();
    let h0 = PhysicalPodHostAnnouncement {
        host_rank: 0,
        hostname: String::from("tpu-worker-0"),
        process_address: String::from("10.0.0.1:8476"),
        host_bounds: ChipCoordinates::new(2, 2, 1),
        global_chip_ids: vec![0, 1, 2, 3],
        connectors: conns0.clone(),
    };
    let h1 = PhysicalPodHostAnnouncement {
        host_rank: 1,
        hostname: String::from("tpu-worker-1"),
        process_address: String::from("10.0.0.2:8476"),
        host_bounds: ChipCoordinates::new(2, 2, 1),
        global_chip_ids: vec![4, 5, 6, 7],
        connectors: conns0,
    };
    assert!(
        PhysicalPodTopologyAssembler::announce_and_assemble_pod_topology(
            &coord,
            TpuGeneration::V5p,
            0,
            &h0,
            1,
        )
        .is_err()
    );
    assert!(
        PhysicalPodTopologyAssembler::announce_and_assemble_pod_topology(
            &coord,
            TpuGeneration::V5p,
            1,
            &h1,
            1,
        )
        .is_err()
    );
    // Announce h0 first when num_hosts=2 -> missing h1 triggers error branch cleanly
    assert!(
        PhysicalPodTopologyAssembler::announce_and_assemble_pod_topology(
            &coord,
            TpuGeneration::V5p,
            2,
            &h0,
            100,
        )
        .is_err()
    );
    // Now announce h1 -> both hosts present -> full assembly succeeds!
    let pod_topo = PhysicalPodTopologyAssembler::announce_and_assemble_pod_topology(
        &coord,
        TpuGeneration::V5p,
        2,
        &h1,
        100,
    )?;
    assert_eq!(pod_topo.num_hosts, 2);
    assert_eq!(pod_topo.total_chips, 8);
    assert_eq!(pod_topo.global_bounds, ChipCoordinates::new(4, 2, 1));
    assert_eq!(pod_topo.active_optical_connectors, 2);

    // Corrupt protobuf & missing individual keys in coordinator to cover remaining `?` branches
    coord.put_key_value("pod/CONNECTOR/1/0", vec![0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(
        PhysicalPodTopologyAssembler::announce_and_assemble_pod_topology(
            &coord,
            TpuGeneration::V5p,
            2,
            &h0,
            101,
        )
        .is_err()
    );
    for missing_key in [
        "pod/CONNECTOR/1/0",
        "pod/CONNECTOR_COUNT/1",
        "pod/GLOBAL_CHIP_IDS/1",
        "pod/TPU_HOST_BOUNDS/1",
        "pod/TPU_PROCESS_ADDRESSES/1",
    ] {
        let _ = PhysicalPodTopologyAssembler::announce_and_assemble_pod_topology(
            &coord,
            TpuGeneration::V5p,
            2,
            &h1,
            102,
        );
        let _ = coord.delete_key_value(missing_key);
        assert!(
            PhysicalPodTopologyAssembler::announce_and_assemble_pod_topology(
                &coord,
                TpuGeneration::V5p,
                2,
                &h0,
                103,
            )
            .is_err()
        );
    }

    // 3. §11.3 Hierarchical multi-host optical ICI + MegaScale DCN AllReduce (multi-slice + single-slice + error)
    let chip_a: Vec<u8> = [1.0_f32, 2.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let chip_b: Vec<u8> = [3.0_f32, 4.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let multi_slice_in = vec![
        vec![chip_a.clone(), chip_b.clone()],
        vec![chip_a.clone(), chip_b.clone()],
    ];
    let pod_res = PhysicalMegascalePodCollectiveRunner::execute_hierarchical_pod_all_reduce(
        "v6e-16",
        TpuGeneration::V6e,
        OcsTopologyClass::MultiHost2DTwistedTorus16,
        2,
        ChipCoordinates::new(2, 1, 1),
        ElementType::F32,
        CollectiveReductionOp::Sum,
        &multi_slice_in,
    )?;
    assert_eq!(
        pod_res.topology_class,
        OcsTopologyClass::MultiHost2DTwistedTorus16
    );
    assert!(pod_res.intra_slice_imem_bytes_len > 0);
    assert!(pod_res.dcn_transferred_bytes > 0);

    let single_slice_in = vec![vec![chip_a.clone(), chip_b]];
    let single_res = PhysicalMegascalePodCollectiveRunner::execute_hierarchical_pod_all_reduce(
        "v6e-4",
        TpuGeneration::V6e,
        OcsTopologyClass::SingleHostSubSlice4,
        1,
        ChipCoordinates::new(2, 1, 1),
        ElementType::F32,
        CollectiveReductionOp::Sum,
        &single_slice_in,
    )?;
    assert_eq!(single_res.dcn_transferred_bytes, 0);

    // Error branches: empty SKU (`rendezvous` failure), empty slice_inputs, and mismatched slice chip counts
    assert!(
        PhysicalMegascalePodCollectiveRunner::execute_hierarchical_pod_all_reduce(
            "",
            TpuGeneration::V6e,
            OcsTopologyClass::MultiHost2DTwistedTorus16,
            2,
            ChipCoordinates::new(2, 1, 1),
            ElementType::F32,
            CollectiveReductionOp::Sum,
            &multi_slice_in,
        )
        .is_err()
    );
    assert!(
        PhysicalMegascalePodCollectiveRunner::execute_hierarchical_pod_all_reduce(
            "v6e-16",
            TpuGeneration::V6e,
            OcsTopologyClass::MultiHost2DTwistedTorus16,
            2,
            ChipCoordinates::new(2, 1, 1),
            ElementType::F32,
            CollectiveReductionOp::Sum,
            &[],
        )
        .is_err()
    );
    let mismatched_slices = vec![vec![chip_a.clone(), chip_a.clone()], vec![chip_a]];
    assert!(
        PhysicalMegascalePodCollectiveRunner::execute_hierarchical_pod_all_reduce(
            "v6e-16",
            TpuGeneration::V6e,
            OcsTopologyClass::MultiHost2DTwistedTorus16,
            2,
            ChipCoordinates::new(2, 1, 1),
            ElementType::F32,
            CollectiveReductionOp::Sum,
            &mismatched_slices,
        )
        .is_err()
    );

    // 4. §11.2 Verify `PjrtLoadedExecutable::execute_all_devices_with_options` routes SR-IOV VF
    //    `PhysicalTpuSilicon` through exact collective reduction and bypasses host-RAM
    //    `SpmdCollectiveRendezvousEngine` when bare-metal BAR2 `uses_bare_metal_physical_ici` is active
    {
        use crate::config::{ExecutionBackendProvenance, TpuInitConfig};
        use crate::hal::iommu::VfioMultiChipDriver;
        use crate::hal::linux::{LinuxDeviceHal, PhysicalPosixHardwareBackend};
        use crate::hal::{
            ChipRegisterMap, KernelDriverMode, MockKernelSyscalls, PosixKernelDriverBackend, TpuHal,
        };
        use crate::pjrt::{PjrtCoreBuffer, PjrtCoreClient};
        use crate::types::{
            ByteSize, DeviceId, FileDescriptor, MemorySpaceId, MmioOffset, ProcessIndex, Shape,
        };
        use std::sync::Arc;

        let dyn_mock: Arc<dyn crate::hal::SyscallProvider> =
            Arc::new(MockKernelSyscalls::default());
        let ar_2chip = &b"module @ar { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %r = \"stablehlo.all_reduce\"(%x) ({ ^bb0(%a: tensor<f32>, %b: tensor<f32>): %s = stablehlo.add %a, %b : tensor<f32> stablehlo.return %s : tensor<f32> }) {replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<4xf32>) -> tensor<4xf32> return %r : tensor<4xf32> } }"[..];

        // (a) SR-IOV VF `PhysicalTpuSilicon` (`uses_bare_metal_physical_ici == false`) computes exact `[2, 4, 6, 8]`
        {
            let vfio_drv = VfioMultiChipDriver {
                chips: Vec::new(),
                device_to_chip_idx: BTreeMap::new(),
            };
            let phys_be =
                PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&dyn_mock), vfio_drv);
            let sriov_cfg = TpuInitConfig {
                generation: TpuGeneration::V6e,
                chips_per_host_bounds: ChipCoordinates::new(2, 1, 1),
                ..TpuInitConfig::default()
            };
            let sriov_hal: Arc<dyn TpuHal> = Arc::new(LinuxDeviceHal::with_raw_fd(
                KernelDriverMode::Vfio,
                phys_be,
                3,
                &sriov_cfg,
            ));
            assert!(!sriov_hal.uses_bare_metal_physical_ici(DeviceId(0)));
            let sriov_client = PjrtCoreClient::new(sriov_hal, ProcessIndex(0))?;
            assert_eq!(
                sriov_client.execution_backend_provenance(),
                ExecutionBackendProvenance::PhysicalTpuSilicon
            );
            let sriov_exe = sriov_client.compile_and_load("mlir", ar_2chip, b"")?;
            let sh = Shape::new(ElementType::F32, vec![4], None, None)?;
            let raw = ElementType::F32.pack_from_f64_slice(&[1.0, 2.0, 3.0, 4.0]);
            let b0 = sriov_client.buffer_from_host(DeviceId(0), sh.clone(), &raw)?;
            let b1 = sriov_client.buffer_from_host(DeviceId(1), sh, &raw)?;
            let r0 = [&b0];
            let r1 = [&b1];
            let sriov_results = sriov_exe.execute_all_devices(MemorySpaceId(0), &[&r0, &r1])?;
            let first_dev_bytes = sriov_results
                .first()
                .and_then(|row| row.first())
                .map_or_else(|| Ok(Vec::new()), PjrtCoreBuffer::to_host_bytes)?;
            assert_eq!(
                ElementType::F32.unpack_to_f64_vec(&first_dev_bytes),
                vec![2.0, 4.0, 6.0, 8.0]
            );
        }

        // (b) Bare-metal BAR2 `PhysicalTpuSilicon` (`uses_bare_metal_physical_ici == true`)
        let v4_rmap = ChipRegisterMap::for_generation(TpuGeneration::V4);
        for (chips_x, mlir_src) in [
            (2_u32, ar_2chip),
            (
                2_u32,
                &b"module @add { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %s = stablehlo.add %x, %x : tensor<4xf32> return %s : tensor<4xf32> } }"[..],
            ),
            (
                1_u32,
                &b"module @ar1 { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %r = \"stablehlo.all_reduce\"(%x) ({ ^bb0(%a: tensor<f32>, %b: tensor<f32>): %s = stablehlo.add %a, %b : tensor<f32> stablehlo.return %s : tensor<f32> }) {replica_groups = dense<[[0]]> : tensor<1x1xi64>} : (tensor<4xf32>) -> tensor<4xf32> return %r : tensor<4xf32> } }"[..],
            ),
        ] {
            let vfio_drv = VfioMultiChipDriver {
                chips: Vec::new(),
                device_to_chip_idx: BTreeMap::new(),
            };
            let phys_be =
                PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&dyn_mock), vfio_drv);
            let mut cfg = TpuInitConfig {
                generation: TpuGeneration::V4,
                chips_per_host_bounds: ChipCoordinates::new(chips_x, 1, 1),
                visible_devices: Some((0..chips_x).map(DeviceId).collect()),
                ..TpuInitConfig::default()
            };
            cfg.apply_init_args("--xla_tpu_hw_dispatch=true")?;
            let linux_hal =
                LinuxDeviceHal::with_raw_fd(KernelDriverMode::Vfio, phys_be, 3, &cfg);
            let bar2_rw = PosixKernelDriverBackend::new()
                .mmap_bar_aperture(FileDescriptor(-1), ByteSize(0x500_0000))?;
            bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_run_status_csr), 1)?;
            bar2_rw.write_csr_u64(MmioOffset(v4_rmap.tc0_vwait_sync_flag_state_csr), 8)?;
            *linux_hal.bar2_aperture.lock() = Some(bar2_rw);
            linux_hal.mark_all_devices_sequencer_ready_for_test();
            assert!(linux_hal.uses_bare_metal_physical_ici(DeviceId(0)));
            let hal: Arc<dyn TpuHal> = Arc::new(linux_hal);
            let client = PjrtCoreClient::new(hal, ProcessIndex(0))?;
            assert_eq!(
                client.execution_backend_provenance(),
                ExecutionBackendProvenance::PhysicalTpuSilicon
            );
            let loaded = client.compile_and_load("mlir", mlir_src, b"")?;
            let sh = Shape::new(ElementType::F32, vec![4], None, None)?;
            let raw: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            let bufs: Vec<_> = (0..chips_x)
                .map(|d| client.buffer_from_host(DeviceId(d), sh.clone(), &raw))
                .collect::<LibTpuResult<_>>()?;
            let per_dev_refs: Vec<Vec<_>> = bufs.iter().map(|b| vec![b]).collect();
            let slice_refs: Vec<&[_]> = per_dev_refs.iter().map(Vec::as_slice).collect();
            let outs = loaded.execute_all_devices(MemorySpaceId(0), &slice_refs)?;
            assert_eq!(outs.len(), chips_x as usize);
        }
    }
    Ok(())
}
