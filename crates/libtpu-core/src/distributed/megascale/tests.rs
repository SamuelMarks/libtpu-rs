//! Unit tests for `MegaScale` pinned pools, vectored framing, and optical/OCS pod guards.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Mock writer whose `write_vectored` truncates at `vectored_cap` bytes to exercise partial-header and partial-body recovery.
struct PartialVectoredWriter {
    /// Maximum bytes written by the initial `write_vectored` call.
    vectored_cap: usize,
    /// Accumulated wire bytes across vectored and fallback `write` calls.
    written_bytes: Vec<u8>,
}

impl Write for PartialVectoredWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.written_bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> std::io::Result<usize> {
        let mut rem = self.vectored_cap;
        let mut count = 0_usize;
        for slice in bufs {
            if rem == 0 {
                break;
            }
            let take = rem.min(slice.len());
            self.written_bytes
                .extend_from_slice(slice.get(..take).unwrap_or(&[]));
            rem -= take;
            count += take;
        }
        Ok(count)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_pinned_pool_saturation_and_partial_vectored_frame_io() -> LibTpuResult<()> {
    let transport =
        MegaScaleMultiSocketTransport::new(2, false, MegascaleCongestionController::default());
    for _ in 0..33 {
        let buf = PinnedDmaBuffer::allocate(4096)?;
        transport.release_pinned_frame_buffer(buf);
    }
    assert_eq!(transport.pooled_pinned_buffer_count(), 32);

    // Read a 5000-byte frame while all 32 pooled buffers have capacity 4096:
    // triggers fresh PinnedDmaBuffer::allocate(5000) fallback and drops recycle when pool.len() == 32.
    let mut wire_frame = Vec::with_capacity(5004);
    wire_frame.extend_from_slice(&5000_u32.to_be_bytes());
    wire_frame.resize(5004, 0x5A_u8);
    let mut reader: &[u8] = &wire_frame;
    let payload = MegaScaleMultiSocketTransport::read_len_prefixed_pooled(
        &mut reader,
        Some(&transport.pinned_frame_pool),
    )?;
    assert_eq!(payload.len(), 5000);
    assert_eq!(transport.pooled_pinned_buffer_count(), 32);

    // Partial vectored write < 4 bytes (header split)
    let mut short_hdr_writer = PartialVectoredWriter {
        vectored_cap: 2,
        written_bytes: Vec::new(),
    };
    MegaScaleMultiSocketTransport::write_len_prefixed(&mut short_hdr_writer, b"hello")?;
    assert_eq!(short_hdr_writer.written_bytes, b"\x00\x00\x00\x05hello");

    // Partial vectored write >= 4 bytes but < total (body split)
    let mut short_body_writer = PartialVectoredWriter {
        vectored_cap: 6,
        written_bytes: Vec::new(),
    };
    MegaScaleMultiSocketTransport::write_len_prefixed(&mut short_body_writer, b"hello")?;
    assert_eq!(short_body_writer.written_bytes, b"\x00\x00\x00\x05hello");

    // Exercise 0.0.54 MegaScaleAction::Action::DeviceToDevice action graph node
    let d2d_graph = MegaScaleActionGraphProto {
        id: String::from("d2d_0_0_54"),
        actions: vec![crate::proto::MegaScaleActionProto {
            index: 0,
            inputs: Vec::new(),
            action: Some(mega_scale_action::Action::DeviceToDevice(
                mega_scale_action::DeviceToDevice {},
            )),
        }],
        ..MegaScaleActionGraphProto::default()
    };
    let mut ext_in = BTreeMap::new();
    ext_in.insert(String::from("device_0"), vec![1_u8, 2, 3, 4]);
    let (d2d_out, d2d_telem) =
        MegaScaleFullActionGraphRunner::execute_graph(&d2d_graph, &ext_in, &transport)?;
    assert_eq!(d2d_out, vec![1_u8, 2, 3, 4]);
    assert_eq!(d2d_telem.pending_graphs.len(), 1);

    // Exercise 0.0.55 MegaScaleAction::DeviceToHost `host_subshards` & `num_endpoint_groups`
    let d2h_sub_graph = MegaScaleActionGraphProto {
        id: String::from("d2h_0_0_55"),
        num_endpoint_groups: 2,
        actions: vec![crate::proto::MegaScaleActionProto {
            index: 0,
            inputs: Vec::new(),
            action: Some(mega_scale_action::Action::DeviceToHost(
                mega_scale_action::DeviceToHost {
                    skip_sync_flag_bump: true,
                    host_subshards: vec![mega_scale_action::Slice { offset: 1, size: 2 }],
                    ..mega_scale_action::DeviceToHost::default()
                },
            )),
        }],
        ..MegaScaleActionGraphProto::default()
    };
    let (d2h_sub_out, _) =
        MegaScaleFullActionGraphRunner::execute_graph(&d2h_sub_graph, &ext_in, &transport)?;
    assert_eq!(d2h_sub_out, vec![2_u8, 3]);

    // Cover `send_pinned_frame_zerocopy` with `enable_msg_zerocopy == false` and optical pod edge branches
    let vdev = crate::hal::VirtualVfioGasketDevice::default();
    let non_zc_tx =
        MegaScaleMultiSocketTransport::new(2, false, MegascaleCongestionController::default())
            .with_multi_rail_zerocopy(2, 0, false);
    let sent_non_zc =
        non_zc_tx.send_pinned_frame_zerocopy_via_syscalls(&vdev, 7, &[1_u8, 2, 3, 4])?;
    assert_eq!(sent_non_zc, 8);

    let mut opt_port = SimulatedOpticalRdmaPort::new(TpuGeneration::V6e);
    // Empty hosts slice + mismatched per-host chip counts
    assert!(
        HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut opt_port,
            None,
            TpuGeneration::V6e,
            ChipCoordinates::new(2, 1, 1),
            ChipCoordinates::new(1, 1, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    assert!(
        HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut opt_port,
            None,
            TpuGeneration::V6e,
            ChipCoordinates::new(2, 1, 1),
            ChipCoordinates::new(1, 1, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8; 4]], vec![vec![0_u8; 4], vec![0_u8; 4]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    // 1x1x1 single-chip optical collective (`all_coords.len() == 1`)
    let single_opt = HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
        &mut opt_port,
        None,
        TpuGeneration::V6e,
        ChipCoordinates::new(1, 1, 1),
        ChipCoordinates::new(1, 1, 1),
        MultiHostPodCollectiveOp::AllReduce,
        &[vec![vec![0_u8, 0, 128, 63]]],
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(single_opt.outputs.len(), 1);

    // Healthy PCS lock with high FEC warning (first_fault) + fatal health flag + partitioned ring
    let mut mixed_port = SimulatedOpticalRdmaPort::new(TpuGeneration::V6e);
    mixed_port.inject_link_override(
        ChipCoordinates::new(0, 0, 0),
        IciPortId(0),
        OpticalPcsLockFlags::required_ready_mask(),
        IciPortHealthTelemetry {
            port_id: IciPortId(0),
            health_flags: IciLinkHealthFlags::nominal_healthy_for_generation(TpuGeneration::V6e),
            fec_symbol_errors: HybridOpticalIciPodRuntime::DEFAULT_FEC_WARN_THRESHOLD + 10,
            credit_stall_cycles: 0,
        },
    );
    mixed_port.inject_link_override(
        ChipCoordinates::new(0, 0, 0),
        IciPortId(1),
        OpticalPcsLockFlags::required_ready_mask(),
        IciPortHealthTelemetry {
            port_id: IciPortId(1),
            health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
            fec_symbol_errors: 0,
            credit_stall_cycles: 0,
        },
    );
    mixed_port.inject_link_override(
        ChipCoordinates::new(1, 0, 0),
        IciPortId(0),
        OpticalPcsLockFlags::LINK_FAULT,
        IciPortHealthTelemetry {
            port_id: IciPortId(0),
            health_flags: IciLinkHealthFlags::nominal_healthy_for_generation(TpuGeneration::V6e),
            fec_symbol_errors: 0,
            credit_stall_cycles: 0,
        },
    );
    mixed_port.inject_link_override(
        ChipCoordinates::new(1, 0, 0),
        IciPortId(1),
        OpticalPcsLockFlags::LINK_FAULT,
        IciPortHealthTelemetry {
            port_id: IciPortId(1),
            health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
            fec_symbol_errors: 0,
            credit_stall_cycles: 0,
        },
    );
    assert!(
        HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut mixed_port,
            None,
            TpuGeneration::V6e,
            ChipCoordinates::new(2, 1, 1),
            ChipCoordinates::new(1, 1, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8; 4]], vec![vec![0_u8; 4]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    // Phase 2 §5.3 RDMA NIC-to-BAR2 (`ibv_reg_dmabuf_mr`) peer tensor ingress
    let sim_hal = crate::hal::SimulatedTpuHal::new(&crate::config::TpuInitConfig::default());
    let hbm_addr = sim_hal.allocate_device_memory(
        DeviceId(0),
        crate::types::MemoryKind::DeviceHbm,
        crate::types::ByteSize(4096),
    )?;
    let mut rdma_engine = MegaScaleRdmaDmaBufIngressEngine::new();
    let mut peer_reg = DmaBufPeerRegistry::new();
    let mr = rdma_engine.register_bar2_rdma_mr(
        &mut peer_reg,
        DeviceId(0),
        DmaBufFd(77),
        Bar2PinnedApertureOffset(0x0020_0000),
        hbm_addr,
        4096,
    )?;
    let payload = vec![0x42_u8; 256];
    let req = MegascaleSendRequestProto {
        request_header: Some(MegascaleTransferBufferRequestProto {
            has_checksum: true,
            checksum: compute_megascale_payload_checksum(&payload),
            ..MegascaleTransferBufferRequestProto::default()
        }),
        payload: payload.clone(),
    };
    // Unregistered FD, wrong rkey, overflow offset, bad checksum -> Err
    assert!(
        rdma_engine
            .ingest_rdma_peer_shard_into_bar2(&sim_hal, &peer_reg, DmaBufFd(99), mr.rkey, 0, &req)
            .is_err()
    );
    assert!(
        rdma_engine
            .ingest_rdma_peer_shard_into_bar2(
                &sim_hal,
                &peer_reg,
                DmaBufFd(77),
                mr.rkey ^ 1,
                0,
                &req,
            )
            .is_err()
    );
    assert!(
        rdma_engine
            .ingest_rdma_peer_shard_into_bar2(
                &sim_hal,
                &peer_reg,
                DmaBufFd(77),
                mr.rkey,
                4000,
                &req,
            )
            .is_err()
    );
    let mut bad_ck = req.clone();
    if let Some(ref mut hdr) = bad_ck.request_header {
        hdr.checksum ^= 0xFF;
    }
    assert!(
        rdma_engine
            .ingest_rdma_peer_shard_into_bar2(
                &sim_hal,
                &peer_reg,
                DmaBufFd(77),
                mr.rkey,
                0,
                &bad_ck,
            )
            .is_err()
    );
    // Valid direct BAR2 RDMA ingress -> exact HBM readback without host staging
    let dst = rdma_engine.ingest_rdma_peer_shard_into_bar2(
        &sim_hal,
        &peer_reg,
        DmaBufFd(77),
        mr.rkey,
        128,
        &req,
    )?;
    assert_eq!(dst.0, hbm_addr.0 + 128);
    assert_eq!(rdma_engine.direct_rdma_ingress_count, 1);
    assert_eq!(rdma_engine.direct_rdma_ingress_bytes, 256);
    let mut verify_buf = [0_u8; 256];
    sim_hal.read_device_memory(DeviceId(0), dst, &mut verify_buf)?;
    assert_eq!(&verify_buf[..], payload.as_slice());

    // Also cover `request_header == None`, `has_checksum == false`, and empty `payload`
    let no_hdr_empty = MegascaleSendRequestProto {
        request_header: None,
        payload: Vec::new(),
    };
    let empty_dst = rdma_engine.ingest_rdma_peer_shard_into_bar2(
        &sim_hal,
        &peer_reg,
        DmaBufFd(77),
        mr.rkey,
        64,
        &no_hdr_empty,
    )?;
    assert_eq!(empty_dst.0, hbm_addr.0 + 64);
    let unck_req = MegascaleSendRequestProto {
        request_header: Some(MegascaleTransferBufferRequestProto {
            has_checksum: false,
            ..MegascaleTransferBufferRequestProto::default()
        }),
        payload: Vec::new(),
    };
    let unck_dst = rdma_engine.ingest_rdma_peer_shard_into_bar2(
        &sim_hal,
        &peer_reg,
        DmaBufFd(77),
        mr.rkey,
        96,
        &unck_req,
    )?;
    assert_eq!(unck_dst.0, hbm_addr.0 + 96);

    // Phase 4 §7.2: Multi-rail `io_uring` `SEND_ZC` (`4`–`8` rails) + 2-level OCS pod collectives
    let zc_tx =
        MegaScaleMultiSocketTransport::new(4, false, MegascaleCongestionController::default())
            .with_multi_rail_zerocopy(4, 50, true);
    assert!(
        zc_tx
            .send_multi_rail_ioring_zc_via_syscalls(&vdev, &[], &[1, 2, 3, 4])
            .is_err()
    );
    let sent_4rail =
        zc_tx.send_multi_rail_ioring_zc_via_syscalls(&vdev, &[10, 11, 12, 13], &[0xAB_u8; 64])?;
    assert_eq!(sent_4rail, 64 + 4 * 4);

    let mut ocs_sim = SimulatedOpticalOcsPodPort::new(TpuGeneration::V5p);
    // Zero-chip host, jagged host chip counts, and single-host (`hosts.len() == 1`) OCS pod collective
    for bad_hosts in [
        vec![Vec::<Vec<u8>>::new()],
        vec![vec![vec![0_u8; 4]; 4], vec![vec![0_u8; 4]; 2]],
    ] {
        assert!(
            HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut ocs_sim,
                None,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                MultiHostPodCollectiveOp::AllReduce,
                &bad_hosts,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
    }
    let single_host_rep = HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
        crate::types::SliceId(0),
        crate::types::OcsCircuitSwitchId(1),
        &mut ocs_sim,
        None,
        TpuGeneration::V5p,
        ChipCoordinates::new(2, 2, 1),
        MultiHostPodCollectiveOp::AllReduce,
        &[vec![1.0_f32.to_le_bytes().to_vec(); 4]],
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(single_host_rep.outputs.len(), 1);
    // 4 hosts x 4 chips = 16-chip `v5p-16` (`2x2x4` 3D optical torus)
    let one_f32 = 1.0_f32.to_le_bytes().to_vec();
    let mut two_f32 = Vec::with_capacity(64);
    for k in 0..16_u16 {
        two_f32.extend_from_slice(&(f32::from(k) + 1.0).to_le_bytes());
    }
    let hosts_16: Vec<Vec<Vec<u8>>> = vec![vec![two_f32; 4]; 4];
    for op in [
        MultiHostPodCollectiveOp::AllReduce,
        MultiHostPodCollectiveOp::ReduceScatter,
        MultiHostPodCollectiveOp::AllGather,
        MultiHostPodCollectiveOp::AllToAll,
    ] {
        let rep = HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut ocs_sim,
            None,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            op,
            &hosts_16,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert_eq!(rep.outputs.len(), 4);
        assert_eq!(
            rep.transport_selected,
            MultiHostTransportSelection::OpticalIciRdmaPrimary
        );
    }
    // Single link fault -> `OpticalIciBfsRerouted` (`VC3`)
    ocs_sim.inject_pcs_override(
        ChipCoordinates::new(0, 0, 0),
        IciPortId(0),
        OpticalPcsLockFlags::LINK_FAULT,
    );
    let rerouted_rep = HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
        crate::types::SliceId(0),
        crate::types::OcsCircuitSwitchId(1),
        &mut ocs_sim,
        None,
        TpuGeneration::V5p,
        ChipCoordinates::new(2, 2, 1),
        MultiHostPodCollectiveOp::AllReduce,
        &vec![vec![one_f32.clone(); 4]; 4],
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert!(matches!(
        rerouted_rep.transport_selected,
        MultiHostTransportSelection::OpticalIciBfsRerouted { .. }
    ));

    // Complete optical isolation: without `dcn_fallback` -> `OpticalOcsTopologyReconfigError`;
    // with `dcn_fallback` -> seamless `MegaScaleDcnFallback` across AllReduce, ReduceScatter, AllGather!
    for p_u8 in 0..6_u8 {
        ocs_sim.inject_pcs_override(
            ChipCoordinates::new(0, 0, 0),
            IciPortId(p_u8),
            OpticalPcsLockFlags::LINK_FAULT,
        );
    }
    assert!(matches!(
        HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut ocs_sim,
            None,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &vec![vec![one_f32; 4]; 4],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        ),
        Err(LibTpuError::OpticalOcsTopologyReconfigError(_))
    ));
    for op in [
        MultiHostPodCollectiveOp::AllReduce,
        MultiHostPodCollectiveOp::ReduceScatter,
        MultiHostPodCollectiveOp::AllGather,
        MultiHostPodCollectiveOp::AllToAll,
    ] {
        let dcn_rep = HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut ocs_sim,
            Some(&zc_tx),
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            op,
            &hosts_16,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )?;
        assert!(matches!(
            dcn_rep.transport_selected,
            MultiHostTransportSelection::MegaScaleDcnFallback { .. }
        ));
    }

    // Test `execute_scheduled_ocs_pod_collective` across BidirectionalTwistedTorusRing and
    // RabenseifnerHalvingDoubling (healthy, single-link BFS bypass, 8-rail DCN failover, and validation errors)
    let tx_8rail =
        MegaScaleMultiSocketTransport::new(8, false, MegascaleCongestionController::default())
            .with_multi_rail_zerocopy(8, 50, true);
    let mut clean_ocs = SimulatedOpticalOcsPodPort::new(TpuGeneration::V5p);
    assert!(
        HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut clean_ocs,
            None,
            ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[Vec::new()],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    for sk in [
        ici::OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
        ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
    ] {
        for op in [
            MultiHostPodCollectiveOp::AllReduce,
            MultiHostPodCollectiveOp::ReduceScatter,
            MultiHostPodCollectiveOp::AllGather,
            MultiHostPodCollectiveOp::AllToAll,
        ] {
            let r_ok = HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut clean_ocs,
                None,
                sk,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                op,
                &hosts_16,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )?;
            assert_eq!(
                r_ok.transport_selected,
                MultiHostTransportSelection::OpticalIciRdmaPrimary
            );
            // `ocs_sim` has all 6 links severed -> `tx_8rail` triggers 8-rail DCN failover!
            let r_dcn = HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut ocs_sim,
                Some(&tx_8rail),
                sk,
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                op,
                &hosts_16,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )?;
            assert!(matches!(
                r_dcn.transport_selected,
                MultiHostTransportSelection::MegaScaleDcnFallback { .. }
            ));
        }
    }
    // Single degraded link on `RabenseifnerHalvingDoubling` `AllReduce` -> `OpticalIciBfsRerouted`
    clean_ocs.inject_pcs_override(
        ChipCoordinates::new(0, 0, 0),
        IciPortId(0),
        OpticalPcsLockFlags::LINK_FAULT,
    );
    let r_rab_bp = HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
        crate::types::SliceId(0),
        crate::types::OcsCircuitSwitchId(1),
        &mut clean_ocs,
        None,
        ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
        TpuGeneration::V5p,
        ChipCoordinates::new(2, 2, 1),
        MultiHostPodCollectiveOp::AllReduce,
        &hosts_16,
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert!(matches!(
        r_rab_bp.transport_selected,
        MultiHostTransportSelection::OpticalIciBfsRerouted { .. }
    ));
    assert!(
        HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut ocs_sim,
            None,
            ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &hosts_16,
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    // Cover `send_pinned_frame_zerocopy_via_syscalls` invalid socket FD error (L321).
    assert!(
        non_zc_tx
            .send_pinned_frame_zerocopy_via_syscalls(&vdev, -1, &[1_u8, 2, 3, 4])
            .is_err()
    );

    // Cover jagged per-host chip counts (`L2388 T`), 1-chip pod (`L2423 F` + `L2476`),
    // and unaligned Rabenseifner element buffer error (`L2451`).
    let mut single_ocs = SimulatedOpticalOcsPodPort::new(TpuGeneration::V5p);
    assert!(
        HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut single_ocs,
            None,
            ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
            TpuGeneration::V5p,
            ChipCoordinates::new(1, 1, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8; 4], vec![0_u8; 4]], vec![vec![0_u8; 4]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    let one_chip_rep = HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
        crate::types::SliceId(0),
        crate::types::OcsCircuitSwitchId(1),
        &mut single_ocs,
        None,
        ici::OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing,
        TpuGeneration::V5p,
        ChipCoordinates::new(1, 1, 1),
        MultiHostPodCollectiveOp::AllReduce,
        &[vec![1.0_f32.to_le_bytes().to_vec()]],
        ElementType::F32,
        CollectiveReductionOp::Sum,
    )?;
    assert_eq!(one_chip_rep.outputs.len(), 1);
    assert!(
        HybridOpticalIciPodRuntime::execute_scheduled_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut single_ocs,
            None,
            ici::OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &vec![vec![vec![1_u8, 2, 3]; 4]; 4],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    // Cover `execute_hierarchical_reduce_scatter` error propagation (L891) and DCN fallback
    // transport errors across hybrid, optical-port, and two-level OCS pod collectives.
    let mut faulty_dcn =
        MegaScaleMultiSocketTransport::new(2, false, MegascaleCongestionController::default());
    faulty_dcn.inject_checksum_fault = true;
    assert!(
        HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
            &faulty_dcn,
            ChipCoordinates::new(1, 1, 1),
            &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    for op in [
        MultiHostPodCollectiveOp::AllReduce,
        MultiHostPodCollectiveOp::ReduceScatter,
        MultiHostPodCollectiveOp::AllGather,
        MultiHostPodCollectiveOp::AllToAll,
    ] {
        assert!(
            HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
                &mut mixed_port,
                Some(&faulty_dcn),
                TpuGeneration::V6e,
                ChipCoordinates::new(2, 1, 1),
                ChipCoordinates::new(1, 1, 1),
                op,
                &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
    }

    for op in [
        MultiHostPodCollectiveOp::AllReduce,
        MultiHostPodCollectiveOp::ReduceScatter,
        MultiHostPodCollectiveOp::AllGather,
    ] {
        assert!(
            HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
                crate::types::SliceId(0),
                crate::types::OcsCircuitSwitchId(1),
                &mut ocs_sim,
                Some(&faulty_dcn),
                TpuGeneration::V5p,
                ChipCoordinates::new(2, 2, 1),
                op,
                &hosts_16,
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
    }

    let coord = DistributedCoordinator::new();
    assert!(
        HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
            &coord,
            &faulty_dcn,
            TpuGeneration::V4,
            ChipCoordinates::new(2, 1, 1),
            ChipCoordinates::new(1, 1, 1),
            9100,
            &[],
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );
    let lane_rate = SerdesLaneRateGbps::from_gbps(100)?;
    let degraded_ann = vec![
        (
            0_i32,
            vec![IciPortHardwareStatus {
                local_coord: ChipCoordinates::new(0, 0, 0),
                port_id: IciPortId(0),
                peer_global_chip_id: 1,
                pcs_lock_flags: OpticalPcsLockFlags::LINK_FAULT,
                health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
                lane_rate,
                fec_symbol_errors: 999,
                credit_stall_cycles: 10,
            }],
        ),
        (
            1_i32,
            vec![IciPortHardwareStatus {
                local_coord: ChipCoordinates::new(1, 0, 0),
                port_id: IciPortId(1),
                peer_global_chip_id: 0,
                pcs_lock_flags: OpticalPcsLockFlags::LINK_FAULT,
                health_flags: IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT,
                lane_rate,
                fec_symbol_errors: 999,
                credit_stall_cycles: 10,
            }],
        ),
    ];
    for (idx_op, op) in [
        MultiHostPodCollectiveOp::AllReduce,
        MultiHostPodCollectiveOp::ReduceScatter,
        MultiHostPodCollectiveOp::AllGather,
        MultiHostPodCollectiveOp::AllToAll,
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            HybridOpticalIciPodRuntime::execute_hybrid_pod_collective(
                &coord,
                &faulty_dcn,
                TpuGeneration::V4,
                ChipCoordinates::new(2, 1, 1),
                ChipCoordinates::new(1, 1, 1),
                9200 + u64::try_from(idx_op).unwrap_or(0),
                &degraded_ann,
                op,
                &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
                ElementType::F32,
                CollectiveReductionOp::Sum,
            )
            .is_err()
        );
    }
    Ok(())
}

/// Fault-injecting [`crate::distributed::ici::OpticalRdmaTransportPort`] testing BAR2 table
/// programming and optical RDMA ring packet submission error paths.
#[derive(Debug)]
struct FaultyOpticalRdmaPort {
    /// Whether `program_bar2_unicast_table` returns an error.
    fail_bar2: bool,
    /// Whether `submit_optical_rdma_ring_packet` returns an error.
    fail_submit: bool,
}

impl OpticalRdmaTransportPort for FaultyOpticalRdmaPort {
    fn read_optical_pcs_lock(
        &self,
        _chip_coord: ChipCoordinates,
        _port_id: IciPortId,
    ) -> LibTpuResult<OpticalPcsLockFlags> {
        Ok(OpticalPcsLockFlags::required_ready_mask())
    }

    fn read_port_health_telemetry(
        &self,
        _chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<IciPortHealthTelemetry> {
        Ok(IciPortHealthTelemetry {
            port_id,
            health_flags: IciLinkHealthFlags::nominal_healthy_for_generation(TpuGeneration::V6e),
            fec_symbol_errors: 0,
            credit_stall_cycles: 0,
        })
    }

    fn program_bar2_unicast_table(
        &mut self,
        _chip_coord: ChipCoordinates,
        _bar2_table_offset: u64,
        _csr_words: &[IciSwitchCsrWord],
    ) -> LibTpuResult<()> {
        if self.fail_bar2 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "bar2_table_offset",
                reason: String::from("injected BAR2 unicast table fault"),
            });
        }
        Ok(())
    }

    fn commit_bar0_routing_table_ctrl(&mut self, _ctrl_word: u64) -> LibTpuResult<()> {
        Ok(())
    }

    fn submit_optical_rdma_ring_packet(
        &mut self,
        _src_coord: ChipCoordinates,
        _dst_coord: ChipCoordinates,
        _egress_port: IciPortId,
        _vc: crate::types::VirtualChannelId,
        _payload_bytes: usize,
    ) -> LibTpuResult<()> {
        if self.fail_submit {
            return Err(LibTpuError::InvalidArgument {
                parameter: "egress_port",
                reason: String::from("injected optical RDMA ring packet fault"),
            });
        }
        Ok(())
    }
}

/// Fault-injecting [`crate::distributed::ici::OpticalOcsPodTransportPort`] testing leader-ring RDMA stripe submission failures inside
///
/// [`HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective`].
#[derive(Debug)]
struct FaultyTwoLevelOcsPort;

impl OpticalOcsPodTransportPort for FaultyTwoLevelOcsPort {
    fn query_ocs_wrap_link_pcs_status(
        &self,
        _ocs_switch: crate::types::OcsCircuitSwitchId,
        _wrap_src: crate::types::MultiSlicePodCoordinate,
        _port_id: IciPortId,
    ) -> LibTpuResult<OpticalPcsLockFlags> {
        Ok(OpticalPcsLockFlags::required_ready_mask())
    }

    fn reconfigure_ocs_wrap_bypass(
        &mut self,
        _ocs_switch: crate::types::OcsCircuitSwitchId,
        _degraded_src: ChipCoordinates,
        _degraded_dst: ChipCoordinates,
        _virtual_channel: crate::types::VirtualChannelId,
    ) -> LibTpuResult<usize> {
        Ok(1)
    }

    fn transmit_vc_credit_rdma_stripe(
        &mut self,
        _src: crate::types::MultiSlicePodCoordinate,
        _dst: crate::types::MultiSlicePodCoordinate,
        _vc: crate::types::VirtualChannelId,
        _payload: &[u8],
    ) -> LibTpuResult<usize> {
        Err(LibTpuError::InvalidArgument {
            parameter: "vc",
            reason: String::from("injected two-level OCS RDMA stripe error"),
        })
    }
}

/// Verifies BAR2 unicast table, optical RDMA ring packet, and OCS leader-ring stripe error propagation.
#[test]
#[allow(clippy::too_many_lines)]
fn test_optical_rdma_and_two_level_ocs_port_error_propagation() {
    let mut bar2_fail = FaultyOpticalRdmaPort {
        fail_bar2: true,
        fail_submit: false,
    };
    assert!(
        HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut bar2_fail,
            None,
            TpuGeneration::V6e,
            ChipCoordinates::new(2, 1, 1),
            ChipCoordinates::new(1, 1, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    let mut submit_fail = FaultyOpticalRdmaPort {
        fail_bar2: false,
        fail_submit: true,
    };
    assert!(
        HybridOpticalIciPodRuntime::execute_pod_collective_over_optical_port(
            &mut submit_fail,
            None,
            TpuGeneration::V6e,
            ChipCoordinates::new(2, 1, 1),
            ChipCoordinates::new(1, 1, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8; 8]], vec![vec![0_u8; 8]]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    let mut ocs_tx_fail = FaultyTwoLevelOcsPort;
    assert!(
        HybridOpticalIciPodRuntime::execute_two_level_ocs_pod_collective(
            crate::types::SliceId(0),
            crate::types::OcsCircuitSwitchId(1),
            &mut ocs_tx_fail,
            None,
            TpuGeneration::V5p,
            ChipCoordinates::new(2, 2, 1),
            MultiHostPodCollectiveOp::AllReduce,
            &[vec![vec![0_u8; 8]; 4], vec![vec![0_u8; 8]; 4]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
        )
        .is_err()
    );

    assert_eq!(
        validate_multihost_pod_collective_rendezvous(
            "v5p-16",
            crate::types::PodSliceHostRank(1),
            2,
            8,
            crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16,
            crate::types::PodCollectivePayloadBytes(16 * 1024 * 1024),
            "all_reduce",
            true,
        )
        .ok(),
        Some(crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16)
    );
    assert!(matches!(
        validate_multihost_pod_collective_rendezvous(
            "v5p-16",
            crate::types::PodSliceHostRank(0),
            2,
            8,
            crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16,
            crate::types::PodCollectivePayloadBytes(16 * 1024 * 1024),
            "all_reduce",
            false,
        ),
        Err(LibTpuError::MultiHostPodCollectiveRendezvousError(_))
    ));
    assert!(matches!(
        validate_multihost_pod_collective_rendezvous(
            "v5p-16",
            crate::types::PodSliceHostRank(0),
            1,
            4,
            crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16,
            crate::types::PodCollectivePayloadBytes(16 * 1024 * 1024),
            "all_gather",
            true,
        ),
        Err(LibTpuError::MultiHostPodCollectiveRendezvousError(_))
    ));
}

/// Exercises `validate_multihost_pod_collective_rendezvous` single-host sub-slice and invalid parameter guards.
#[test]
fn test_validate_multihost_pod_collective_rendezvous_all_guards() {
    assert_eq!(
        validate_multihost_pod_collective_rendezvous(
            "v5e-4",
            crate::types::PodSliceHostRank(0),
            1,
            4,
            crate::types::OcsTopologyClass::SingleHostSubSlice4,
            crate::types::PodCollectivePayloadBytes(4096),
            "all_reduce",
            true,
        )
        .ok(),
        Some(crate::types::OcsTopologyClass::SingleHostSubSlice4)
    );
    for (sku, hr, hc, cc, pay) in [
        (" ", 0_u32, 2_u32, 8_u32, 4096_u64),
        ("v5p-16", 0, 0, 8, 4096),
        ("v5p-16", 2, 2, 8, 4096),
        ("v5p-16", 0, 4, 2, 4096),
        ("v5p-16", 0, 2, 8, 0),
    ] {
        assert!(
            validate_multihost_pod_collective_rendezvous(
                sku,
                crate::types::PodSliceHostRank(hr),
                hc,
                cc,
                crate::types::OcsTopologyClass::MultiHost2DTwistedTorus16,
                crate::types::PodCollectivePayloadBytes(pay),
                "all_reduce",
                true,
            )
            .is_err()
        );
    }
}
