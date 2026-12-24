//! Post-`v0.0.54` Phase 4 unit tests covering pipelined `PodCollectiveChunkSizeBytes`
//! bidirectional `VC0`/`VC1` optical ring streaming (`16 MiB`–`1 GiB` collectives) and
//! `64`–`256`-chip 3-tier `HierarchicalMultiRackOcsPort` (`ICI` + `3D` Optical OCS + `MegaScale` DCN)
//! with `RapidEye` Valiant non-minimal link-fault bypass and DCN failover.

use crate::distributed::ici::{
    IciHardwareCollectiveKind, OpticalOcsPodTransportPort, SimulatedOpticalOcsPodPort,
    execute_pipelined_bidirectional_ocs_collective,
};
use crate::distributed::megascale::{
    HierarchicalMultiRackOcsConfig, HierarchicalMultiRackOcsPort as _, HybridOpticalIciPodRuntime,
    MegaScaleMultiSocketTransport, MegascaleCongestionController, MultiHostPodCollectiveOp,
    MultiHostTransportSelection,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::OpticalPcsLockFlags;
use crate::types::{
    ChipCoordinates, CollectiveReductionOp, ElementType, HierarchicalPodRingMode, HostId,
    IciPortId, MultiSlicePodCoordinate, OcsCircuitSwitchId, OcsRackCoordinate,
    PodCollectiveChunkSizeBytes, SliceId, TpuGeneration, VirtualChannelId,
};

/// Mock [`OpticalOcsPodTransportPort`] that can deterministically fail on `VC0` or `VC1` stripes.
#[derive(Debug, Default)]
struct FaultingStripeOcsPort {
    /// Fails when `vc.as_u8() == fail_vc`.
    fail_vc: Option<u8>,
}

impl OpticalOcsPodTransportPort for FaultingStripeOcsPort {
    fn query_ocs_wrap_link_pcs_status(
        &self,
        _ocs_switch: OcsCircuitSwitchId,
        _wrap_src: MultiSlicePodCoordinate,
        _port_id: IciPortId,
    ) -> LibTpuResult<OpticalPcsLockFlags> {
        Ok(OpticalPcsLockFlags::required_ready_mask())
    }

    fn reconfigure_ocs_wrap_bypass(
        &mut self,
        _ocs_switch: OcsCircuitSwitchId,
        _degraded_src: ChipCoordinates,
        _degraded_dst: ChipCoordinates,
        _virtual_channel: VirtualChannelId,
    ) -> LibTpuResult<usize> {
        Ok(1)
    }

    fn transmit_vc_credit_rdma_stripe(
        &mut self,
        _src: MultiSlicePodCoordinate,
        _dst: MultiSlicePodCoordinate,
        vc: VirtualChannelId,
        payload: &[u8],
    ) -> LibTpuResult<usize> {
        if self.fail_vc == Some(vc.as_u8()) {
            return Err(LibTpuError::HardwareIoError {
                operation: "ocs_vc_stripe",
                errno: 5,
                message: String::from("injected optical SerDes stripe fault"),
            });
        }
        Ok(payload.len())
    }
}

/// Builds `count` sequential [`MultiSlicePodCoordinate`] entries for a 2D/3D pod test.
///
/// # Arguments
///
/// * `count` - Number of sequential pod coordinates to synthesize.
fn make_pod_coords(count: usize) -> Vec<MultiSlicePodCoordinate> {
    (0..count)
        .map(|idx| {
            let u = u32::try_from(idx).unwrap_or(0);
            MultiSlicePodCoordinate::new(
                SliceId(0),
                HostId(u / 4),
                ChipCoordinates::new(u % 4, (u / 4) % 4, u / 16),
            )
        })
        .collect()
}

/// Verifies `execute_pipelined_bidirectional_ocs_collective` across `AllReduce`, `ReduceScatter`,
/// `AllGather`, `AllToAll`, `VC0`/`VC1` bidirectional chunk accounting, and all
/// `LibTpuError::PipelinedLargeCollectiveChunkError` branches.
#[test]
fn test_post_v054_phase4_pipelined_bidirectional_ocs_collectives() -> LibTpuResult<()> {
    let coords16 = make_pod_coords(16);
    let bounds = ChipCoordinates::new(4, 4, 1);
    let chunk_cfg = PodCollectiveChunkSizeBytes(64);
    let mut ocs_port = SimulatedOpticalOcsPodPort::new(TpuGeneration::V5e);

    // 1. Misaligned / single-rank / empty geometry -> `PipelinedLargeCollectiveChunkError`
    assert!(matches!(
        execute_pipelined_bidirectional_ocs_collective(
            &mut ocs_port,
            IciHardwareCollectiveKind::AllReduce,
            bounds,
            &coords16[..1],
            &[vec![0_u8; 64]],
            ElementType::F32,
            CollectiveReductionOp::Sum,
            chunk_cfg,
        ),
        Err(LibTpuError::PipelinedLargeCollectiveChunkError(_))
    ));
    assert!(matches!(
        execute_pipelined_bidirectional_ocs_collective(
            &mut ocs_port,
            IciHardwareCollectiveKind::ReduceScatter,
            bounds,
            &coords16,
            &vec![vec![0_u8; 68]; 16],
            ElementType::F32,
            CollectiveReductionOp::Sum,
            chunk_cfg,
        ),
        Err(LibTpuError::PipelinedLargeCollectiveChunkError(_))
    ));

    // 2. VC0 & VC1 optical stripe error propagation -> `PipelinedLargeCollectiveChunkError`
    let inputs16: Vec<Vec<u8>> = (0..16_usize)
        .map(|rank| {
            (0..64_usize)
                .flat_map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let val = (i as f32).mul_add(0.25_f32, (rank + 1) as f32);
                    val.to_le_bytes()
                })
                .collect()
        })
        .collect();
    for bad_vc in [0_u8, 1_u8] {
        let mut fault_port = FaultingStripeOcsPort {
            fail_vc: Some(bad_vc),
        };
        assert!(matches!(
            execute_pipelined_bidirectional_ocs_collective(
                &mut fault_port,
                IciHardwareCollectiveKind::AllReduce,
                bounds,
                &coords16,
                &inputs16,
                ElementType::F32,
                CollectiveReductionOp::Sum,
                chunk_cfg,
            ),
            Err(LibTpuError::PipelinedLargeCollectiveChunkError(_))
        ));
    }

    // 3. Multi-chunk `AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, and `CollectivePermute`/`RaggedAllToAll` labels
    for kind in [
        IciHardwareCollectiveKind::AllReduce,
        IciHardwareCollectiveKind::ReduceScatter,
        IciHardwareCollectiveKind::AllGather,
        IciHardwareCollectiveKind::AllToAll,
        IciHardwareCollectiveKind::CollectivePermute,
        IciHardwareCollectiveKind::RaggedAllToAll,
    ] {
        let rep = execute_pipelined_bidirectional_ocs_collective(
            &mut ocs_port,
            kind,
            bounds,
            &coords16,
            &inputs16,
            ElementType::F32,
            CollectiveReductionOp::Sum,
            chunk_cfg,
        )?;
        assert_eq!(rep.outputs.len(), 16);
        assert_eq!(rep.pipeline_chunks, 4);
        assert!(rep.vc0_clockwise_bytes > 0);
        assert!(rep.vc1_counter_clockwise_bytes > 0);
    }
    assert!(ocs_port.vc_transmitted_bytes[0] > 0);
    assert!(ocs_port.vc_transmitted_bytes[1] > 0);
    Ok(())
}

/// Verifies `HierarchicalMultiRackOcsPort` across simulated `64`-chip (`4` racks x `4` hosts x `4` chips)
/// and `256`-chip (`16` racks x `4` hosts x `4` chips) multi-rack 3D optical OCS topologies,
/// `RapidEye` Valiant non-minimal `VC3` link-fault bypass, `MegaScale` DCN failover, and
/// disconnected-partition `LibTpuError::HierarchicalMultiRackOcsRoutingError`.
#[test]
#[allow(clippy::too_many_lines)]
fn test_post_v054_phase4_multi_rack_64_and_256_chip_ocs_and_valiant_failover() -> LibTpuResult<()> {
    let runtime = HybridOpticalIciPodRuntime;
    let mut ocs_port = SimulatedOpticalOcsPodPort::new(TpuGeneration::V6e);

    // 1. Malformed rack geometry -> `HierarchicalMultiRackOcsRoutingError`
    let bad_cfg = HierarchicalMultiRackOcsConfig {
        slice_sku: String::new(),
        generation: TpuGeneration::V6e,
        rack_coordinates: Vec::new(),
        intra_host_bounds: ChipCoordinates::new(2, 2, 1),
        ocs_switch: OcsCircuitSwitchId(0),
        ocs_circuit_epoch: 1,
        collective_op: MultiHostPodCollectiveOp::AllReduce,
        elem_type: ElementType::F32,
        reduction_op: CollectiveReductionOp::Sum,
    };
    assert!(matches!(
        runtime.execute_three_tier_multi_rack_collective(&bad_cfg, &mut ocs_port, None, &[]),
        Err(LibTpuError::HierarchicalMultiRackOcsRoutingError(_))
    ));

    // 2. Healthy `64`-chip (`4` racks x `4` hosts x `4` chips) across all 4 collective ops
    let racks64 = vec![
        OcsRackCoordinate::new(0, 0, 0),
        OcsRackCoordinate::new(1, 0, 0),
        OcsRackCoordinate::new(1, 1, 0),
        OcsRackCoordinate::new(0, 1, 0),
    ];
    let chip_payload: Vec<u8> = (0..16_usize).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
    let buffers64: Vec<Vec<Vec<Vec<u8>>>> = vec![vec![vec![chip_payload.clone(); 4]; 4]; 4];

    for op in [
        MultiHostPodCollectiveOp::AllReduce,
        MultiHostPodCollectiveOp::ReduceScatter,
        MultiHostPodCollectiveOp::AllGather,
        MultiHostPodCollectiveOp::AllToAll,
    ] {
        let cfg64 = HierarchicalMultiRackOcsConfig {
            slice_sku: String::from("v6e-64"),
            generation: TpuGeneration::V6e,
            rack_coordinates: racks64.clone(),
            intra_host_bounds: ChipCoordinates::new(2, 2, 1),
            ocs_switch: OcsCircuitSwitchId(1),
            ocs_circuit_epoch: 7,
            collective_op: op,
            elem_type: ElementType::F32,
            reduction_op: CollectiveReductionOp::Sum,
        };
        let rep = runtime.execute_three_tier_multi_rack_collective(
            &cfg64,
            &mut ocs_port,
            None,
            &buffers64,
        )?;
        assert_eq!(
            rep.ring_mode,
            HierarchicalPodRingMode::MultiRack3DOcsPlusDcnHybrid
        );
        assert_eq!(
            rep.transport_selected,
            MultiHostTransportSelection::OpticalIciRdmaPrimary
        );
        assert_eq!(rep.rack_host_chip_outputs.len(), 4);
        if op == MultiHostPodCollectiveOp::AllReduce {
            let &[b0, b1, b2, b3] = rep
                .rack_host_chip_outputs
                .first()
                .and_then(|r| r.first())
                .and_then(|h| h.first())
                .and_then(|c| c.first_chunk::<4>())
                .unwrap_or(&[0; 4]);
            assert!((f32::from_le_bytes([b0, b1, b2, b3]) - 64.0_f32).abs() < 1.0e-4);
        }
    }

    // 3. `256`-chip (`16` racks x `4` hosts x `4` chips) with `RapidEye` LOS on Port 0 -> Valiant `VC3` bypass!
    let racks256: Vec<OcsRackCoordinate> = (0..16_u16)
        .map(|i| OcsRackCoordinate::new(i % 4, (i / 4) % 2, i / 8))
        .collect();
    let buffers256: Vec<Vec<Vec<Vec<u8>>>> = vec![vec![vec![chip_payload; 4]; 4]; 16];
    ocs_port.inject_pcs_override(
        ChipCoordinates::new(0, 0, 0),
        IciPortId(0),
        OpticalPcsLockFlags::empty(),
    );
    let cfg256 = HierarchicalMultiRackOcsConfig {
        slice_sku: String::from("v6e-256"),
        generation: TpuGeneration::V6e,
        rack_coordinates: racks256,
        intra_host_bounds: ChipCoordinates::new(2, 2, 1),
        ocs_switch: OcsCircuitSwitchId(2),
        ocs_circuit_epoch: 11,
        collective_op: MultiHostPodCollectiveOp::AllReduce,
        elem_type: ElementType::F32,
        reduction_op: CollectiveReductionOp::Sum,
    };
    let rep256 = runtime.execute_three_tier_multi_rack_collective(
        &cfg256,
        &mut ocs_port,
        None,
        &buffers256,
    )?;
    assert_eq!(rep256.valiant_bypass_routes, 1);
    assert!(rep256.rapideye_digest_event.is_some());
    assert!(matches!(
        rep256.transport_selected,
        MultiHostTransportSelection::OpticalIciBfsRerouted { rerouted_links: 1 }
    ));
    let &[r0, r1, r2, r3] = rep256
        .rack_host_chip_outputs
        .first()
        .and_then(|r| r.first())
        .and_then(|h| h.first())
        .and_then(|c| c.first_chunk::<4>())
        .unwrap_or(&[0; 4]);
    assert!((f32::from_le_bytes([r0, r1, r2, r3]) - 256.0_f32).abs() < 1.0e-3);

    // 4. Sever both Port 0 and backup Port 2:
    //    - Without `dcn_fallback` -> `HierarchicalMultiRackOcsRoutingError`
    //    - With `MegaScaleMultiSocketTransport` -> seamless `MegaScaleDcnFallback` across all 4 ops!
    ocs_port.inject_pcs_override(
        ChipCoordinates::new(0, 0, 0),
        IciPortId(2),
        OpticalPcsLockFlags::empty(),
    );
    assert!(matches!(
        runtime.execute_three_tier_multi_rack_collective(&cfg256, &mut ocs_port, None, &buffers256),
        Err(LibTpuError::HierarchicalMultiRackOcsRoutingError(_))
    ));

    let dcn_tx =
        MegaScaleMultiSocketTransport::new(4, false, MegascaleCongestionController::default());
    for op in [
        MultiHostPodCollectiveOp::AllReduce,
        MultiHostPodCollectiveOp::ReduceScatter,
        MultiHostPodCollectiveOp::AllGather,
        MultiHostPodCollectiveOp::AllToAll,
    ] {
        let mut cfg_dcn = cfg256.clone();
        cfg_dcn.rack_coordinates = racks64.clone();
        cfg_dcn.collective_op = op;
        let rep_dcn = runtime.execute_three_tier_multi_rack_collective(
            &cfg_dcn,
            &mut ocs_port,
            Some(&dcn_tx),
            &buffers64,
        )?;
        assert!(matches!(
            rep_dcn.transport_selected,
            MultiHostTransportSelection::MegaScaleDcnFallback { .. }
        ));
        assert!(rep_dcn.rapideye_digest_event.is_some());
    }
    Ok(())
}
