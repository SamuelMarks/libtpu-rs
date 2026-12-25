//! Multi-rack (`64`–`8,960`-chip) 3D twisted-torus optical OCS + `MegaScale` DCN hybrid
//! collective coordinator ([`HierarchicalMultiRackOcsPort`], `Phase 4` §7.3).
//!
//! Executes 3-tier hierarchical `AllReduce`, `ReduceScatter`, `AllGather`, and `AllToAll`:
//! - **Tier 1**: Intra-host on-die `ICI` (`4`–`8` chips per host),
//! - **Tier 2**: Intra-cube `4x4x4` (`64`-chip) wraparound optical OCS 3D twisted-torus rings
//!   ([`crate::types::OcsRackCoordinate`]),
//! - **Tier 3**: Inter-rack reconfigurable optical OCS / `MegaScale` multi-rail DCN, with dynamic
//!   `RapidEye` LOS/FEC BFS/Valiant non-minimal link-fault bypass (`< 500 us` failover).

use crate::distributed::ici::{
    IciCollectiveAlgorithm, IciCollectiveEngine, OpticalOcsPodTransportPort,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::OpticalPcsLockFlags;
use crate::proto::DeviceDebugEventProto;
use crate::types::{
    ChipCoordinates, CollectiveReductionOp, ElementType, HierarchicalPodRingMode, HostId,
    IciPortId, MultiSlicePodCoordinate, OcsCircuitSwitchId, OcsRackCoordinate, SliceId,
    TpuGeneration, VirtualChannelId,
};

use super::{
    HierarchicalDcnIciRuntime, HybridOpticalIciPodRuntime, MegaScaleMultiSocketTransport,
    MultiHostPodCollectiveOp, MultiHostTransportSelection,
};

/// Configuration for a `64`–`8,960`-chip 3-tier multi-rack optical OCS + DCN collective
/// (`HierarchicalMultiRackOcsConfig`).
#[derive(Debug, Clone)]
pub struct HierarchicalMultiRackOcsConfig {
    /// Cloud TPU multi-rack pod slice SKU (e.g. `"v4-64"`, `"v5p-256"`, `"v6e-256"`).
    pub slice_sku: String,
    /// Target Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Ordered 3D physical rack coordinates (`len == rack_count`).
    pub rack_coordinates: Vec<OcsRackCoordinate>,
    /// Intra-host sub-mesh dimensions `(hx, hy, hz)` (`4` or `8` chips/host).
    pub intra_host_bounds: ChipCoordinates,
    /// Controlling [`OcsCircuitSwitchId`].
    pub ocs_switch: OcsCircuitSwitchId,
    /// Monotonic optical circuit reconfiguration epoch.
    pub ocs_circuit_epoch: u64,
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    pub collective_op: MultiHostPodCollectiveOp,
    /// Tensor [`ElementType`].
    pub elem_type: ElementType,
    /// [`CollectiveReductionOp`] combiner for `AllReduce` / `ReduceScatter`.
    pub reduction_op: CollectiveReductionOp,
}

/// Telemetry and `[rack][host][chip]` outputs from [`HierarchicalMultiRackOcsPort`]
/// (`HierarchicalMultiRackOcsReport`).
#[derive(Debug, Clone, PartialEq)]
pub struct HierarchicalMultiRackOcsReport {
    /// Selected [`HierarchicalPodRingMode`] (`MultiRack3DOcsPlusDcnHybrid` for `>= 64` chips / `> 1` rack).
    pub ring_mode: HierarchicalPodRingMode,
    /// Active transport selection (`OpticalIciRdmaPrimary`, `OpticalIciBfsRerouted`, or `MegaScaleDcnFallback`).
    pub transport_selected: MultiHostTransportSelection,
    /// Number of dynamic BFS / Valiant optical link-fault bypass routes activated (`VC3`).
    pub valiant_bypass_routes: usize,
    /// Synthesized `RapidEye` `MegascaleErrorDigestEvent` when optical LOS/FEC degradation occurred.
    pub rapideye_digest_event: Option<DeviceDebugEventProto>,
    /// Resulting `[rack_idx][host_idx][chip_idx]` output tensor byte buffers.
    pub rack_host_chip_outputs: Vec<Vec<Vec<Vec<u8>>>>,
}

/// Dependency-injected 3-tier (`ICI` + `3D` Optical OCS + `MegaScale` DCN) multi-rack collective port
/// (`HierarchicalMultiRackOcsPort`).
pub trait HierarchicalMultiRackOcsPort {
    /// Executes a 3-tier hierarchical collective across `racks_hosts_chips` (`[rack][host][chip]`)
    /// with dynamic `RapidEye` BFS/Valiant optical link-fault bypass and optional DCN failover.
    ///
    /// # Arguments
    ///
    /// * `cfg` - [`HierarchicalMultiRackOcsConfig`] pod topology and collective metadata.
    /// * `ocs_port` - Hardware or simulated [`OpticalOcsPodTransportPort`].
    /// * `dcn_fallback` - Optional multi-rail `MegaScale` DCN transport for inter-rack / partitioned failover.
    /// * `racks_hosts_chips` - Nested `[rack_idx][host_idx][chip_idx]` input tensor byte buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HierarchicalMultiRackOcsRoutingError`] if rack/host/chip dimensions
    /// are empty/non-uniform or if optical OCS links partition the multi-rack fabric without `dcn_fallback`.
    fn execute_three_tier_multi_rack_collective(
        &self,
        cfg: &HierarchicalMultiRackOcsConfig,
        ocs_port: &mut dyn OpticalOcsPodTransportPort,
        dcn_fallback: Option<&MegaScaleMultiSocketTransport>,
        racks_hosts_chips: &[Vec<Vec<Vec<u8>>>],
    ) -> LibTpuResult<HierarchicalMultiRackOcsReport>;
}

impl HierarchicalMultiRackOcsPort for HybridOpticalIciPodRuntime {
    #[allow(clippy::too_many_lines)]
    fn execute_three_tier_multi_rack_collective(
        &self,
        cfg: &HierarchicalMultiRackOcsConfig,
        ocs_port: &mut dyn OpticalOcsPodTransportPort,
        dcn_fallback: Option<&MegaScaleMultiSocketTransport>,
        racks_hosts_chips: &[Vec<Vec<Vec<u8>>>],
    ) -> LibTpuResult<HierarchicalMultiRackOcsReport> {
        let rack_count = racks_hosts_chips.len();
        let hosts_per_rack = racks_hosts_chips.first().map_or(0, Vec::len);
        let chips_per_host = racks_hosts_chips
            .first()
            .and_then(|r| r.first())
            .map_or(0, Vec::len);
        let rack_u32 = u32::try_from(rack_count).unwrap_or(0);
        let host_u32 = u32::try_from(rack_count.saturating_mul(hosts_per_rack)).unwrap_or(0);
        let chip_u32 = host_u32.saturating_mul(u32::try_from(chips_per_host).unwrap_or(0));

        let geometry_valid = !cfg.slice_sku.trim().is_empty()
            && rack_count > 0
            && cfg.rack_coordinates.len() == rack_count
            && hosts_per_rack > 0
            && chips_per_host > 0
            && racks_hosts_chips
                .iter()
                .all(|r| r.len() == hosts_per_rack && r.iter().all(|h| h.len() == chips_per_host));
        if !geometry_valid {
            return Err(LibTpuError::hierarchical_multi_rack_ocs_routing_error(
                cfg.slice_sku.clone(),
                rack_u32,
                host_u32,
                chip_u32,
                cfg.ocs_circuit_epoch,
                String::from(
                    "Invalid or non-uniform [rack][host][chip] topology in multi-rack OCS collective",
                ),
            ));
        }

        let ring_mode = HierarchicalPodRingMode::select_for_topology(chip_u32, rack_u32);
        let req_pcs = OpticalPcsLockFlags::PCS_ALIGNED
            | OpticalPcsLockFlags::LANE_DESKEWED
            | OpticalPcsLockFlags::CREDIT_READY;

        // Tier-2 / Tier-3 optical OCS rack ring health probe + Valiant non-minimal `VC3` bypass
        let mut valiant_bypass_routes = 0_usize;
        let mut partitioned_racks = false;
        let mut degraded_causes: Vec<String> = Vec::new();

        for (r_idx, &src_rack) in cfg.rack_coordinates.iter().enumerate() {
            let dst_rack = cfg
                .rack_coordinates
                .get((r_idx + 1) % rack_count)
                .copied()
                .unwrap_or(src_rack);
            let src_coord = MultiSlicePodCoordinate::new(
                SliceId(u32::try_from(r_idx).unwrap_or(0)),
                HostId(u32::try_from(r_idx * hosts_per_rack).unwrap_or(0)),
                ChipCoordinates::new(
                    u32::from(src_rack.rack_x),
                    u32::from(src_rack.rack_y),
                    u32::from(src_rack.rack_z),
                ),
            );
            let dst_coord = MultiSlicePodCoordinate::new(
                SliceId(u32::try_from((r_idx + 1) % rack_count).unwrap_or(0)),
                HostId(u32::try_from(((r_idx + 1) % rack_count) * hosts_per_rack).unwrap_or(0)),
                ChipCoordinates::new(
                    u32::from(dst_rack.rack_x),
                    u32::from(dst_rack.rack_y),
                    u32::from(dst_rack.rack_z),
                ),
            );
            let primary_pcs =
                ocs_port.query_ocs_wrap_link_pcs_status(cfg.ocs_switch, src_coord, IciPortId(0))?;
            let primary_healthy = primary_pcs.contains(req_pcs) && !primary_pcs.has_fault();
            let sample_bytes = racks_hosts_chips
                .get(r_idx)
                .and_then(|r| r.first())
                .and_then(|h| h.first())
                .map_or(&[][..], Vec::as_slice);

            if primary_healthy {
                let _ = ocs_port.transmit_vc_credit_rdma_stripe(
                    src_coord,
                    dst_coord,
                    VirtualChannelId(0),
                    sample_bytes,
                )?;
            } else {
                degraded_causes.push(format!(
                    "rack={src_rack}->{} port=0 pcs={:#x}",
                    dst_rack,
                    primary_pcs.bits()
                ));
                // Probe Valiant non-minimal orthogonal optical port (`IciPortId(2)` / `+Y`) on `VC3`.
                let backup_pcs = ocs_port.query_ocs_wrap_link_pcs_status(
                    cfg.ocs_switch,
                    src_coord,
                    IciPortId(2),
                )?;
                if backup_pcs.contains(req_pcs) && !backup_pcs.has_fault() {
                    let _ = ocs_port.reconfigure_ocs_wrap_bypass(
                        cfg.ocs_switch,
                        src_coord.torus_xyz,
                        dst_coord.torus_xyz,
                        VirtualChannelId(3),
                    )?;
                    let _ = ocs_port.transmit_vc_credit_rdma_stripe(
                        src_coord,
                        dst_coord,
                        VirtualChannelId(3),
                        sample_bytes,
                    )?;
                    valiant_bypass_routes = valiant_bypass_routes.saturating_add(1);
                } else {
                    partitioned_racks = true;
                }
            }
        }

        let rapideye_digest_event = (!degraded_causes.is_empty()).then(|| {
            crate::runtime_state::build_megascale_error_digest_event_with_cause(
                "MULTI_RACK_OPTICAL_OCS_RAPIDEYE_FAILOVER",
                &degraded_causes.join("; "),
            )
        });

        let flat_hosts: Vec<Vec<Vec<u8>>> = racks_hosts_chips
            .iter()
            .flat_map(|r| r.iter().cloned())
            .collect();

        if partitioned_racks {
            let Some(dcn_tx) = dcn_fallback else {
                return Err(LibTpuError::hierarchical_multi_rack_ocs_routing_error(
                    cfg.slice_sku.clone(),
                    rack_u32,
                    host_u32,
                    chip_u32,
                    cfg.ocs_circuit_epoch,
                    format!(
                        "Multi-rack 3D optical OCS partition ({}) with DCN fallback disabled",
                        degraded_causes.join("; ")
                    ),
                ));
            };
            let dcn_host_outs = match cfg.collective_op {
                MultiHostPodCollectiveOp::AllReduce => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
                        dcn_tx,
                        cfg.intra_host_bounds,
                        &flat_hosts,
                        cfg.elem_type,
                        cfg.reduction_op,
                    )?
                    .0
                }
                MultiHostPodCollectiveOp::ReduceScatter => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_reduce_scatter(
                        dcn_tx,
                        cfg.intra_host_bounds,
                        &flat_hosts,
                        cfg.elem_type,
                        cfg.reduction_op,
                    )?
                }
                MultiHostPodCollectiveOp::AllGather => {
                    HierarchicalDcnIciRuntime::execute_hierarchical_all_gather(
                        dcn_tx,
                        cfg.intra_host_bounds,
                        &flat_hosts,
                        cfg.elem_type,
                    )?
                }
                MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                    let mut staged = Vec::with_capacity(flat_hosts.len() * chips_per_host);
                    for (h_idx, host_chips) in flat_hosts.iter().enumerate() {
                        for (c_idx, buf) in host_chips.iter().enumerate() {
                            staged.push(dcn_tx.striped_send_receive(
                                &format!("mrack_a2a_e{}_h{h_idx}_c{c_idx}", cfg.ocs_circuit_epoch),
                                i32::try_from(h_idx).unwrap_or(0),
                                i32::try_from(c_idx).unwrap_or(0),
                                buf,
                            )?);
                        }
                    }
                    IciCollectiveEngine::execute_all_to_all_typed(&staged, cfg.elem_type)
                        .chunks(chips_per_host)
                        .map(<[Vec<u8>]>::to_vec)
                        .collect()
                }
            };
            let rack_host_chip_outputs = dcn_host_outs
                .chunks(hosts_per_rack)
                .map(<[Vec<Vec<u8>>]>::to_vec)
                .collect();
            return Ok(HierarchicalMultiRackOcsReport {
                ring_mode,
                transport_selected: MultiHostTransportSelection::MegaScaleDcnFallback {
                    rerouted_links: degraded_causes.len().max(1),
                },
                valiant_bypass_routes,
                rapideye_digest_event,
                rack_host_chip_outputs,
            });
        }

        // 3-Tier Optical OCS execution:
        // Tier 1 (Intra-host ICI) -> Tier 2 (Intra-rack 3D OCS cube) -> Tier 3 (Inter-rack OCS torus)
        let flat_chips: Vec<Vec<u8>> = flat_hosts.iter().flat_map(|h| h.iter().cloned()).collect();
        let flat_chip_outs = match cfg.collective_op {
            MultiHostPodCollectiveOp::AllReduce => {
                // Tier 1: Intra-host reduction -> Tier 2: Intra-rack reduction -> Tier 3: Inter-rack reduction -> Broadcast
                let mut rack_leaders = Vec::with_capacity(rack_count);
                for rack_hosts in racks_hosts_chips {
                    let mut host_leaders = Vec::with_capacity(hosts_per_rack);
                    for host_chips in rack_hosts {
                        let (h_red, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                            IciCollectiveAlgorithm::MeshTorus2d3d,
                            cfg.intra_host_bounds,
                            host_chips,
                            cfg.elem_type,
                            cfg.reduction_op,
                        );
                        host_leaders.push(h_red.into_iter().next().unwrap_or_default());
                    }
                    let (r_red, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                        IciCollectiveAlgorithm::MultiRing,
                        ChipCoordinates::new(u32::try_from(hosts_per_rack).unwrap_or(1), 1, 1),
                        &host_leaders,
                        cfg.elem_type,
                        cfg.reduction_op,
                    );
                    rack_leaders.push(r_red.into_iter().next().unwrap_or_default());
                }
                let (global_red, _) = IciCollectiveEngine::execute_all_reduce_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    ChipCoordinates::new(rack_u32, 1, 1),
                    &rack_leaders,
                    cfg.elem_type,
                    cfg.reduction_op,
                );
                let root = global_red.into_iter().next().unwrap_or_default();
                vec![root; flat_chips.len()]
            }
            MultiHostPodCollectiveOp::ReduceScatter => {
                IciCollectiveEngine::execute_reduce_scatter_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    ChipCoordinates::new(chip_u32, 1, 1),
                    &flat_chips,
                    cfg.elem_type,
                    cfg.reduction_op,
                )
                .0
            }
            MultiHostPodCollectiveOp::AllGather => {
                IciCollectiveEngine::execute_all_gather_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    ChipCoordinates::new(chip_u32, 1, 1),
                    &flat_chips,
                    cfg.elem_type,
                )
                .0
            }
            MultiHostPodCollectiveOp::AllToAll | MultiHostPodCollectiveOp::RaggedAllToAll => {
                IciCollectiveEngine::execute_all_to_all_typed(&flat_chips, cfg.elem_type)
            }
        };

        let host_grouped: Vec<Vec<Vec<u8>>> = flat_chip_outs
            .chunks(chips_per_host)
            .map(<[Vec<u8>]>::to_vec)
            .collect();
        let rack_host_chip_outputs = host_grouped
            .chunks(hosts_per_rack)
            .map(<[Vec<Vec<u8>>]>::to_vec)
            .collect();
        let transport_selected = if valiant_bypass_routes > 0 {
            MultiHostTransportSelection::OpticalIciBfsRerouted {
                rerouted_links: valiant_bypass_routes,
            }
        } else {
            MultiHostTransportSelection::OpticalIciRdmaPrimary
        };

        Ok(HierarchicalMultiRackOcsReport {
            ring_mode,
            transport_selected,
            valiant_bypass_routes,
            rapideye_digest_event,
            rack_host_chip_outputs,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `HierarchicalMultiRackOcsPort` topology validation and backup PCS fault paths.

    use super::*;
    use crate::distributed::ici::SimulatedOpticalOcsPodPort;

    /// Builds a baseline `HierarchicalMultiRackOcsConfig` with `rack_coords`.
    ///
    /// # Arguments
    ///
    /// * `rack_coords` - Physical `OcsRackCoordinate` vector for the test topology.
    fn sample_multi_rack_cfg(
        rack_coords: Vec<OcsRackCoordinate>,
    ) -> HierarchicalMultiRackOcsConfig {
        HierarchicalMultiRackOcsConfig {
            slice_sku: String::from("v5p-64"),
            generation: TpuGeneration::V5p,
            rack_coordinates: rack_coords,
            intra_host_bounds: ChipCoordinates::new(2, 2, 1),
            ocs_switch: OcsCircuitSwitchId(0),
            ocs_circuit_epoch: 1,
            collective_op: MultiHostPodCollectiveOp::AllReduce,
            elem_type: ElementType::F32,
            reduction_op: CollectiveReductionOp::Sum,
        }
    }

    /// Verifies every `[rack][host][chip]` geometry validation guard and backup PCS `has_fault` partition branch.
    #[test]
    fn test_multi_rack_ocs_geometry_and_backup_pcs_fault_guards() {
        let runtime = HybridOpticalIciPodRuntime;
        let mut ocs_port = SimulatedOpticalOcsPodPort::new(TpuGeneration::V5p);
        let r0 = OcsRackCoordinate::new(0, 0, 0);
        let r1 = OcsRackCoordinate::new(1, 0, 0);

        // `rack_count > 0` false
        let cfg_empty = sample_multi_rack_cfg(Vec::new());
        assert!(
            runtime
                .execute_three_tier_multi_rack_collective(&cfg_empty, &mut ocs_port, None, &[])
                .is_err()
        );

        // `cfg.rack_coordinates.len() == rack_count` false
        let one_rack_buf = [vec![vec![vec![0_u8; 4]]]];
        assert!(
            runtime
                .execute_three_tier_multi_rack_collective(
                    &cfg_empty,
                    &mut ocs_port,
                    None,
                    &one_rack_buf
                )
                .is_err()
        );

        // `hosts_per_rack > 0` false
        let cfg_one = sample_multi_rack_cfg(vec![r0]);
        let empty_hosts = [Vec::<Vec<Vec<u8>>>::new()];
        assert!(
            runtime
                .execute_three_tier_multi_rack_collective(
                    &cfg_one,
                    &mut ocs_port,
                    None,
                    &empty_hosts
                )
                .is_err()
        );

        // `chips_per_host > 0` false
        let empty_chips = [vec![Vec::<Vec<u8>>::new()]];
        assert!(
            runtime
                .execute_three_tier_multi_rack_collective(
                    &cfg_one,
                    &mut ocs_port,
                    None,
                    &empty_chips
                )
                .is_err()
        );

        // `r.len() == hosts_per_rack` false across racks
        let cfg_two = sample_multi_rack_cfg(vec![r0, r1]);
        let mismatched_hosts = [vec![vec![vec![0_u8; 4]]], Vec::new()];
        assert!(
            runtime
                .execute_three_tier_multi_rack_collective(
                    &cfg_two,
                    &mut ocs_port,
                    None,
                    &mismatched_hosts
                )
                .is_err()
        );

        // `h.len() == chips_per_host` false within a rack
        let mismatched_chips = [vec![vec![vec![0_u8; 4]], Vec::new()]];
        assert!(
            runtime
                .execute_three_tier_multi_rack_collective(
                    &cfg_one,
                    &mut ocs_port,
                    None,
                    &mismatched_chips
                )
                .is_err()
        );

        // Primary port faulted AND backup port (`IciPortId(2)`) has `req_pcs | LINK_FAULT`
        // (`backup_pcs.contains(req_pcs)` true && `!backup_pcs.has_fault()` false -> `partitioned_racks = true`)
        ocs_port.inject_pcs_override(
            ChipCoordinates::new(0, 0, 0),
            IciPortId(0),
            OpticalPcsLockFlags::LINK_FAULT,
        );
        ocs_port.inject_pcs_override(
            ChipCoordinates::new(0, 0, 0),
            IciPortId(2),
            OpticalPcsLockFlags::required_ready_mask() | OpticalPcsLockFlags::LINK_FAULT,
        );
        let two_rack_bufs = [vec![vec![vec![0_u8; 4]]], vec![vec![vec![0_u8; 4]]]];
        assert!(
            runtime
                .execute_three_tier_multi_rack_collective(
                    &cfg_two,
                    &mut ocs_port,
                    None,
                    &two_rack_bufs
                )
                .is_err()
        );
    }
}
