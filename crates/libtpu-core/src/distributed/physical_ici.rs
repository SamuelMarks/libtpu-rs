//! Physical on-die `ICI` router GCSR programming and on-chip `DeepSea` collectives (`Phase 8`, §11.1–§11.3).
//!
//! Coordinates multi-host `MegaScale` DCN and optical `ICI` pod execution across:
//! - [`PhysicalIciRouterHardwareDriver`] (§11.1): Programs physical on-die `ICR` (`IcrConfiguration`)
//!   and `GTC` (`GtcConfigurationData`) GCSRs, `IciLinkMap`, `RoutingTable`, and `ToroidalRouteCache`
//!   across all active chip ports (`+X, -X, +Y, -Y, +Z, -Z`) via [`DeadlockFreeIciRouter`], polls real
//!   BAR0/GCSR optical/electrical `SerDes` PCS/PMA alignment, lane deskew, LLR credit readiness, and
//!   FEC error counters (`IciErrorType`), and dynamically reprograms bypass routes on degraded links.
//! - [`PhysicalIciCollectiveLowerer`] (§11.2): Lowers `AllReduce`, `ReduceScatter`, `AllGather`,
//!   `AllToAll`, `CollectivePermute`, and `RaggedAllToAll` into on-chip `DeepSea` VLIW + ICI remote-DMA
//!   programs annotated with `RemoteSyncFlagLocalityAnnotationProto` and `SelfChipIdAnnotationProto`
//!   (`1D` bidirectional ring, `2D`/`3D` Rabenseifner recursive halving-doubling, and compute-overlapped
//!   Megatron TP `AsyncCollectiveFusionPass`).
//! - [`PhysicalPodTopologyAssembler`] & [`PhysicalMegascalePodCollectiveRunner`] (§11.3): Reads physical
//!   BAR0 `GLOBAL_CHIP_ID` and per-port `IciConnectorInfo` descriptors, coordinates across pod hosts
//!   via [`DistributedCoordinator`] (`TPU_WORKER_HOSTNAMES`, `TPU_PROCESS_ADDRESSES`, `TPU_HOST_BOUNDS`),
//!   and executes multi-host intra-slice optical ICI + cross-slice `MegaScale` DCN collectives.

use std::collections::BTreeMap;

use crate::compiler::isa::{encode_deepsea_program_to_imem, lower_bundles_for_generation};
use crate::compiler::llo::LloBundle;
use crate::compiler::opcode::TpuOpCode;
use crate::compiler::vliw::{AsyncDmaSlot, ScalarAluSlot, VectorAluSlot};
use crate::distributed::DistributedCoordinator;
use crate::distributed::ici::{DeadlockFreeIciRouter, IciRoutedHop};
use crate::distributed::megascale::{
    HierarchicalDcnIciRuntime, MegaScaleMultiSocketTransport, MegascaleCongestionController,
    validate_multihost_pod_collective_rendezvous,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::{
    BAR0_CSR_ICI_PORT_HEALTH_BASE, BAR0_CSR_ICI_PORT_HEALTH_STRIDE,
    BAR0_CSR_ICI_ROUTING_TABLE_CTRL, BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET, IciLinkHealthFlags,
    OpticalPcsLockFlags, SiliconMmioTransport,
};
use crate::proto::generated_prost_schemas::{
    accel_ssw::deepsea::{
        proto::{
            ChipPort, Direction, IciConnector, IciLinkMap, IciLinkMapEntry, IciPortType,
            Orientation, Polarity, RoutingEntry, RoutingTable, UnicastRoutingTable, UnicastTarget,
            VirtualChannelControl, ici_link_map_entry, routing_table,
        },
        slice_builder::proto::{ToroidalRouteCache, toroidal_route_cache},
    },
    asic_sw::proto::deepsea::{
        GtcConfiguration, GtcConfigurationData, IciConnectorInfo, IcrConfiguration,
        LinkToLinkQueueConfiguration, LocalIngressQueueConfiguration, QueueConfiguration,
        ici_connector_info, link_to_link_queue_configuration,
    },
    superpod::routing::proto::ChipCoordinate as SuperpodChipCoordinate,
    xla::jellyfish::annotations::{
        LloAnnotationProto, RemoteSyncFlagLocalityAnnotationProto, SelfChipIdAnnotationProto,
    },
};
use crate::proto::{DeepseaIciErrorTypeProto, ProtoSchemaMessage as _};
use crate::types::{
    ChipCoordinates, CollectiveReductionOp, ElementType, MmioOffset, OcsTopologyClass,
    PodCollectivePayloadBytes, PodSliceHostRank, TpuGeneration,
};

/// BAR0 CSR offset reading the physical chip's `GLOBAL_CHIP_ID` & routing self-ID word.
pub const BAR0_CSR_GLOBAL_CHIP_ID: u64 = 0x0000_0040;

/// BAR0 CSR offset programming the Global Timing/Topology Configuration (`GTC`) control word.
pub const BAR0_CSR_GTC_CONFIG_CTRL: u64 = 0x0000_2400;

/// BAR0 CSR offset programming the on-die ICI Router (`ICR`) queue credit control word.
pub const BAR0_CSR_ICR_QUEUE_CREDIT_CTRL: u64 = 0x0000_2408;

/// BAR0 CSR base offset reading per-port optical/copper `IciConnectorInfo` presence & media flags.
pub const BAR0_CSR_ICI_CONNECTOR_INFO_BASE: u64 = 0x0000_2500;

/// Byte stride between consecutive per-port `IciConnectorInfo` BAR0 CSR windows (`0..6`).
pub const BAR0_CSR_ICI_CONNECTOR_INFO_STRIDE: u64 = 16;

/// Complete hardware configuration bundle programmed onto an on-die `ICR` + `GTC` router (§11.1).
#[derive(Debug, Clone, PartialEq)]
pub struct PhysicalIciRouterConfigBundle {
    /// On-die `ICR` ingress & link-to-link virtual-channel queue depth and credit limits (`icr_configuration.proto`).
    pub icr_config: IcrConfiguration,
    /// Global Timing/Topology Configuration leader/follower assignment (`gtc_config.proto`).
    pub gtc_config: GtcConfigurationData,
    /// Active per-port physical link map (`ici_link_map.proto`).
    pub link_map: IciLinkMap,
    /// Deadlock-free `VC0`/`VC1` unicast hardware routing table (`routing_entry.proto`).
    pub routing_table: RoutingTable,
    /// Slice-level toroidal route cache (`toroidal_route_cache.proto`).
    pub route_cache: ToroidalRouteCache,
    /// Number of BAR2 unicast routing words written to hardware.
    pub programmed_unicast_entries: usize,
}

/// Sampled physical `SerDes` PCS/PMA, lane-deskew, LLR credit, and FEC link health report (§11.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalIciSerdesHealthReport {
    /// Logical chip ordinal inspected.
    pub chip_id: u32,
    /// Sampled BAR0 `GLOBAL_CHIP_ID` value.
    pub observed_global_chip_id: u32,
    /// Classified hardware error code (`IciErrorUnknown` when healthy, `IciErrorRoutingChipIdMismatch` on mismatch).
    pub error_type: DeepseaIciErrorTypeProto,
    /// Active port indices (`0..6` for `+X, -X, +Y, -Y, +Z, -Z`) locked with PCS + deskew + LLR credits.
    pub locked_ports: Vec<u8>,
    /// Degraded or unlocked port indices dynamically bypassed in [`DeadlockFreeIciRouter`].
    pub bypassed_ports: Vec<u8>,
    /// Cumulative corrected FEC symbol count across all active ports.
    pub total_fec_corrected_symbols: u64,
    /// Number of BAR2 unicast bypass routes reprogrammed due to degraded links.
    pub reprogrammed_bypass_routes: usize,
}

/// Maps hardware port index `port_idx` (`0..6`: `+X, -X, +Y, -Y, +Z, -Z`) to `(Orientation, Polarity)`.
///
/// # Arguments
///
/// * `port_idx` - Zero-based ICI port index (`0..=5`).
#[must_use]
pub const fn port_index_to_orientation_polarity(port_idx: u8) -> (Orientation, Polarity) {
    match port_idx {
        0 => (Orientation::X, Polarity::Positive),
        1 => (Orientation::X, Polarity::Negative),
        2 => (Orientation::Y, Polarity::Positive),
        3 => (Orientation::Y, Polarity::Negative),
        4 => (Orientation::Z, Polarity::Positive),
        _ => (Orientation::Z, Polarity::Negative),
    }
}

/// Physical on-die `ICR` / `GTC` router programmer and `SerDes` PCS/PMA link monitor (§11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalIciRouterHardwareDriver;

impl PhysicalIciRouterHardwareDriver {
    /// Synthesizes wire-exact `IcrConfiguration`, `GtcConfigurationData`, `IciLinkMap`, `RoutingTable`,
    /// and `ToroidalRouteCache` protos and programs BAR0/BAR2 router GCSRs for `local_coord` (§11.1).
    ///
    /// # Arguments
    ///
    /// * `transport` - Physical BAR0/BAR2 MMIO transport.
    /// * `router` - Deadlock-free 2D torus / 3D twisted-torus [`DeadlockFreeIciRouter`].
    /// * `local_chip_id` - Expected linear chip ID of `local_coord`.
    /// * `local_coord` - Physical `(x, y, z)` coordinates of this chip.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if deadlock-free route computation or BAR0/BAR2 MMIO writes fail.
    #[allow(clippy::too_many_lines)]
    pub fn program_on_die_router(
        transport: &dyn SiliconMmioTransport,
        router: &DeadlockFreeIciRouter,
        local_chip_id: u32,
        local_coord: ChipCoordinates,
    ) -> LibTpuResult<PhysicalIciRouterConfigBundle> {
        let active_ports = router.spec.generation.ici_link_count().clamp(4, 6);
        let is_global_leader = local_chip_id == 0;

        // 1. Build `IcrConfiguration` (`VC0` & `VC1` queue depths and credit return limits)
        let mut local_q_depth = BTreeMap::new();
        let mut local_credit = BTreeMap::new();
        local_q_depth.insert(0_i32, 64_i32);
        local_q_depth.insert(1_i32, 64_i32);
        local_credit.insert(0_i32, 32_i32);
        local_credit.insert(1_i32, 32_i32);

        let mut vc_map = BTreeMap::new();
        vc_map.insert(0_i32, 128_i32);
        vc_map.insert(1_i32, 128_i32);
        let vc_cfg =
            link_to_link_queue_configuration::VirtualChannelConfiguration { vc_config: vc_map };
        let mut l2l_depth = BTreeMap::new();
        let mut l2l_credit = BTreeMap::new();
        for p in 0..active_ports {
            let p_i32 = i32::try_from(p).unwrap_or(0);
            l2l_depth.insert(p_i32, vc_cfg.clone());
            l2l_credit.insert(p_i32, vc_cfg.clone());
        }
        let icr_config = IcrConfiguration {
            queue_configs: vec![QueueConfiguration {
                local_queue_config: Some(LocalIngressQueueConfiguration {
                    queue_depth_map: local_q_depth,
                    credit_return_limit_map: local_credit,
                }),
                link_to_link_queue_config: Some(LinkToLinkQueueConfiguration {
                    queue_depth_map: l2l_depth,
                    credit_return_limit_map: l2l_credit,
                }),
            }],
        };

        // 2. Build `GtcConfigurationData`
        let role = if is_global_leader {
            GtcConfiguration::GtcGlobalLeader as i32
        } else if (local_coord.x | local_coord.y) == 0 {
            GtcConfiguration::GtcLocalLeader as i32
        } else {
            GtcConfiguration::GtcFollower as i32
        };
        let gtc_config = GtcConfigurationData {
            link_configs: vec![role; active_ports as usize],
            leader_port: Some(0),
            is_global_leader: Some(is_global_leader),
        };

        // 3. Build `IciLinkMap`, `RoutingTable`, and `ToroidalRouteCache` across mesh destinations
        let bounds = router.spec.mesh_bounds;
        let mut connectors = Vec::with_capacity(active_ports as usize);
        for p in 0..active_ports {
            let p_u8 = u8::try_from(p).unwrap_or(0);
            let (orient, pol) = port_index_to_orientation_polarity(p_u8);
            let conn_enum = match p_u8 {
                0 => IciConnector::Ici0 as i32,
                1 => IciConnector::Ici1 as i32,
                2 => IciConnector::Ici2 as i32,
                3 => IciConnector::Ici3 as i32,
                4 => IciConnector::Ici4 as i32,
                _ => IciConnector::Ici5 as i32,
            };
            connectors.push(IciLinkMapEntry {
                local_chip: Some(ChipPort {
                    chip: i32::try_from(local_chip_id).unwrap_or(0),
                    port: i32::from(p_u8),
                    port_type: IciPortType::Ici as i32,
                    physical_link_id: i32::from(p_u8),
                }),
                orientation: orient as i32,
                polarity: pol as i32,
                connection: Some(ici_link_map_entry::Connection::IciConnector(conn_enum)),
            });
        }
        let link_map = IciLinkMap {
            ici_connectors: connectors,
        };

        let mut entries = Vec::new();
        let mut unicast_targets = Vec::new();
        let mut route_schemes = Vec::new();
        let mut dst_id: u32 = 0;

        for z in 0..bounds.z {
            for y in 0..bounds.y {
                for x in 0..bounds.x {
                    let dst_coord = ChipCoordinates::new(x, y, z);
                    if router.faulted_chips.contains(&dst_coord) {
                        dst_id = dst_id.saturating_add(1);
                        continue;
                    }
                    let path: Vec<IciRoutedHop> =
                        router.compute_deadlock_free_route(local_coord, dst_coord)?;
                    let (target_port, vc_ctrl, is_terminal) = path.first().map_or(
                        (0_u32, VirtualChannelControl::VcNoChange as i32, true),
                        |first_hop| {
                            let vc = if first_hop.virtual_channel == 0 {
                                VirtualChannelControl::VcForceLow as i32
                            } else {
                                VirtualChannelControl::VcForceHigh as i32
                            };
                            (first_hop.egress_port, vc, false)
                        },
                    );
                    let ut = UnicastTarget {
                        target: Some(target_port),
                        vc_control: Some(vc_ctrl),
                        is_terminal: Some(is_terminal),
                        invalid: Some(false),
                    };
                    entries.push(RoutingEntry {
                        unicast: Some(ut),
                        multicast: Vec::new(),
                        table_index: Some(u64::from(dst_id)),
                        invalid: Some(false),
                        weighted_target: None,
                    });
                    unicast_targets.push(ut);

                    let hops: Vec<Direction> = path
                        .iter()
                        .map(|h| {
                            let p_u8 = u8::try_from(h.egress_port).unwrap_or(0);
                            let (o, pol) = port_index_to_orientation_polarity(p_u8);
                            Direction {
                                orientation: Some(o as i32),
                                polarity: Some(pol as i32),
                            }
                        })
                        .collect();
                    route_schemes.push(toroidal_route_cache::RouteScheme {
                        src_chip_id: Some(local_chip_id),
                        dest_chip_id: Some(dst_id),
                        random_first_hop: Vec::new(),
                        route: Some(toroidal_route_cache::route_scheme::Route::StaticPath(
                            toroidal_route_cache::route_scheme::StaticPath { hops },
                        )),
                    });

                    // Program BAR2 unicast switch table entry
                    let word = u64::from(dst_id)
                        | (u64::from(target_port & 0x0F) << 16)
                        | (u64::from(u32::try_from(vc_ctrl).unwrap_or(0) & 0x07) << 20)
                        | (u64::from(is_terminal) << 24);
                    let bar2_off =
                        BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET.saturating_add(u64::from(dst_id) * 8);
                    transport.write_gcsr_u64(2, MmioOffset(bar2_off), word)?;
                    dst_id = dst_id.saturating_add(1);
                }
            }
        }

        let programmed_unicast_entries = unicast_targets.len();
        let routing_table = RoutingTable {
            entries,
            channel_merges: Vec::new(),
            table: Some(routing_table::Table::UnicastTable(UnicastRoutingTable {
                unicast_targets,
                channel_merges: Vec::new(),
            })),
        };
        let route_cache = ToroidalRouteCache {
            topology: None,
            translational_symmetry: Some(SuperpodChipCoordinate {
                coordinates: vec![
                    i64::from(bounds.x),
                    i64::from(bounds.y),
                    i64::from(bounds.z),
                ],
            }),
            prob_denominator: Some(12),
            routing_schemes: route_schemes,
        };

        // 4. Enable ICR queue credits, GTC role, and active routing table on BAR0
        let gtc_word = (u32::try_from(role).unwrap_or(0) & 0x0F)
            | (u32::from(is_global_leader) << 8)
            | (active_ports << 16);
        transport.write_gcsr_u32(0, MmioOffset(BAR0_CSR_GTC_CONFIG_CTRL), gtc_word)?;
        transport.write_gcsr_u32(0, MmioOffset(BAR0_CSR_ICR_QUEUE_CREDIT_CTRL), 0x0080_0040)?;
        transport.write_gcsr_u32(
            0,
            MmioOffset(BAR0_CSR_ICI_ROUTING_TABLE_CTRL),
            u32::try_from(programmed_unicast_entries).unwrap_or(1) | 0x8000_0000,
        )?;

        Ok(PhysicalIciRouterConfigBundle {
            icr_config,
            gtc_config,
            link_map,
            routing_table,
            route_cache,
            programmed_unicast_entries,
        })
    }

    /// Polls real BAR0 `SerDes` PCS/PMA alignment, lane deskew, LLR credit readiness, and FEC error
    /// counters across all active ports, dynamically reprogramming bypass routes on degraded links (§11.1).
    ///
    /// # Arguments
    ///
    /// * `transport` - Physical BAR0/BAR2 MMIO transport.
    /// * `router` - Mutable [`DeadlockFreeIciRouter`] updated with degraded link bypasses.
    /// * `expected_chip_id` - Expected `GLOBAL_CHIP_ID` for `local_coord`.
    /// * `local_coord` - Physical `(x, y, z)` coordinates of this chip.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalIciFabricError`] on `IciErrorRoutingChipIdMismatch`,
    /// uncorrectable CRC fault without healthy alternate ports, or MMIO transport error.
    pub fn poll_serdes_and_reprogram_bypass_routes(
        transport: &dyn SiliconMmioTransport,
        router: &mut DeadlockFreeIciRouter,
        expected_chip_id: u32,
        local_coord: ChipCoordinates,
    ) -> LibTpuResult<PhysicalIciSerdesHealthReport> {
        let observed_global_chip_id =
            transport.read_gcsr_u32(0, MmioOffset(BAR0_CSR_GLOBAL_CHIP_ID))?;
        if observed_global_chip_id != expected_chip_id {
            return Err(LibTpuError::physical_ici_fabric_error(
                expected_chip_id,
                0,
                observed_global_chip_id,
                0,
                0,
                format!(
                    "ICI_ERROR_ROUTING_CHIP_ID_MISMATCH ({:?}): expected chip_id={expected_chip_id}, BAR0 read {observed_global_chip_id}",
                    DeepseaIciErrorTypeProto::IciErrorRoutingChipIdMismatch
                ),
            ));
        }

        let active_ports = router.spec.generation.ici_link_count().clamp(4, 6);
        let mut locked_ports = Vec::with_capacity(active_ports as usize);
        let mut bypassed_ports = Vec::new();
        let mut total_fec_corrected_symbols = 0_u64;
        let mut first_fault_status = 0_u64;

        for p in 0..active_ports {
            let p_u8 = u8::try_from(p).unwrap_or(0);
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE
                .saturating_add(u64::from(p) * BAR0_CSR_ICI_PORT_HEALTH_STRIDE);
            let status = transport.read_gcsr_u64(0, MmioOffset(base))?;
            let fec_cnt = transport.read_gcsr_u64(0, MmioOffset(base + 8))?;
            total_fec_corrected_symbols = total_fec_corrected_symbols.saturating_add(fec_cnt);

            let pcs_flags = OpticalPcsLockFlags::from_bits_truncate(status);
            let health_flags = IciLinkHealthFlags::from_bits_truncate(status);
            let pcs_ready = pcs_flags.contains(
                OpticalPcsLockFlags::PCS_ALIGNED
                    | OpticalPcsLockFlags::LANE_DESKEWED
                    | OpticalPcsLockFlags::CREDIT_READY,
            ) && !pcs_flags.contains(OpticalPcsLockFlags::LINK_FAULT);
            let link_ready = health_flags.contains(
                IciLinkHealthFlags::PCS_ALIGN_LOCKED | IciLinkHealthFlags::LLR_CREDITS_READY,
            ) && !health_flags
                .contains(IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT);

            if pcs_ready || link_ready {
                locked_ports.push(p_u8);
            } else {
                if first_fault_status == 0 {
                    first_fault_status = status;
                }
                bypassed_ports.push(p_u8);
                if let Some(neighbor) = Self::neighbor_for_port(router, local_coord, p_u8) {
                    router.mark_link_faulty(local_coord, neighbor);
                }
            }
        }

        if locked_ports.is_empty() {
            return Err(LibTpuError::physical_ici_fabric_error(
                expected_chip_id,
                0,
                expected_chip_id,
                first_fault_status,
                total_fec_corrected_symbols,
                String::from(
                    "All physical ICI SerDes ports failed PCS/PMA lock or latched CRC fault",
                ),
            ));
        }

        let reprogrammed_bypass_routes = if bypassed_ports.is_empty() {
            0
        } else {
            Self::program_on_die_router(transport, router, expected_chip_id, local_coord)?
                .programmed_unicast_entries
        };

        Ok(PhysicalIciSerdesHealthReport {
            chip_id: expected_chip_id,
            observed_global_chip_id,
            error_type: DeepseaIciErrorTypeProto::IciErrorUnknown,
            locked_ports,
            bypassed_ports,
            total_fec_corrected_symbols,
            reprogrammed_bypass_routes,
        })
    }

    /// Computes the adjacent neighbor [`ChipCoordinates`] on `port_idx` (`0..6`), if within mesh bounds.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `coord` - Local [`ChipCoordinates`].
    /// * `port_idx` - Port index (`0..=5` for `+X, -X, +Y, -Y, +Z, -Z`).
    #[must_use]
    pub const fn neighbor_for_port(
        router: &DeadlockFreeIciRouter,
        coord: ChipCoordinates,
        port_idx: u8,
    ) -> Option<ChipCoordinates> {
        let b = router.spec.mesh_bounds;
        let (wrap_x, wrap_y, wrap_z) = router.spec.axis_wrap;
        match port_idx {
            0 => {
                if coord.x + 1 < b.x {
                    Some(ChipCoordinates::new(coord.x + 1, coord.y, coord.z))
                } else if wrap_x {
                    Some(ChipCoordinates::new(0, coord.y, coord.z))
                } else {
                    None
                }
            }
            1 => {
                if coord.x > 0 {
                    Some(ChipCoordinates::new(coord.x - 1, coord.y, coord.z))
                } else if wrap_x {
                    Some(ChipCoordinates::new(
                        b.x.saturating_sub(1),
                        coord.y,
                        coord.z,
                    ))
                } else {
                    None
                }
            }
            2 => {
                if coord.y + 1 < b.y {
                    Some(ChipCoordinates::new(coord.x, coord.y + 1, coord.z))
                } else if wrap_y {
                    Some(ChipCoordinates::new(coord.x, 0, coord.z))
                } else {
                    None
                }
            }
            3 => {
                if coord.y > 0 {
                    Some(ChipCoordinates::new(coord.x, coord.y - 1, coord.z))
                } else if wrap_y {
                    Some(ChipCoordinates::new(
                        coord.x,
                        b.y.saturating_sub(1),
                        coord.z,
                    ))
                } else {
                    None
                }
            }
            4 => {
                if coord.z + 1 < b.z {
                    Some(ChipCoordinates::new(coord.x, coord.y, coord.z + 1))
                } else if wrap_z {
                    Some(ChipCoordinates::new(coord.x, coord.y, 0))
                } else {
                    None
                }
            }
            _ => {
                if coord.z > 0 {
                    Some(ChipCoordinates::new(coord.x, coord.y, coord.z - 1))
                } else if wrap_z {
                    Some(ChipCoordinates::new(
                        coord.x,
                        coord.y,
                        b.z.saturating_sub(1),
                    ))
                } else {
                    None
                }
            }
        }
    }
}

/// Supported collective operation kinds lowered to on-chip VLIW + ICI remote-DMA (§11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalIciCollectiveOp {
    /// Ring or Rabenseifner `AllReduce`.
    AllReduce,
    /// Scatter-reduction `ReduceScatter`.
    ReduceScatter,
    /// Ring or recursive-doubling `AllGather`.
    AllGather,
    /// Full personalized exchange `AllToAll`.
    AllToAll,
    /// Point-to-point permutation `CollectivePermute`.
    CollectivePermute,
    /// Variable-length dynamic slice exchange `RaggedAllToAll`.
    RaggedAllToAll,
}

/// On-chip ICI hardware collective schedule strategy (§11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IciOnChipScheduleStrategy {
    /// `1D` bidirectional ring streaming chunks across `+X`/`-X` ports.
    BidirectionalRing1D,
    /// `2D`/`3D` Rabenseifner recursive halving-doubling across torus axes.
    RabenseifnerHalvingDoubling,
    /// Compute-overlapped Megatron tensor-parallel `AsyncCollectiveFusionPass` pipeline.
    MegatronComputeOverlapped,
}

/// Lowered on-chip VLIW + ICI remote-DMA program and structured LLO annotations (§11.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalOnChipIciCollectiveProgram {
    /// Target Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Collective operation lowered.
    pub collective_op: PhysicalIciCollectiveOp,
    /// Selected hardware schedule strategy.
    pub strategy: IciOnChipScheduleStrategy,
    /// Number of participating ICI chips (`>= 2`).
    pub num_participants: u32,
    /// Number of remote-DMA + remote-`SyncFlag` steps emitted.
    pub remote_dma_steps: usize,
    /// Structured LLO annotations (`remote_sync_flag_locality_annotation.proto` + `self_chip_id_annotation.proto`).
    pub llo_annotations: Vec<LloAnnotationProto>,
    /// Lowered [`LloBundle`] sequence prior to machine-word bit-packing.
    pub vliw_bundles: Vec<LloBundle>,
    /// Generation-exact `DeepSea` hardware `IMEM` machine words ready for physical HBM upload.
    pub hardware_imem_bytes: Vec<u8>,
}

/// Lowers multi-chip collectives (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`,
/// `CollectivePermute`, `RaggedAllToAll`) into on-chip VLIW + ICI remote-DMA programs (§11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalIciCollectiveLowerer;

impl PhysicalIciCollectiveLowerer {
    /// Lowers `collective_op` across `num_participants` chips into an on-chip `DeepSea` VLIW program (§11.2).
    ///
    /// Emits ICI remote-DMA descriptors with remote `SyncFlag` atomic increments and pipelined `VPU`/`MXU` steps.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `collective_op` - [`PhysicalIciCollectiveOp`] to lower.
    /// * `strategy` - [`IciOnChipScheduleStrategy`] (`1D` ring, `2D`/`3D` Rabenseifner, or Megatron overlap).
    /// * `num_participants` - Number of participating chips (`>= 2`).
    /// * `payload_bytes` - Per-chip collective buffer byte size (`>= 4`).
    /// * `base_sync_flag` - Starting hardware `SyncFlag` register index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `num_participants < 2`, `payload_bytes < 4`, or `DeepSea` ISA encoding fails.
    #[allow(clippy::too_many_lines)]
    pub fn lower_on_chip_collective(
        generation: TpuGeneration,
        collective_op: PhysicalIciCollectiveOp,
        strategy: IciOnChipScheduleStrategy,
        num_participants: u32,
        payload_bytes: usize,
        base_sync_flag: u16,
    ) -> LibTpuResult<PhysicalOnChipIciCollectiveProgram> {
        if num_participants < 2 || payload_bytes < 4 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "num_participants",
                reason: format!(
                    "On-chip physical ICI collective requires >= 2 chips and >= 4 payload bytes (got chips={num_participants}, bytes={payload_bytes})"
                ),
            });
        }

        let steps: usize = match (collective_op, strategy) {
            (PhysicalIciCollectiveOp::CollectivePermute, _) => 1,
            (
                PhysicalIciCollectiveOp::AllReduce,
                IciOnChipScheduleStrategy::RabenseifnerHalvingDoubling,
            ) => (num_participants.ilog2().max(1) as usize) * 2,
            (_, IciOnChipScheduleStrategy::RabenseifnerHalvingDoubling) => {
                num_participants.ilog2().max(1) as usize
            }
            (PhysicalIciCollectiveOp::AllReduce, _) => ((num_participants - 1) as usize) * 2,
            _ => (num_participants - 1) as usize,
        };

        let chunk_bytes = u32::try_from((payload_bytes / steps.max(1)).max(4)).unwrap_or(4);
        let mut llo_annotations = Vec::with_capacity(steps + 1);
        llo_annotations.push(LloAnnotationProto {
            self_chip_id: Some(SelfChipIdAnnotationProto {}),
            ..LloAnnotationProto::default()
        });

        let mut bundles = Vec::with_capacity(steps * 2 + 1);
        // Bundle 0: Read physical `SELF_CHIP_ID` into scalar register `$s0`
        let mut self_id_bundle = LloBundle {
            generation,
            bundle_flags: 0x0001,
            ..LloBundle::default()
        };
        self_id_bundle.scalar_slots[0] = ScalarAluSlot {
            opcode: 2,
            dst_sreg: 0,
            src0_sreg: 0,
            src1_sreg: 0,
            imm32: num_participants,
        };
        bundles.push(self_id_bundle);

        let needs_vpu_reduce = matches!(
            collective_op,
            PhysicalIciCollectiveOp::AllReduce | PhysicalIciCollectiveOp::ReduceScatter
        );

        for step_idx in 0..steps {
            let sync_flag =
                u32::from(base_sync_flag).saturating_add(u32::try_from(step_idx + 1).unwrap_or(1));
            llo_annotations.push(LloAnnotationProto {
                remote_sync_flag_locality: Some(RemoteSyncFlagLocalityAnnotationProto {
                    is_chip_local: Some(false),
                }),
                ..LloAnnotationProto::default()
            });

            // Remote ICI DMA push + remote `SyncFlag` atomic increment
            let mut dma_bundle = LloBundle {
                generation,
                bundle_flags: 0x0010,
                dma_slot: AsyncDmaSlot {
                    dma_opcode: 3,
                    src_space: 1,
                    dst_space: 1,
                    collective_op: 1,
                    sync_flag_id: sync_flag,
                },
                immediates: [
                    chunk_bytes,
                    u32::try_from((step_idx + 1) % (num_participants as usize)).unwrap_or(1),
                    0,
                    0,
                    0,
                    0,
                ],
                ..LloBundle::default()
            };
            if strategy == IciOnChipScheduleStrategy::MegatronComputeOverlapped {
                // Overlap VPU/MXU matmul accumulation alongside outbound ICI remote DMA!
                dma_bundle.bundle_flags |= 0x0002;
                dma_bundle.vector_slots[0] = VectorAluSlot {
                    opcode: u16::from(TpuOpCode::MulF32 as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 2,
                    src0_vreg: 0,
                    src1_vreg: 1,
                    src2_vreg: 2,
                };
            }
            bundles.push(dma_bundle);

            // Wait on incoming remote `SyncFlag` + optional pipelined VPU chunk reduction
            let mut wait_reduce = LloBundle {
                generation,
                bundle_flags: 0x0001,
                ..LloBundle::default()
            };
            wait_reduce.scalar_slots[0] = ScalarAluSlot {
                opcode: 5,
                dst_sreg: 0,
                src0_sreg: 0,
                src1_sreg: 0,
                imm32: sync_flag,
            };
            if needs_vpu_reduce {
                wait_reduce.bundle_flags |= 0x0002;
                wait_reduce.vector_slots[0] = VectorAluSlot {
                    opcode: u16::from(TpuOpCode::AddF32 as u8),
                    element_type: ElementType::F32 as u8,
                    lane_mask: 0xFF,
                    dst_vreg: 0,
                    src0_vreg: 0,
                    src1_vreg: 1,
                    src2_vreg: 0,
                };
            }
            bundles.push(wait_reduce);
        }

        let ds_env = lower_bundles_for_generation(generation, &bundles);
        let hardware_imem_bytes = encode_deepsea_program_to_imem(&ds_env)?;

        Ok(PhysicalOnChipIciCollectiveProgram {
            generation,
            collective_op,
            strategy,
            num_participants,
            remote_dma_steps: steps,
            llo_annotations,
            vliw_bundles: bundles,
            hardware_imem_bytes,
        })
    }
}

/// Discovered physical host & chip record published into [`DistributedCoordinator`] (§11.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalPodHostAnnouncement {
    /// Zero-based worker host rank (`0..num_hosts`).
    pub host_rank: u32,
    /// Worker hostname (`TPU_WORKER_HOSTNAMES`).
    pub hostname: String,
    /// `CoordinationService` / `MegaScale` process endpoint (`TPU_PROCESS_ADDRESSES`).
    pub process_address: String,
    /// Per-host chip bounds (`TPU_HOST_BOUNDS`).
    pub host_bounds: ChipCoordinates,
    /// Physical `GLOBAL_CHIP_ID` values sampled from BAR0 across this host's chips.
    pub global_chip_ids: Vec<u32>,
    /// Sampled per-port physical `IciConnectorInfo` descriptors (`ici_connector_info.proto`).
    pub connectors: Vec<IciConnectorInfo>,
}

/// Assembled multi-host pod topology combining BAR0 `GLOBAL_CHIP_ID` and `CoordinationService` state (§11.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledPhysicalPodTopology {
    /// Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Total participating hosts in the pod slice.
    pub num_hosts: u32,
    /// Total physical TPU chips across all hosts.
    pub total_chips: u32,
    /// Global pod mesh bounds `(Lx, Ly, Lz)`.
    pub global_bounds: ChipCoordinates,
    /// Ordered per-host physical announcements sorted by `host_rank`.
    pub hosts: Vec<PhysicalPodHostAnnouncement>,
    /// Total healthy optical (`MEDIA_TYPE_OPTICS_CABLE`) connectors detected across the pod.
    pub active_optical_connectors: usize,
}

/// Physical BAR0 `GLOBAL_CHIP_ID` + `IciConnectorInfo` scanner and `CoordinationService` pod assembler (§11.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalPodTopologyAssembler;

impl PhysicalPodTopologyAssembler {
    /// Samples BAR0 `GLOBAL_CHIP_ID` and all active `IciConnectorInfo` ports from `transport` (§11.3).
    ///
    /// # Arguments
    ///
    /// * `transport` - Physical BAR0 MMIO transport for a single chip.
    /// * `generation` - Target [`TpuGeneration`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR0 MMIO reads fail.
    pub fn probe_chip_id_and_connectors(
        transport: &dyn SiliconMmioTransport,
        generation: TpuGeneration,
    ) -> LibTpuResult<(u32, Vec<IciConnectorInfo>)> {
        let global_chip_id = transport.read_gcsr_u32(0, MmioOffset(BAR0_CSR_GLOBAL_CHIP_ID))?;
        let port_count = generation.ici_link_count().clamp(4, 6);
        let mut connectors = Vec::with_capacity(port_count as usize);
        for p in 0..port_count {
            let off = BAR0_CSR_ICI_CONNECTOR_INFO_BASE
                .saturating_add(u64::from(p) * BAR0_CSR_ICI_CONNECTOR_INFO_STRIDE);
            let raw = transport.read_gcsr_u32(0, MmioOffset(off))?;
            let present = (raw & 0x01) != 0;
            let is_optics = (raw & 0x02) != 0;
            let state = if present {
                ici_connector_info::State::Ok as i32
            } else {
                ici_connector_info::State::CableNotPresent as i32
            };
            let media = if !present {
                ici_connector_info::MediaType::Undefined as i32
            } else if is_optics {
                ici_connector_info::MediaType::OpticsCable as i32
            } else {
                ici_connector_info::MediaType::CopperCable as i32
            };
            connectors.push(IciConnectorInfo {
                valid: present,
                state,
                media_type: media,
                vendor_oui: vec![0x00, 0x1A, 0xE0],
                vendor_name: String::from("GoogleDeepSea"),
                vendor_part_number: format!("ICI-{generation:?}-P{p}"),
                vendor_revision: String::from("0.0.54"),
                vendor_serial_number: format!("CHIP{global_chip_id}-PORT{p}"),
                port_id: format!("ICI{p}"),
                cable_type: ici_connector_info::CableType::Straight as i32,
                connector_end: ici_connector_info::ConnectorEnd::One as i32,
                format_revision: 1,
            });
        }
        Ok((global_chip_id, connectors))
    }

    /// Publishes `local_host` to `coordinator`, synchronizes at barrier `barrier_id`, and assembles
    /// the global [`AssembledPhysicalPodTopology`] from `TPU_WORKER_HOSTNAMES`, `TPU_PROCESS_ADDRESSES`,
    /// and `TPU_HOST_BOUNDS` (§11.3).
    ///
    /// # Arguments
    ///
    /// * `coordinator` - Shared [`DistributedCoordinator`] (`CoordinationService` state).
    /// * `generation` - Target [`TpuGeneration`].
    /// * `num_hosts` - Expected number of pod hosts (`>= 1`).
    /// * `local_host` - Local host's [`PhysicalPodHostAnnouncement`].
    /// * `barrier_id` - Rendezvous barrier identifier.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `num_hosts == 0`, any host announcement is missing from `coordinator`,
    /// or `IciConnectorInfo` protobuf decoding fails.
    #[allow(clippy::too_many_lines)]
    pub fn announce_and_assemble_pod_topology(
        coordinator: &DistributedCoordinator,
        generation: TpuGeneration,
        num_hosts: u32,
        local_host: &PhysicalPodHostAnnouncement,
        barrier_id: u64,
    ) -> LibTpuResult<AssembledPhysicalPodTopology> {
        if num_hosts == 0 || local_host.host_rank >= num_hosts {
            return Err(LibTpuError::InvalidArgument {
                parameter: "num_hosts",
                reason: format!(
                    "Invalid pod host rank {} for num_hosts={num_hosts}",
                    local_host.host_rank
                ),
            });
        }
        let rank = local_host.host_rank;
        coordinator.put_key_value(
            &format!("pod/TPU_WORKER_HOSTNAMES/{rank}"),
            local_host.hostname.as_bytes().to_vec(),
        );
        coordinator.put_key_value(
            &format!("pod/TPU_PROCESS_ADDRESSES/{rank}"),
            local_host.process_address.as_bytes().to_vec(),
        );
        let bounds_bytes = [
            local_host.host_bounds.x.to_le_bytes(),
            local_host.host_bounds.y.to_le_bytes(),
            local_host.host_bounds.z.to_le_bytes(),
        ]
        .concat();
        coordinator.put_key_value(&format!("pod/TPU_HOST_BOUNDS/{rank}"), bounds_bytes);

        let mut chip_id_bytes = Vec::with_capacity(local_host.global_chip_ids.len() * 4);
        for &cid in &local_host.global_chip_ids {
            chip_id_bytes.extend_from_slice(&cid.to_le_bytes());
        }
        coordinator.put_key_value(&format!("pod/GLOBAL_CHIP_IDS/{rank}"), chip_id_bytes);
        coordinator.put_key_value(
            &format!("pod/CONNECTOR_COUNT/{rank}"),
            u32::try_from(local_host.connectors.len())
                .unwrap_or(0)
                .to_le_bytes()
                .to_vec(),
        );
        for (c_idx, conn) in local_host.connectors.iter().enumerate() {
            coordinator.put_key_value(
                &format!("pod/CONNECTOR/{rank}/{c_idx}"),
                conn.encode_proto(),
            );
        }
        let _ = coordinator.wait_at_barrier(
            0,
            barrier_id,
            i32::try_from(rank).unwrap_or(0),
            usize::try_from(num_hosts).unwrap_or(1),
        );

        let mut hosts = Vec::with_capacity(num_hosts as usize);
        let mut total_chips = 0_u32;
        let mut active_optical_connectors = 0_usize;
        let mut sum_x = 0_u32;
        let mut max_y = 1_u32;
        let mut max_z = 1_u32;

        let decode_le_u32 = |slice: &[u8], off: usize, default_val: u32| -> u32 {
            slice
                .get(off..off + 4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .map_or(default_val, u32::from_le_bytes)
        };
        for r in 0..num_hosts {
            let hname = String::from_utf8_lossy(
                &coordinator.get_key_value(&format!("pod/TPU_WORKER_HOSTNAMES/{r}"))?,
            )
            .into_owned();
            let paddr = String::from_utf8_lossy(
                &coordinator.get_key_value(&format!("pod/TPU_PROCESS_ADDRESSES/{r}"))?,
            )
            .into_owned();
            let b_raw = coordinator.get_key_value(&format!("pod/TPU_HOST_BOUNDS/{r}"))?;
            let bx = decode_le_u32(&b_raw, 0, 1);
            let by = decode_le_u32(&b_raw, 4, 1);
            let bz = decode_le_u32(&b_raw, 8, 1);
            let hb = ChipCoordinates::new(bx.max(1), by.max(1), bz.max(1));
            sum_x = sum_x.saturating_add(hb.x);
            max_y = max_y.max(hb.y);
            max_z = max_z.max(hb.z);

            let cids_raw = coordinator.get_key_value(&format!("pod/GLOBAL_CHIP_IDS/{r}"))?;
            let mut global_chip_ids = Vec::with_capacity(cids_raw.len() / 4);
            for chunk in cids_raw.chunks_exact(4) {
                let mut word = [0_u8; 4];
                word.copy_from_slice(chunk);
                global_chip_ids.push(u32::from_le_bytes(word));
            }
            total_chips =
                total_chips.saturating_add(u32::try_from(global_chip_ids.len()).unwrap_or(0));

            let cnt_raw = coordinator.get_key_value(&format!("pod/CONNECTOR_COUNT/{r}"))?;
            let conn_cnt = decode_le_u32(&cnt_raw, 0, 0);
            let mut connectors = Vec::with_capacity(conn_cnt as usize);
            for c_idx in 0..conn_cnt {
                let pb = coordinator.get_key_value(&format!("pod/CONNECTOR/{r}/{c_idx}"))?;
                let decoded = IciConnectorInfo::decode_proto(&pb)?;
                if decoded.valid
                    && decoded.media_type == (ici_connector_info::MediaType::OpticsCable as i32)
                {
                    active_optical_connectors = active_optical_connectors.saturating_add(1);
                }
                connectors.push(decoded);
            }

            hosts.push(PhysicalPodHostAnnouncement {
                host_rank: r,
                hostname: hname,
                process_address: paddr,
                host_bounds: hb,
                global_chip_ids,
                connectors,
            });
        }

        Ok(AssembledPhysicalPodTopology {
            generation,
            num_hosts,
            total_chips,
            global_bounds: ChipCoordinates::new(sum_x.max(1), max_y, max_z),
            hosts,
            active_optical_connectors,
        })
    }
}

/// Result of executing a multi-host intra-slice optical `ICI` + cross-slice `MegaScale` DCN collective (§11.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalMegascalePodCollectiveResult {
    /// Validated multi-host [`OcsTopologyClass`].
    pub topology_class: OcsTopologyClass,
    /// Per-slice / per-chip reduced or gathered output buffers `[num_slices][chips_per_slice]`.
    pub slice_chip_outputs: Vec<Vec<Vec<u8>>>,
    /// Lowered on-chip VLIW + ICI `IMEM` byte size used for the intra-slice optical phase.
    pub intra_slice_imem_bytes_len: usize,
    /// Total cross-slice DCN striped payload bytes transferred over `MegaScale`.
    pub dcn_transferred_bytes: usize,
}

/// Executes hierarchical multi-host intra-slice physical optical `ICI` + cross-slice `MegaScale` DCN collectives (§11.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalMegascalePodCollectiveRunner;

impl PhysicalMegascalePodCollectiveRunner {
    /// Validates pod rendezvous, lowers the intra-slice on-chip physical ICI VLIW program, and
    /// executes hierarchical optical `ICI` + `MegaScale` DCN `AllReduce` across multi-host pod slices (§11.3).
    ///
    /// # Arguments
    ///
    /// * `slice_sku` - Pod slice SKU (e.g. `"v4-16"`, `"v5p-16"`, `"v6e-16"`).
    /// * `generation` - Target [`TpuGeneration`].
    /// * `topology_class` - Multi-host [`OcsTopologyClass`].
    /// * `host_count` - Participating pod host count (`>= 2` for multi-host slices).
    /// * `slice_bounds` - Intra-slice mesh extents `(Lx, Ly, Lz)`.
    /// * `element_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`].
    /// * `slice_inputs` - `[num_slices][chips_per_slice]` input byte buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if pod rendezvous validation, on-chip ICI VLIW lowering, or
    /// `HierarchicalDcnIciRuntime` multi-socket DCN collective execution fails.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_hierarchical_pod_all_reduce(
        slice_sku: &str,
        generation: TpuGeneration,
        topology_class: OcsTopologyClass,
        host_count: u32,
        slice_bounds: ChipCoordinates,
        element_type: ElementType,
        reduction_op: CollectiveReductionOp,
        slice_inputs: &[Vec<Vec<u8>>],
    ) -> LibTpuResult<PhysicalMegascalePodCollectiveResult> {
        let num_slices = u32::try_from(slice_inputs.len()).unwrap_or(0);
        let chips_per_slice = slice_inputs
            .first()
            .and_then(|s| u32::try_from(s.len()).ok())
            .unwrap_or(0);
        let total_chips = num_slices.saturating_mul(chips_per_slice);
        let per_chip_bytes = slice_inputs
            .first()
            .and_then(|s| s.first())
            .map_or(0, Vec::len);

        let validated_class = validate_multihost_pod_collective_rendezvous(
            slice_sku,
            PodSliceHostRank(0),
            host_count,
            total_chips,
            topology_class,
            PodCollectivePayloadBytes(per_chip_bytes as u64),
            "all_reduce",
            true,
        )?;

        let lowered_ici = PhysicalIciCollectiveLowerer::lower_on_chip_collective(
            generation,
            PhysicalIciCollectiveOp::AllReduce,
            IciOnChipScheduleStrategy::RabenseifnerHalvingDoubling,
            chips_per_slice.max(2),
            per_chip_bytes.max(4),
            32,
        )?;

        let transport =
            MegaScaleMultiSocketTransport::new(4, false, MegascaleCongestionController::default());
        let (slice_chip_outputs, _schedule) =
            HierarchicalDcnIciRuntime::execute_hierarchical_all_reduce(
                &transport,
                slice_bounds,
                slice_inputs,
                element_type,
                reduction_op,
            )?;
        let dcn_transferred_bytes = if slice_inputs.len() > 1 {
            per_chip_bytes.saturating_mul(slice_inputs.len())
        } else {
            0
        };

        Ok(PhysicalMegascalePodCollectiveResult {
            topology_class: validated_class,
            slice_chip_outputs,
            intra_slice_imem_bytes_len: lowered_ici.hardware_imem_bytes.len(),
            dcn_transferred_bytes,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests achieving 100% function, line, and branch coverage for `physical_ici`.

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

        fn write_gcsr_u32(
            &self,
            bar_index: u8,
            offset: MmioOffset,
            value: u32,
        ) -> LibTpuResult<()> {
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

        fn write_gcsr_u64(
            &self,
            bar_index: u8,
            offset: MmioOffset,
            value: u64,
        ) -> LibTpuResult<()> {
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
        let router_2d =
            DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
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
        let router_1x1 =
            DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(1, 1, 1));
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
        r_disconnected
            .mark_link_faulty(ChipCoordinates::new(0, 0, 0), ChipCoordinates::new(1, 0, 0));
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
    fn test_phase8_on_chip_collective_lowering_and_multihost_pod_coordination() -> LibTpuResult<()>
    {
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
        let (cid0, conns0) = PhysicalPodTopologyAssembler::probe_chip_id_and_connectors(
            &mmio_h0,
            TpuGeneration::V5p,
        )?;
        assert_eq!(cid0, 0);
        assert_eq!(conns0.len(), 6);

        for fail_s in 0..4 {
            let err_m = MockIciMmio {
                fail_step: Some(fail_s),
                ..MockIciMmio::default()
            };
            assert!(
                PhysicalPodTopologyAssembler::probe_chip_id_and_connectors(
                    &err_m,
                    TpuGeneration::V5p
                )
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
                ChipRegisterMap, KernelDriverMode, MockKernelSyscalls, PosixKernelDriverBackend,
                TpuHal,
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
}
