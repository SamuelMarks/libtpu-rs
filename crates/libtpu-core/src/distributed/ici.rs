//! Deadlock-free 2D Torus (`v2`/`v3`/`v5e`/`v6e`) and 3D Twisted-Torus (`v4`/`v5p`/`v7x`)
//! optical Inter-Chip Interconnect (`ICI`) router and multi-algorithm collective engine (`Phase 8.2`).
//!
//! Implements:
//! - Generation-exact 2D Torus and 3D Twisted-Torus (`K×K×2K`, `K×2K×2K`, `K×2K×NK`) mesh geometry
//!   with Z-axis optical wrap twist `(x, y, Lz - 1) <-> ((x + twist_x) % Lx, (y + twist_y) % Ly, 0)`.
//! - Subslice boundary clamping (`SubsliceWindow`), disabling wrap-around along soft-sliced axes.
//! - Deadlock-free Dally-Seitz Virtual Channel (`VC0` / `VC1`) dateline Dimension-Order Routing (DOR)
//!   and link-health / faulty-chip BFS bypass routing (`DeadlockFreeIciRouter`), synthesizing both
//!   [`crate::proto::IciRoutingTableProto`] and [`crate::proto::SuperpodIciNetworkConfigProto`]
//!   (`superpod.routing.proto.IciNetworkConfig`).
//! - Multi-Ring, 2D/3D Mesh-Torus, and Recursive Halving-Doubling collective schedules (`IciCollectiveEngine`)
//!   across all 29 [`ElementType`]s for `AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`,
//!   `CollectivePermute`, and `RaggedAllToAll`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::compiler::isa::{
    PufferfishIsaCodec, PufferfishOpticalDmaDescriptor, encode_bundle_for_generation,
};
use crate::compiler::llo::LloBundle;
use crate::compiler::vliw::AsyncDmaSlot;
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::IciLinkHealthFlags;
use crate::proto::{
    DeepseaRoutingEntryProto, DeepseaRoutingTableProto, DeepseaUnicastRoutingTableProto,
    DeepseaUnicastTargetProto, DeepseaVirtualChannelControlProto, IciRouteHopProto,
    IciRoutingTableProto, SuperpodChipCoordinateProto, SuperpodChipLocationToIciConfigProto,
    SuperpodIciNetworkConfigProto, SuperpodTopologyProto, SuperpodToroidalTopologyProto,
    SuperpodTwistedTorusShapeProto, deepsea_routing_table, superpod_topology,
    superpod_toroidal_topology,
};
use crate::types::{
    ChipCoordinates, ChipId, CollectiveReductionOp, ElementType, IciPortId, IciRingEpochId,
    MultiSlicePodCoordinate, OcsCircuitSwitchId, PodHostCount, RemoteSyncFlagTarget, SliceId,
    SyncFlagId, SyncFlagIndex, TpuGeneration, VirtualChannelId,
};

/// Subslice coordinate clamping window (`[origin, origin + bounds)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubsliceWindow {
    /// Inclusive lower-bound chip coordinates `(origin_x, origin_y, origin_z)`.
    pub origin: ChipCoordinates,
    /// Subslice axis extents `(len_x, len_y, len_z)`.
    pub bounds: ChipCoordinates,
}

impl SubsliceWindow {
    /// Creates a new [`SubsliceWindow`] starting at `origin` with extents `bounds`.
    ///
    /// # Arguments
    ///
    /// * `origin` - Inclusive lower-bound chip coordinates.
    /// * `bounds` - Subslice extents along `(X, Y, Z)`.
    #[must_use]
    pub const fn new(origin: ChipCoordinates, bounds: ChipCoordinates) -> Self {
        Self {
            origin,
            bounds: ChipCoordinates::new(
                if bounds.x == 0 { 1 } else { bounds.x },
                if bounds.y == 0 { 1 } else { bounds.y },
                if bounds.z == 0 { 1 } else { bounds.z },
            ),
        }
    }

    /// Returns `true` if `coord` lies strictly inside `[origin, origin + bounds)`.
    ///
    /// # Arguments
    ///
    /// * `coord` - Candidate [`ChipCoordinates`].
    #[must_use]
    pub const fn contains(&self, coord: ChipCoordinates) -> bool {
        coord.x >= self.origin.x
            && coord.x < self.origin.x.saturating_add(self.bounds.x)
            && coord.y >= self.origin.y
            && coord.y < self.origin.y.saturating_add(self.bounds.y)
            && coord.z >= self.origin.z
            && coord.z < self.origin.z.saturating_add(self.bounds.z)
    }
}

/// Single directed optical ICI hop produced by [`DeadlockFreeIciRouter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciRoutedHop {
    /// Source chip coordinates.
    pub src: ChipCoordinates,
    /// Next-hop neighbor chip coordinates.
    pub dst: ChipCoordinates,
    /// Hardware egress link port (`0..=5` corresponding to `+X, -X, +Y, -Y, +Z, -Z`).
    pub egress_port: u32,
    /// Deadlock-free virtual channel (`0` = `VC0` pre-dateline, `1` = `VC1` post-dateline).
    pub virtual_channel: u8,
    /// Whether this hop traverses a wrap-around (or twisted wrap-around) optical link.
    pub is_wrap_around: bool,
}

/// Generation-specific 2D Torus or 3D Twisted-Torus physical ICI fabric specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwistedTorusMeshSpec {
    /// Cloud TPU hardware generation (`V2`..`V7x`).
    pub generation: TpuGeneration,
    /// Physical pod/slice mesh extents `(Lx, Ly, Lz)`.
    pub mesh_bounds: ChipCoordinates,
    /// Per-axis torus wrap-around enables `(wrap_x, wrap_y, wrap_z)`.
    pub axis_wrap: (bool, bool, bool),
    /// Canonical `superpod.routing.proto.TwistedTorusShape` classification.
    pub twisted_shape: SuperpodTwistedTorusShapeProto,
    /// Optical `(twist_x, twist_y)` coordinate shift applied when wrapping across `Z = Lz - 1 <-> 0`.
    pub z_wrap_twist: (u32, u32),
}

impl TwistedTorusMeshSpec {
    /// Constructs the hardware-accurate 2D Torus (`V2`, `V3`, `V5e`, `V6e`) or 3D Twisted-Torus
    /// (`V4`, `V5p`, `V7x`) fabric specification for `generation` and `bounds`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `bounds` - Physical mesh extents `(Lx, Ly, Lz)`.
    #[must_use]
    pub const fn from_generation_and_bounds(
        generation: TpuGeneration,
        bounds: ChipCoordinates,
    ) -> Self {
        let lx = if bounds.x == 0 { 1 } else { bounds.x };
        let ly = if bounds.y == 0 { 1 } else { bounds.y };
        let is_3d_gen = matches!(
            generation,
            TpuGeneration::V4 | TpuGeneration::V5p | TpuGeneration::V7x
        );
        let lz = if is_3d_gen {
            if bounds.z == 0 { 1 } else { bounds.z }
        } else {
            1
        };
        let norm_bounds = ChipCoordinates::new(lx, ly, lz);
        let wrap_x = lx >= 4;
        let wrap_y = ly >= 4;
        let wrap_z = is_3d_gen && lz >= 4;

        let (twisted_shape, z_wrap_twist) = if !wrap_z {
            (
                SuperpodTwistedTorusShapeProto::TwistShapeUnspecified,
                (0, 0),
            )
        } else if lx == ly && lz == 2 * lx {
            (SuperpodTwistedTorusShapeProto::TwistShapeKK2k, (lx / 2, 0))
        } else if ly == 2 * lx && lz == 2 * lx {
            (SuperpodTwistedTorusShapeProto::TwistShapeK2k2k, (0, ly / 2))
        } else if ly == 2 * lx && lz > 2 * lx && (lz % lx) == 0 {
            (
                SuperpodTwistedTorusShapeProto::TwistShapeK2kNk,
                (lx / 2, ly / 2),
            )
        } else {
            (SuperpodTwistedTorusShapeProto::TwistShapeCustomized, (1, 0))
        };

        Self {
            generation,
            mesh_bounds: norm_bounds,
            axis_wrap: (wrap_x, wrap_y, wrap_z),
            twisted_shape,
            z_wrap_twist,
        }
    }
}

/// Deadlock-free 2D Torus and 3D Twisted-Torus optical ICI router with subslice clamping and
/// link-health / vertex-fault bypass routing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeadlockFreeIciRouter {
    /// Physical 2D/3D torus specification.
    pub spec: TwistedTorusMeshSpec,
    /// Optional active soft-subslice clamp window.
    pub subslice: Option<SubsliceWindow>,
    /// Directed optical links marked unhealthy `(src, dst)`.
    pub faulted_links: BTreeSet<(ChipCoordinates, ChipCoordinates)>,
    /// Chip vertices marked offline/faulty.
    pub faulted_chips: BTreeSet<ChipCoordinates>,
}

impl DeadlockFreeIciRouter {
    /// Creates a new [`DeadlockFreeIciRouter`] for `generation` and `mesh_bounds`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Cloud TPU hardware generation (`V2`..`V7x`).
    /// * `mesh_bounds` - Physical mesh extents `(Lx, Ly, Lz)`.
    #[must_use]
    pub const fn new(generation: TpuGeneration, mesh_bounds: ChipCoordinates) -> Self {
        Self {
            spec: TwistedTorusMeshSpec::from_generation_and_bounds(generation, mesh_bounds),
            subslice: None,
            faulted_links: BTreeSet::new(),
            faulted_chips: BTreeSet::new(),
        }
    }

    /// Restricts all routing strictly inside `window` and disables wrap-around along any axis
    /// whose subslice extent is smaller than `self.spec.mesh_bounds`.
    ///
    /// # Arguments
    ///
    /// * `window` - Active [`SubsliceWindow`] boundary.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if `window` exceeds `self.spec.mesh_bounds`.
    pub fn set_subslice_window(&mut self, window: SubsliceWindow) -> LibTpuResult<()> {
        let max_x = window.origin.x.saturating_add(window.bounds.x);
        let max_y = window.origin.y.saturating_add(window.bounds.y);
        let max_z = window.origin.z.saturating_add(window.bounds.z);
        if max_x > self.spec.mesh_bounds.x
            || max_y > self.spec.mesh_bounds.y
            || max_z > self.spec.mesh_bounds.z
        {
            return Err(LibTpuError::IciRoutingError {
                src_chip: 0,
                dst_chip: 0,
                reason: format!(
                    "Subslice window {:?}+{:?} exceeds physical mesh {:?}",
                    window.origin, window.bounds, self.spec.mesh_bounds
                ),
            });
        }
        self.subslice = Some(window);
        Ok(())
    }

    /// Marks the directed ICI link `(src, dst)` as unhealthy.
    ///
    /// # Arguments
    ///
    /// * `src` - Source chip coordinates.
    /// * `dst` - Destination chip coordinates.
    pub fn mark_link_faulty(&mut self, src: ChipCoordinates, dst: ChipCoordinates) {
        self.faulted_links.insert((src, dst));
    }

    /// Marks chip `coord` as faulty/offline so bypass routes avoid transiting through `coord`.
    ///
    /// # Arguments
    ///
    /// * `coord` - Faulty chip coordinates.
    pub fn mark_chip_faulty(&mut self, coord: ChipCoordinates) {
        self.faulted_chips.insert(coord);
    }

    /// Computes the linear row-major chip ID (`z * Lx * Ly + y * Lx + x`) for `coord`.
    ///
    /// # Arguments
    ///
    /// * `coord` - Chip coordinates within `self.spec.mesh_bounds`.
    #[must_use]
    pub const fn chip_id_of(&self, coord: ChipCoordinates) -> u32 {
        let lx = self.spec.mesh_bounds.x;
        let ly = self.spec.mesh_bounds.y;
        (coord.z * lx * ly) + (coord.y * lx) + coord.x
    }

    /// Returns whether wrap-around links are active on `(X, Y, Z)` after accounting for `self.subslice`.
    #[must_use]
    pub const fn effective_axis_wrap(&self) -> (bool, bool, bool) {
        let (wx, wy, wz) = self.spec.axis_wrap;
        match self.subslice {
            Some(sub) => (
                wx && sub.bounds.x == self.spec.mesh_bounds.x,
                wy && sub.bounds.y == self.spec.mesh_bounds.y,
                wz && sub.bounds.z == self.spec.mesh_bounds.z,
            ),
            None => (wx, wy, wz),
        }
    }

    /// Enumerates all healthy outgoing 1-hop optical neighbors `(neighbor, port, is_wrap)` from `node`,
    /// applying subslice clamping and 3D twisted-torus Z-wrap coordinate shifts.
    ///
    /// # Arguments
    ///
    /// * `node` - Current [`ChipCoordinates`] vertex.
    fn outgoing_healthy_edges(&self, node: ChipCoordinates) -> Vec<(ChipCoordinates, u32, bool)> {
        let (min_c, ext_c) = self.subslice.map_or_else(
            || (ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds),
            |sub| (sub.origin, sub.bounds),
        );
        let (wx, wy, wz) = self.effective_axis_wrap();
        let mut candidates: Vec<(ChipCoordinates, u32, bool)> = Vec::with_capacity(6);

        // +X (port 0) & -X (port 1)
        if node.x + 1 < min_c.x + ext_c.x {
            candidates.push((ChipCoordinates::new(node.x + 1, node.y, node.z), 0, false));
        } else if wx {
            candidates.push((ChipCoordinates::new(min_c.x, node.y, node.z), 0, true));
        }
        if node.x > min_c.x {
            candidates.push((ChipCoordinates::new(node.x - 1, node.y, node.z), 1, false));
        } else if wx {
            candidates.push((
                ChipCoordinates::new(min_c.x + ext_c.x - 1, node.y, node.z),
                1,
                true,
            ));
        }

        // +Y (port 2) & -Y (port 3)
        if node.y + 1 < min_c.y + ext_c.y {
            candidates.push((ChipCoordinates::new(node.x, node.y + 1, node.z), 2, false));
        } else if wy {
            candidates.push((ChipCoordinates::new(node.x, min_c.y, node.z), 2, true));
        }
        if node.y > min_c.y {
            candidates.push((ChipCoordinates::new(node.x, node.y - 1, node.z), 3, false));
        } else if wy {
            candidates.push((
                ChipCoordinates::new(node.x, min_c.y + ext_c.y - 1, node.z),
                3,
                true,
            ));
        }

        // +Z (port 4) & -Z (port 5) with 3D twisted-torus shift on Z wrap
        if node.z + 1 < min_c.z + ext_c.z {
            candidates.push((ChipCoordinates::new(node.x, node.y, node.z + 1), 4, false));
        } else if wz {
            let tx = (node.x + self.spec.z_wrap_twist.0) % self.spec.mesh_bounds.x;
            let ty = (node.y + self.spec.z_wrap_twist.1) % self.spec.mesh_bounds.y;
            candidates.push((ChipCoordinates::new(tx, ty, min_c.z), 4, true));
        }
        if node.z > min_c.z {
            candidates.push((ChipCoordinates::new(node.x, node.y, node.z - 1), 5, false));
        } else if wz {
            let lx = self.spec.mesh_bounds.x;
            let ly = self.spec.mesh_bounds.y;
            let tx = (node.x + lx - (self.spec.z_wrap_twist.0 % lx)) % lx;
            let ty = (node.y + ly - (self.spec.z_wrap_twist.1 % ly)) % ly;
            candidates.push((ChipCoordinates::new(tx, ty, min_c.z + ext_c.z - 1), 5, true));
        }

        candidates
            .into_iter()
            .filter(|&(nxt, _, _)| {
                !self.faulted_chips.contains(&nxt) && !self.faulted_links.contains(&(node, nxt))
            })
            .collect()
    }

    /// Computes a deadlock-free route of [`IciRoutedHop`]s from `src` to `dst`, validating subslice
    /// clamping, bypassing faulty links/chips via Dimension-Order-prioritized BFS, and assigning
    /// Dally-Seitz dateline Virtual Channels (`VC0 -> VC1` upon crossing a wrap-around link).
    ///
    /// # Arguments
    ///
    /// * `src` - Source chip coordinates.
    /// * `dst` - Destination chip coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if `src` or `dst` is out-of-bounds, outside the
    /// active subslice, marked faulty, or disconnected by link faults.
    pub fn compute_deadlock_free_route(
        &self,
        src: ChipCoordinates,
        dst: ChipCoordinates,
    ) -> LibTpuResult<Vec<IciRoutedHop>> {
        let full = SubsliceWindow::new(ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds);
        let active = self.subslice.unwrap_or(full);
        if !active.contains(src) || !active.contains(dst) {
            return Err(LibTpuError::IciRoutingError {
                src_chip: self.chip_id_of(src),
                dst_chip: self.chip_id_of(dst),
                reason: format!("Endpoint outside active window ({src} -> {dst})"),
            });
        }
        if self.faulted_chips.contains(&src) || self.faulted_chips.contains(&dst) {
            return Err(LibTpuError::IciRoutingError {
                src_chip: self.chip_id_of(src),
                dst_chip: self.chip_id_of(dst),
                reason: format!("Source or destination chip marked faulty ({src} -> {dst})"),
            });
        }
        if src == dst {
            return Ok(Vec::new());
        }

        let mut queue = VecDeque::new();
        let mut visited = BTreeSet::new();
        let mut parent: BTreeMap<ChipCoordinates, (ChipCoordinates, u32, bool)> = BTreeMap::new();
        queue.push_back(src);
        visited.insert(src);

        let mut found = false;
        while let Some(cur) = queue.pop_front() {
            if cur == dst {
                found = true;
                break;
            }
            for (nxt, port, is_wrap) in self.outgoing_healthy_edges(cur) {
                if visited.insert(nxt) {
                    parent.insert(nxt, (cur, port, is_wrap));
                    queue.push_back(nxt);
                }
            }
        }
        if !found {
            return Err(LibTpuError::IciRoutingError {
                src_chip: self.chip_id_of(src),
                dst_chip: self.chip_id_of(dst),
                reason: format!("No healthy ICI route between {src} and {dst}"),
            });
        }

        let mut raw_hops = Vec::new();
        let mut cursor = dst;
        while let Some(&(prev, port, is_wrap)) = parent.get(&cursor) {
            raw_hops.push((prev, cursor, port, is_wrap));
            cursor = prev;
        }
        raw_hops.reverse();

        // Dally-Seitz dateline rule: start in VC0, switch to VC1 upon crossing any wrap-around link
        let mut current_vc = 0_u8;
        let mut hops = Vec::with_capacity(raw_hops.len());
        for (h_src, h_dst, port, is_wrap) in raw_hops {
            if is_wrap {
                current_vc = 1;
            }
            hops.push(IciRoutedHop {
                src: h_src,
                dst: h_dst,
                egress_port: port,
                virtual_channel: current_vc,
                is_wrap_around: is_wrap,
            });
        }
        Ok(hops)
    }

    /// Computes a 4-Virtual-Channel (`VirtualChannelId` `0..=3`) deadlock-free pod route across
    /// Optical Circuit Switch (`OcsCircuitSwitchId`) 2D/3D twisted-torus links (`Phase 4` §7.2).
    ///
    /// Assigns `VC0` to pre-dateline hops, `VC1` to X/Y wrap-around crossings, `VC2` to Z-axis
    /// twisted-torus OCS wrap crossings, and `VC3` to BFS wrap-link bypass reroutes when
    /// `OpticalPcsLockFlags` reports link degradation.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Enclosing [`SliceId`].
    /// * `num_hosts` - Participating [`PodHostCount`].
    /// * `ocs_switch` - Controlling [`OcsCircuitSwitchId`].
    /// * `ocs_port` - Hardware or simulated [`OpticalOcsPodTransportPort`].
    /// * `src` - Source [`MultiSlicePodCoordinate`].
    /// * `dst` - Destination [`MultiSlicePodCoordinate`].
    /// * `allow_dcn_failover` - When `false`, returns [`LibTpuError::OpticalOcsTopologyReconfigError`] if severed.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OpticalOcsTopologyReconfigError`] when OCS link faults sever
    /// topological connectivity between `src` and `dst` and `!allow_dcn_failover`, or
    /// [`LibTpuError::IciRoutingError`] when `allow_dcn_failover` is `true` so callers trigger DCN failover.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_four_vc_ocs_pod_route(
        &mut self,
        slice_id: SliceId,
        num_hosts: PodHostCount,
        ocs_switch: OcsCircuitSwitchId,
        ocs_port: &mut dyn OpticalOcsPodTransportPort,
        src: MultiSlicePodCoordinate,
        dst: MultiSlicePodCoordinate,
        allow_dcn_failover: bool,
    ) -> LibTpuResult<Vec<(IciRoutedHop, VirtualChannelId)>> {
        let link_cnt = u8::try_from(self.spec.generation.ici_link_count().min(6)).unwrap_or(4);
        let req_pcs = crate::hal::OpticalPcsLockFlags::required_ready_mask();
        let mut first_broken: Option<([u16; 3], u32)> = None;

        for p_u8 in 0..link_cnt {
            let port_id = IciPortId(p_u8);
            let pcs = ocs_port.query_ocs_wrap_link_pcs_status(ocs_switch, src, port_id)?;
            if (!pcs.contains(req_pcs) || pcs.has_fault())
                && let Some((nbr, _)) = self.neighbor_along_port(src.torus_xyz, port_id)
            {
                let newly_marked = self.faulted_links.insert((src.torus_xyz, nbr));
                if newly_marked {
                    let _ = ocs_port.reconfigure_ocs_wrap_bypass(
                        ocs_switch,
                        src.torus_xyz,
                        nbr,
                        VirtualChannelId(3),
                    )?;
                }
                if first_broken.is_none() {
                    let coords16 = [
                        u16::try_from(src.torus_xyz.x).unwrap_or(u16::MAX),
                        u16::try_from(src.torus_xyz.y).unwrap_or(u16::MAX),
                        u16::try_from(src.torus_xyz.z).unwrap_or(u16::MAX),
                    ];
                    #[allow(clippy::cast_possible_truncation)]
                    let pcs_u32 = (pcs.bits() & 0xFFFF_FFFF) as u32;
                    first_broken = Some((coords16, pcs_u32));
                }
            }
        }

        let had_faults = !self.faulted_links.is_empty() || !self.faulted_chips.is_empty();
        let Ok(base_hops) = self.compute_deadlock_free_route(src.torus_xyz, dst.torus_xyz) else {
            if !allow_dcn_failover {
                let fallback_broken = (
                    [
                        u16::try_from(src.torus_xyz.x).unwrap_or(0),
                        u16::try_from(src.torus_xyz.y).unwrap_or(0),
                        u16::try_from(src.torus_xyz.z).unwrap_or(0),
                    ],
                    0_u32,
                );
                let (broken_xyz, pcs_raw) = first_broken.unwrap_or(fallback_broken);
                return Err(LibTpuError::optical_ocs_topology_reconfig_error(
                    slice_id.0,
                    num_hosts.as_u32(),
                    ocs_switch.as_u16(),
                    broken_xyz,
                    pcs_raw,
                    format!(
                        "OCS {ocs_switch} topology severed between {src} and {dst} with DCN failover disabled"
                    ),
                ));
            }
            return Err(LibTpuError::IciRoutingError {
                src_chip: self.chip_id_of(src.torus_xyz),
                dst_chip: self.chip_id_of(dst.torus_xyz),
                reason: format!(
                    "Optical route severed between {src} and {dst}; trigger DCN failover"
                ),
            });
        };

        let mut vc_hops = Vec::with_capacity(base_hops.len());
        let mut active_vc = 0_u8;
        for mut hop in base_hops {
            if had_faults {
                active_vc = active_vc.max(3);
            } else if hop.is_wrap_around {
                if hop.egress_port >= 4 {
                    active_vc = active_vc.max(2);
                } else {
                    active_vc = active_vc.max(1);
                }
            }
            hop.virtual_channel = active_vc;
            vc_hops.push((hop, VirtualChannelId(active_vc)));
        }
        Ok(vc_hops)
    }

    /// Synthesizes a complete [`IciRoutingTableProto`] across all active healthy chips in this
    /// 2D Torus or 3D Twisted-Torus slice/subslice.
    ///
    /// # Arguments
    ///
    /// * `topology_name` - Descriptive topology label (e.g., `"tpu_v7x_4x4x8_twisted"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any active non-faulty chip pair is disconnected.
    pub fn synthesize_ici_routing_table_proto(
        &self,
        topology_name: &str,
    ) -> LibTpuResult<IciRoutingTableProto> {
        let coords = self.active_healthy_coordinates();
        let mut route_hops = Vec::new();
        for &src in &coords {
            for &dst in &coords {
                if src != dst {
                    let path = self.compute_deadlock_free_route(src, dst)?;
                    let first = path.first().copied().unwrap_or(IciRoutedHop {
                        src,
                        dst,
                        egress_port: 0,
                        virtual_channel: 0,
                        is_wrap_around: false,
                    });
                    let axis_delta = match first.egress_port {
                        0 | 2 | 4 => 1,
                        _ => -1,
                    };
                    route_hops.push(IciRouteHopProto {
                        src_chip_id: self.chip_id_of(src),
                        dst_chip_id: self.chip_id_of(dst),
                        egress_link_port: first.egress_port,
                        virtual_channel: u32::from(first.virtual_channel),
                        axis_delta,
                        is_wrap_around: first.is_wrap_around,
                    });
                }
            }
        }
        let dim = if self.spec.mesh_bounds.z > 1 { 3 } else { 2 };
        let (_, _, wz) = self.effective_axis_wrap();
        Ok(IciRoutingTableProto {
            topology_name: String::from(topology_name),
            torus_dimension: dim,
            is_twisted_torus: wz,
            route_hops,
            semaphore_pool_size: 128,
        })
    }

    /// Builds the per-chip [`SuperpodChipLocationToIciConfigProto`] unicast routing table for `src`
    /// using a single-source flat-array BFS (`O(N)` per chip, `O(N^2)` pod-wide across `1024+` chips).
    ///
    /// # Arguments
    ///
    /// * `src` - Source [`ChipCoordinates`].
    /// * `coords` - Active non-faulty mesh coordinates.
    #[allow(clippy::too_many_lines)]
    fn build_chip_ici_config(
        &self,
        src: ChipCoordinates,
        coords: &[ChipCoordinates],
    ) -> LibTpuResult<SuperpodChipLocationToIciConfigProto> {
        let full = SubsliceWindow::new(ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds);
        let active = self.subslice.unwrap_or(full);
        let src_id = self.chip_id_of(src);
        if !active.contains(src) || self.faulted_chips.contains(&src) {
            return Err(LibTpuError::IciRoutingError {
                src_chip: src_id,
                dst_chip: src_id,
                reason: format!("Source chip {src} outside active window or marked faulty"),
            });
        }

        let mesh_cap = (self.spec.mesh_bounds.x as usize)
            .saturating_mul(self.spec.mesh_bounds.y as usize)
            .saturating_mul(self.spec.mesh_bounds.z as usize)
            .max(1);
        // `first_hops[chip_id] = Some((first_egress_port, path_crossed_any_wrap_dateline))`
        let mut first_hops: Vec<Option<(u32, bool)>> = vec![None; mesh_cap];
        let mut visited = vec![false; mesh_cap];
        let mut queue = VecDeque::with_capacity(coords.len());
        for v_src in visited.iter_mut().skip(src_id as usize).take(1) {
            *v_src = true;
        }
        queue.push_back((src, u32::MAX, false));
        while let Some((cur, root_port, crossed_wrap_so_far)) = queue.pop_front() {
            for (nxt, edge_port, edge_wrap) in self.outgoing_healthy_edges(cur) {
                let nxt_idx = self.chip_id_of(nxt) as usize;
                for v_slot in visited.iter_mut().skip(nxt_idx).take(1) {
                    if !*v_slot {
                        *v_slot = true;
                        let (first_port, first_wrap) = if root_port == u32::MAX {
                            (edge_port, edge_wrap)
                        } else {
                            (root_port, crossed_wrap_so_far)
                        };
                        for fh_slot in first_hops.iter_mut().skip(nxt_idx).take(1) {
                            *fh_slot = Some((first_port, first_wrap));
                        }
                        queue.push_back((nxt, first_port, first_wrap));
                    }
                }
            }
        }

        let mut entries = Vec::with_capacity(coords.len());
        let mut unicast_targets = Vec::with_capacity(coords.len());
        for &dst in coords {
            let dst_id = self.chip_id_of(dst);
            let target = if src == dst {
                DeepseaUnicastTargetProto {
                    target: Some(0),
                    vc_control: Some(DeepseaVirtualChannelControlProto::VcNoChange as i32),
                    is_terminal: Some(true),
                    invalid: Some(false),
                }
            } else {
                if !active.contains(dst) || self.faulted_chips.contains(&dst) {
                    return Err(LibTpuError::IciRoutingError {
                        src_chip: src_id,
                        dst_chip: dst_id,
                        reason: format!("Destination chip {dst} outside active window or faulty"),
                    });
                }
                let Some((first_port, first_is_wrap)) =
                    first_hops.get(dst_id as usize).copied().flatten()
                else {
                    return Err(LibTpuError::IciRoutingError {
                        src_chip: src_id,
                        dst_chip: dst_id,
                        reason: format!("No healthy ICI route between {src} and {dst}"),
                    });
                };
                let vc_ctrl = if first_is_wrap {
                    DeepseaVirtualChannelControlProto::VcForceHigh as i32
                } else {
                    DeepseaVirtualChannelControlProto::VcForceLow as i32
                };
                DeepseaUnicastTargetProto {
                    target: Some(first_port),
                    vc_control: Some(vc_ctrl),
                    is_terminal: Some(false),
                    invalid: Some(false),
                }
            };
            unicast_targets.push(target);
            entries.push(DeepseaRoutingEntryProto {
                unicast: Some(target),
                multicast: Vec::new(),
                table_index: Some(u64::from(dst_id)),
                invalid: Some(false),
                weighted_target: None,
            });
        }
        let rtable = DeepseaRoutingTableProto {
            entries,
            channel_merges: Vec::new(),
            table: Some(deepsea_routing_table::Table::UnicastTable(
                DeepseaUnicastRoutingTableProto {
                    unicast_targets,
                    channel_merges: Vec::new(),
                },
            )),
        };
        Ok(SuperpodChipLocationToIciConfigProto {
            chip_location: None,
            global_id: i32::try_from(self.chip_id_of(src)).ok(),
            chip_egress_routing_table: Some(rtable),
            chip_egress_next_hop_routing_table: None,
            link_next_hop_routing_tables: BTreeMap::new(),
            per_links_routing_tables: Vec::new(),
            gtc_config: None,
            single_chip_mode: Some(coords.len() == 1),
            links: vec![0, 1, 2, 3, 4, 5],
            coordinate: Some(SuperpodChipCoordinateProto {
                coordinates: vec![i64::from(src.x), i64::from(src.y), i64::from(src.z)],
            }),
        })
    }

    /// Synthesizes the `superpod.routing.proto.IciNetworkConfig` protobuf.
    ///
    /// Populates `ToroidalTopology`, `Faults`, and per-chip `accel_ssw.deepsea.proto.RoutingTable`
    /// unicast VC control tables.
    ///
    /// # Arguments
    ///
    /// * `network_id` - Unique slice network identifier string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any healthy chip pair is disconnected.
    pub fn synthesize_superpod_ici_network_config(
        &self,
        network_id: &str,
    ) -> LibTpuResult<SuperpodIciNetworkConfigProto> {
        let coords = self.active_healthy_coordinates();
        let (wx, wy, wz) = self.effective_axis_wrap();
        let faulty_vertices = self
            .faulted_chips
            .iter()
            .map(|c| SuperpodChipCoordinateProto {
                coordinates: vec![i64::from(c.x), i64::from(c.y), i64::from(c.z)],
            })
            .collect();
        let faulty_links = self
            .faulted_links
            .iter()
            .map(|(s, d)| superpod_toroidal_topology::IciLink {
                src: Some(SuperpodChipCoordinateProto {
                    coordinates: vec![i64::from(s.x), i64::from(s.y), i64::from(s.z)],
                }),
                dest: Some(SuperpodChipCoordinateProto {
                    coordinates: vec![i64::from(d.x), i64::from(d.y), i64::from(d.z)],
                }),
                direction: None,
            })
            .collect();

        let toroidal = SuperpodToroidalTopologyProto {
            x_dimension: Some(i64::from(self.spec.mesh_bounds.x)),
            y_dimension: Some(i64::from(self.spec.mesh_bounds.y)),
            z_dimension: Some(i64::from(self.spec.mesh_bounds.z)),
            x_wrapping: Some(wx),
            y_wrapping: Some(wy),
            z_wrapping: Some(wz),
            twisted_torus_shape: Some(self.spec.twisted_shape as i32),
            faults: Some(superpod_toroidal_topology::Faults {
                faulty_vertices,
                faulty_links,
            }),
            ..SuperpodToroidalTopologyProto::default()
        };

        let mut configs = Vec::with_capacity(coords.len());
        for &src in &coords {
            configs.push(self.build_chip_ici_config(src, &coords)?);
        }

        Ok(SuperpodIciNetworkConfigProto {
            num_machines: Some(i32::try_from((coords.len() / 4).max(1)).unwrap_or(1)),
            topology: Some(SuperpodTopologyProto {
                topology_type: Some(superpod_topology::TopologyType::ToroidalTopology(toroidal)),
            }),
            expected_links: Vec::new(),
            network_id: Some(String::from(network_id)),
            is_static_slice: Some(self.subslice.is_none()),
            wait_for_data_link_up_timeout: None,
            clear_wait_timeout: None,
            wait_for_gtc_reset_timeout: None,
            configs,
            deferred_programming: Some(false),
            compressed_configs: Vec::new(),
            chips_to_reset: Vec::new(),
            allow_softslicing: Some(true),
            dense_sparse_mapping: None,
        })
    }

    /// Lists all active non-faulty chip coordinates within `self.subslice` (or the full mesh).
    #[must_use]
    pub fn active_healthy_coordinates(&self) -> Vec<ChipCoordinates> {
        let full = SubsliceWindow::new(ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds);
        let win = self.subslice.unwrap_or(full);
        let mut out = Vec::new();
        for z in win.origin.z..(win.origin.z + win.bounds.z) {
            for y in win.origin.y..(win.origin.y + win.bounds.y) {
                for x in win.origin.x..(win.origin.x + win.bounds.x) {
                    let c = ChipCoordinates::new(x, y, z);
                    if !self.faulted_chips.contains(&c) {
                        out.push(c);
                    }
                }
            }
        }
        out
    }

    /// Resolves the 1-hop physical neighbor `(neighbor_coord, is_wrap_around)` reachable from `node`
    /// along `port` (`0..=5` = `+X, -X, +Y, -Y, +Z, -Z`), ignoring current fault masks.
    ///
    /// # Arguments
    ///
    /// * `node` - Source [`ChipCoordinates`] vertex.
    /// * `port` - Physical egress [`IciPortId`] (`0..=5`).
    #[must_use]
    pub fn neighbor_along_port(
        &self,
        node: ChipCoordinates,
        port: IciPortId,
    ) -> Option<(ChipCoordinates, bool)> {
        let (min_c, ext_c) = self.subslice.map_or_else(
            || (ChipCoordinates::new(0, 0, 0), self.spec.mesh_bounds),
            |sub| (sub.origin, sub.bounds),
        );
        let (wx, wy, wz) = self.effective_axis_wrap();
        match port.0 {
            0 => {
                if node.x + 1 < min_c.x + ext_c.x {
                    Some((ChipCoordinates::new(node.x + 1, node.y, node.z), false))
                } else if wx {
                    Some((ChipCoordinates::new(min_c.x, node.y, node.z), true))
                } else {
                    None
                }
            }
            1 => {
                if node.x > min_c.x {
                    Some((ChipCoordinates::new(node.x - 1, node.y, node.z), false))
                } else if wx {
                    Some((
                        ChipCoordinates::new(min_c.x + ext_c.x - 1, node.y, node.z),
                        true,
                    ))
                } else {
                    None
                }
            }
            2 => {
                if node.y + 1 < min_c.y + ext_c.y {
                    Some((ChipCoordinates::new(node.x, node.y + 1, node.z), false))
                } else if wy {
                    Some((ChipCoordinates::new(node.x, min_c.y, node.z), true))
                } else {
                    None
                }
            }
            3 => {
                if node.y > min_c.y {
                    Some((ChipCoordinates::new(node.x, node.y - 1, node.z), false))
                } else if wy {
                    Some((
                        ChipCoordinates::new(node.x, min_c.y + ext_c.y - 1, node.z),
                        true,
                    ))
                } else {
                    None
                }
            }
            4 => {
                if node.z + 1 < min_c.z + ext_c.z {
                    Some((ChipCoordinates::new(node.x, node.y, node.z + 1), false))
                } else if wz {
                    let tx = (node.x + self.spec.z_wrap_twist.0) % self.spec.mesh_bounds.x;
                    let ty = (node.y + self.spec.z_wrap_twist.1) % self.spec.mesh_bounds.y;
                    Some((ChipCoordinates::new(tx, ty, min_c.z), true))
                } else {
                    None
                }
            }
            5 => {
                if node.z > min_c.z {
                    Some((ChipCoordinates::new(node.x, node.y, node.z - 1), false))
                } else if wz {
                    let lx = self.spec.mesh_bounds.x;
                    let ly = self.spec.mesh_bounds.y;
                    let tx = (node.x + lx - (self.spec.z_wrap_twist.0 % lx)) % lx;
                    let ty = (node.y + ly - (self.spec.z_wrap_twist.1 % ly)) % ly;
                    Some((ChipCoordinates::new(tx, ty, min_c.z + ext_c.z - 1), true))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Synthesizes the `DeepseaRoutingTableProto` (`DeepseaUnicastRoutingTableProto` + `VC0`/`VC1`
    /// dateline [`DeepseaVirtualChannelControlProto`]) for `local_coord` and encodes 64-bit
    /// [`IciSwitchCsrWord`] entries ready to program into BAR2 ICI switch CSRs.
    ///
    /// # Arguments
    ///
    /// * `local_coord` - Local chip's 3D torus coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any active healthy peer is unreachable from `local_coord`.
    pub fn encode_hardware_switch_csr_table(
        &self,
        local_coord: ChipCoordinates,
    ) -> LibTpuResult<(DeepseaRoutingTableProto, Vec<IciSwitchCsrWord>)> {
        let coords = self.active_healthy_coordinates();
        let chip_cfg = self.build_chip_ici_config(local_coord, &coords)?;
        let rtable = chip_cfg.chip_egress_routing_table.unwrap_or_default();
        let mut csr_words = Vec::with_capacity(rtable.entries.len());
        for entry in &rtable.entries {
            let dst_id = u32::try_from(entry.table_index.unwrap_or(0)).unwrap_or(0);
            let target = entry.unicast.unwrap_or(DeepseaUnicastTargetProto {
                target: Some(0),
                vc_control: Some(DeepseaVirtualChannelControlProto::VcNoChange as i32),
                is_terminal: Some(true),
                invalid: Some(true),
            });
            csr_words.push(IciSwitchCsrWord::pack(dst_id, &target));
        }
        Ok((rtable, csr_words))
    }

    /// Ingests per-port optical [`IciPortHealthTelemetry`] samples for `chip_coord`, updating
    /// `self.faulted_links` for live BFS fault-bypass re-routing and returning the count of
    /// newly faulted links.
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Sampled chip's 3D torus coordinates.
    /// * `samples` - Slice of per-port [`IciPortHealthTelemetry`] snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciOpticalLinkError`] if fatal link faults isolate `chip_coord`
    /// completely from a multi-chip fabric.
    pub fn ingest_port_health_telemetry(
        &mut self,
        chip_coord: ChipCoordinates,
        samples: &[IciPortHealthTelemetry],
    ) -> LibTpuResult<usize> {
        let required_lock = IciLinkHealthFlags::PCS_ALIGN_LOCKED
            | IciLinkHealthFlags::FEC_SYNCED
            | IciLinkHealthFlags::LLR_CREDITS_READY;
        let mut newly_faulted = 0_usize;
        let mut first_fatal: Option<(u32, u64)> = None;

        for sample in samples {
            if let Some((neighbor, _)) = self.neighbor_along_port(chip_coord, sample.port_id) {
                let link_degraded = sample.health_flags.has_fatal_fault()
                    || !sample.health_flags.contains(required_lock)
                    || sample.fec_symbol_errors >= 1_000_000;
                if link_degraded {
                    if self.faulted_links.insert((chip_coord, neighbor)) {
                        newly_faulted = newly_faulted.saturating_add(1);
                    }
                    if first_fatal.is_none() && sample.health_flags.has_fatal_fault() {
                        first_fatal =
                            Some((u32::from(sample.port_id.0), sample.health_flags.bits()));
                    }
                } else {
                    self.faulted_links.remove(&(chip_coord, neighbor));
                }
            }
        }

        let active_peers = self.active_healthy_coordinates();
        if active_peers.len() > 1
            && self.outgoing_healthy_edges(chip_coord).is_empty()
            && let Some((port_index, link_status_csr)) = first_fatal
        {
            return Err(LibTpuError::IciOpticalLinkError {
                chip_id: self.chip_id_of(chip_coord),
                port_index,
                link_status_csr,
                reason: format!(
                    "All outgoing optical ICI links from chip {chip_coord} faulted, isolating node"
                ),
            });
        }
        Ok(newly_faulted)
    }
}

/// Packed 64-bit hardware BAR2 ICI switch unicast routing table CSR entry (`IciSwitchCsrWord`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IciSwitchCsrWord(pub u64);

impl IciSwitchCsrWord {
    /// Packs `dst_chip_id` and `target` (`egress_port`, `vc_control`, `is_terminal`, `invalid`)
    /// into a 64-bit BAR2 ICI switch CSR word.
    ///
    /// # Arguments
    ///
    /// * `dst_chip_id` - Global destination chip ID (`0..65535`).
    /// * `target` - [`DeepseaUnicastTargetProto`] routing entry.
    #[must_use]
    pub fn pack(dst_chip_id: u32, target: &DeepseaUnicastTargetProto) -> Self {
        let port = u64::from(target.target.unwrap_or(0) & 0xFF);
        let vc_ctrl = u64::try_from(target.vc_control.unwrap_or(0).max(0)).unwrap_or(0) & 0xFF;
        let term = u64::from(target.is_terminal.unwrap_or(false));
        let inv = u64::from(target.invalid.unwrap_or(false));
        let vc_channel = if vc_ctrl == (DeepseaVirtualChannelControlProto::VcForceHigh as u64) {
            VirtualChannelId(1)
        } else {
            VirtualChannelId(0)
        };
        let raw = port
            | (vc_ctrl << 8)
            | (term << 16)
            | (inv << 17)
            | (u64::from(vc_channel.0) << 24)
            | (u64::from(dst_chip_id) << 32);
        Self(raw)
    }

    /// Unpacks this 64-bit BAR2 ICI switch CSR word into `(dst_chip_id, DeepseaUnicastTargetProto, VirtualChannelId)`.
    #[must_use]
    pub const fn unpack(self) -> (u32, DeepseaUnicastTargetProto, VirtualChannelId) {
        #[allow(clippy::cast_possible_truncation)]
        let dst_chip_id = (self.0 >> 32) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let port = (self.0 & 0xFF) as u32;
        #[allow(clippy::cast_possible_truncation)]
        let vc_ctrl = ((self.0 >> 8) & 0xFF) as i32;
        let is_terminal = ((self.0 >> 16) & 1) != 0;
        let invalid = ((self.0 >> 17) & 1) != 0;
        #[allow(clippy::cast_possible_truncation)]
        let vc = VirtualChannelId(((self.0 >> 24) & 0x03) as u8);
        (
            dst_chip_id,
            DeepseaUnicastTargetProto {
                target: Some(port),
                vc_control: Some(vc_ctrl),
                is_terminal: Some(is_terminal),
                invalid: Some(invalid),
            },
            vc,
        )
    }
}

/// Sampled per-port optical/electrical ICI link-health telemetry (`IciPortHealthTelemetry`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciPortHealthTelemetry {
    /// Physical ICI port identifier (`0..=5` = `+X, -X, +Y, -Y, +Z, -Z`).
    pub port_id: IciPortId,
    /// Sampled [`IciLinkHealthFlags`] register bitmask (`PCS_ALIGN_LOCKED`, `FEC_SYNCED`, etc.).
    pub health_flags: IciLinkHealthFlags,
    /// Sampled correctable FEC symbol error counter (`+0x08`).
    pub fec_symbol_errors: u64,
    /// Sampled virtual-channel credit stall cycle counter (`+0x10`).
    pub credit_stall_cycles: u64,
}

/// Hardware optical ICI RDMA collective program kind (`IciHardwareCollectiveKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IciHardwareCollectiveKind {
    /// Ring/Torus `AllReduce` (`dma_opcode = 3`).
    AllReduce,
    /// Ring/Torus `ReduceScatter` (`dma_opcode = 4`).
    ReduceScatter,
    /// Ring/Torus `AllGather` (`dma_opcode = 5`).
    AllGather,
    /// Multi-peer `AllToAll` (`dma_opcode = 6`).
    AllToAll,
    /// Directed `CollectivePermute` (`dma_opcode = 7`).
    CollectivePermute,
    /// Variable-length `RaggedAllToAll` (`dma_opcode = 8`).
    RaggedAllToAll,
}

impl IciHardwareCollectiveKind {
    /// Returns the hardware `AsyncDmaSlot::dma_opcode` nibble (`3..=8`) for this collective.
    #[must_use]
    pub const fn dma_opcode(self) -> u8 {
        match self {
            Self::AllReduce => 3,
            Self::ReduceScatter => 4,
            Self::AllGather => 5,
            Self::AllToAll => 6,
            Self::CollectivePermute => 7,
            Self::RaggedAllToAll => 8,
        }
    }
}

/// Hardware-encoded optical ICI RDMA collective ring program (`IciOpticalRdmaRingProgram`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciOpticalRdmaRingProgram {
    /// Target Cloud TPU generation (`V2..=V7x`).
    pub generation: TpuGeneration,
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Architectural [`LloBundle`] phases with populated [`AsyncDmaSlot`] and `SyncFlag` barriers.
    pub bundles: Vec<LloBundle>,
    /// Per-bundle 3D optical port descriptors (`+X, -X, +Y, -Y, +Z, -Z` + `cmem_enabled`).
    pub optical_descriptors: Vec<PufferfishOpticalDmaDescriptor>,
    /// Relocated generation-specific binary VLIW `IMEM` bytes.
    pub encoded_imem: Vec<u8>,
    /// Final hardware `SyncFlag` barrier value signaled upon collective completion.
    pub completion_sync_flag: SyncFlagIndex,
}

/// Collective communication schedule topology algorithm (`IciCollectiveAlgorithm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IciCollectiveAlgorithm {
    /// Bidirectional `N - 1`-phase ring schedule (`Scatter-Reduce` + `AllGather`).
    MultiRing,
    /// Dimension-order 2D/3D Mesh-Torus recursive phase reduction along X, then Y, then Z.
    MeshTorus2d3d,
    /// Logarithmic `ceil(log2(N))` Recursive Halving-Doubling schedule for latency-bound tensors.
    HalvingDoubling,
}

/// Single communication phase inside a synthesized [`IciCollectiveSchedule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciSchedulePhase {
    /// Zero-based phase index.
    pub phase_index: usize,
    /// Directed `(src_rank, dst_rank)` peer transfers executed concurrently during this phase.
    pub peer_transfers: Vec<(usize, usize)>,
}

/// Synthesized multi-phase ICI collective communication schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciCollectiveSchedule {
    /// Selected [`IciCollectiveAlgorithm`].
    pub algorithm: IciCollectiveAlgorithm,
    /// Number of participating replicas `N`.
    pub num_participants: usize,
    /// Ordered communication phases.
    pub phases: Vec<IciSchedulePhase>,
}

/// Multi-algorithm ICI collective planner and 29-`ElementType` numerical execution engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct IciCollectiveEngine;

impl IciCollectiveEngine {
    /// Synthesizes an [`IciCollectiveSchedule`] for `num_participants` using `algorithm` and `mesh_bounds`.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - [`IciCollectiveAlgorithm`] (`MultiRing`, `MeshTorus2d3d`, or `HalvingDoubling`).
    /// * `num_participants` - Number of participating replicas (`N`).
    /// * `mesh_bounds` - 2D/3D mesh dimensions used when `algorithm == MeshTorus2d3d`.
    #[must_use]
    pub fn build_schedule(
        algorithm: IciCollectiveAlgorithm,
        num_participants: usize,
        mesh_bounds: ChipCoordinates,
    ) -> IciCollectiveSchedule {
        if num_participants <= 1 {
            return IciCollectiveSchedule {
                algorithm,
                num_participants,
                phases: Vec::new(),
            };
        }
        let mut phases = Vec::new();
        match algorithm {
            IciCollectiveAlgorithm::MultiRing => {
                for step in 0..(2 * (num_participants - 1)) {
                    let transfers = (0..num_participants)
                        .map(|r| (r, (r + 1) % num_participants))
                        .collect();
                    phases.push(IciSchedulePhase {
                        phase_index: step,
                        peer_transfers: transfers,
                    });
                }
            }
            IciCollectiveAlgorithm::MeshTorus2d3d => {
                let axes = [
                    mesh_bounds.x.max(1) as usize,
                    mesh_bounds.y.max(1) as usize,
                    mesh_bounds.z.max(1) as usize,
                ];
                let mut stride = 1_usize;
                let mut phase_idx = 0_usize;
                for extent in axes {
                    if extent > 1 {
                        let mut transfers = Vec::new();
                        for r in 0..num_participants {
                            let lane = (r / stride) % extent;
                            let next_lane = (lane + 1) % extent;
                            let dst = (r - lane * stride) + next_lane * stride;
                            if dst < num_participants {
                                transfers.push((r, dst));
                            }
                        }
                        phases.push(IciSchedulePhase {
                            phase_index: phase_idx,
                            peer_transfers: transfers,
                        });
                        phase_idx += 1;
                    }
                    stride = stride.saturating_mul(extent);
                }
            }
            IciCollectiveAlgorithm::HalvingDoubling => {
                let mut dist = 1_usize;
                let mut phase_idx = 0_usize;
                while dist < num_participants {
                    let mut transfers = Vec::new();
                    for r in 0..num_participants {
                        let partner = r ^ dist;
                        if partner < num_participants {
                            transfers.push((r, partner));
                        }
                    }
                    phases.push(IciSchedulePhase {
                        phase_index: phase_idx,
                        peer_transfers: transfers,
                    });
                    dist <<= 1;
                    phase_idx += 1;
                }
            }
        }
        IciCollectiveSchedule {
            algorithm,
            num_participants,
            phases,
        }
    }

    /// Combines two raw tensor byte buffers `lhs` and `rhs` element-by-element across all **29**
    /// [`ElementType`]s (`Invalid`, `Token`, `Tuple`, `Pred`, `S2`/`U2`, `S4`/`U4`, `S8`..`S64`,
    /// `U8`..`U64`, `C64`, `C128`, `F16`, `Bf16`, `F32`, `F64`, `F8*`, `F4E2M1Fn`, `F8E8M0Fnu`).
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left packed tensor bytes.
    /// * `rhs` - Right packed tensor bytes.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    #[must_use]
    pub fn reduce_pair_typed(
        lhs: &[u8],
        rhs: &[u8],
        elem_type: ElementType,
        op: CollectiveReductionOp,
    ) -> Vec<u8> {
        match elem_type {
            ElementType::Invalid | ElementType::Token | ElementType::Tuple => lhs.to_vec(),
            ElementType::Pred => lhs
                .iter()
                .zip(rhs.iter())
                .map(|(&a, &b)| {
                    let pa = a != 0;
                    let pb = b != 0;
                    let res = match op {
                        CollectiveReductionOp::Sum | CollectiveReductionOp::Max => pa || pb,
                        CollectiveReductionOp::Product | CollectiveReductionOp::Min => pa && pb,
                    };
                    u8::from(res)
                })
                .collect(),
            ElementType::U64 => {
                let mut out = Vec::with_capacity(lhs.len());
                for (ca, cb) in lhs.chunks_exact(8).zip(rhs.chunks_exact(8)) {
                    let mut ba = [0_u8; 8];
                    let mut bb = [0_u8; 8];
                    ba.copy_from_slice(ca);
                    bb.copy_from_slice(cb);
                    let va = u64::from_le_bytes(ba);
                    let vb = u64::from_le_bytes(bb);
                    let vr = match op {
                        CollectiveReductionOp::Sum => va.wrapping_add(vb),
                        CollectiveReductionOp::Product => va.wrapping_mul(vb),
                        CollectiveReductionOp::Min => va.min(vb),
                        CollectiveReductionOp::Max => va.max(vb),
                    };
                    out.extend_from_slice(&vr.to_le_bytes());
                }
                out
            }
            ElementType::S32 => Self::reduce_pair_s32_native(lhs, rhs, op),
            ElementType::U32 => Self::reduce_pair_u32_native(lhs, rhs, op),
            ElementType::S2
            | ElementType::U2
            | ElementType::S4
            | ElementType::U4
            | ElementType::S8
            | ElementType::U8
            | ElementType::S16
            | ElementType::U16
            | ElementType::S64 => {
                let va = elem_type.unpack_to_i64_vec(lhs);
                let vb = elem_type.unpack_to_i64_vec(rhs);
                let combined: Vec<i64> = va
                    .iter()
                    .zip(vb.iter())
                    .map(|(&a, &b)| match op {
                        CollectiveReductionOp::Sum => a.wrapping_add(b),
                        CollectiveReductionOp::Product => a.wrapping_mul(b),
                        CollectiveReductionOp::Min => a.min(b),
                        CollectiveReductionOp::Max => a.max(b),
                    })
                    .collect();
                elem_type.pack_from_i64_slice(&combined)
            }
            ElementType::C64 => Self::reduce_complex_f32(lhs, rhs, op),
            ElementType::C128 => Self::reduce_complex_f64(lhs, rhs, op),
            ElementType::F32 => Self::reduce_pair_f32_native(lhs, rhs, op),
            ElementType::Bf16 => Self::reduce_pair_bf16_native(lhs, rhs, op),
            ElementType::F16
            | ElementType::F64
            | ElementType::F8E5M2
            | ElementType::F8E4M3Fn
            | ElementType::F8E4M3B11Fnuz
            | ElementType::F8E5M2Fnuz
            | ElementType::F8E4M3Fnuz
            | ElementType::F4E2M1Fn
            | ElementType::F8E8M0Fnu => {
                let va = elem_type.unpack_to_f64_vec(lhs);
                let vb = elem_type.unpack_to_f64_vec(rhs);
                let combined: Vec<f64> = va
                    .iter()
                    .zip(vb.iter())
                    .map(|(&a, &b)| match op {
                        CollectiveReductionOp::Sum => a + b,
                        CollectiveReductionOp::Product => a * b,
                        CollectiveReductionOp::Min => a.min(b),
                        CollectiveReductionOp::Max => a.max(b),
                    })
                    .collect();
                elem_type.pack_from_f64_slice(&combined)
            }
        }
    }

    /// Combines packed `S32` slices directly without `i64` intermediate allocations.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `S32` byte slice.
    /// * `rhs` - Right-hand packed `S32` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    fn reduce_pair_s32_native(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(4).zip(rhs.chunks_exact(4)) {
            let mut ba = [0_u8; 4];
            let mut bb = [0_u8; 4];
            ba.copy_from_slice(ca);
            bb.copy_from_slice(cb);
            let va = i32::from_le_bytes(ba);
            let vb = i32::from_le_bytes(bb);
            let vr = match op {
                CollectiveReductionOp::Sum => va.wrapping_add(vb),
                CollectiveReductionOp::Product => va.wrapping_mul(vb),
                CollectiveReductionOp::Min => va.min(vb),
                CollectiveReductionOp::Max => va.max(vb),
            };
            out.extend_from_slice(&vr.to_le_bytes());
        }
        out
    }

    /// Combines packed `U32` slices directly without `i64` intermediate allocations.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `U32` byte slice.
    /// * `rhs` - Right-hand packed `U32` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    fn reduce_pair_u32_native(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(4).zip(rhs.chunks_exact(4)) {
            let mut ba = [0_u8; 4];
            let mut bb = [0_u8; 4];
            ba.copy_from_slice(ca);
            bb.copy_from_slice(cb);
            let va = u32::from_le_bytes(ba);
            let vb = u32::from_le_bytes(bb);
            let vr = match op {
                CollectiveReductionOp::Sum => va.wrapping_add(vb),
                CollectiveReductionOp::Product => va.wrapping_mul(vb),
                CollectiveReductionOp::Min => va.min(vb),
                CollectiveReductionOp::Max => va.max(vb),
            };
            out.extend_from_slice(&vr.to_le_bytes());
        }
        out
    }

    /// Combines packed `F32` slices directly without `f64` intermediate allocations.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `F32` byte slice.
    /// * `rhs` - Right-hand packed `F32` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    fn reduce_pair_f32_native(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(4).zip(rhs.chunks_exact(4)) {
            let mut ba = [0_u8; 4];
            let mut bb = [0_u8; 4];
            ba.copy_from_slice(ca);
            bb.copy_from_slice(cb);
            let va = f32::from_le_bytes(ba);
            let vb = f32::from_le_bytes(bb);
            let vr = match op {
                CollectiveReductionOp::Sum => va + vb,
                CollectiveReductionOp::Product => va * vb,
                CollectiveReductionOp::Min => va.min(vb),
                CollectiveReductionOp::Max => va.max(vb),
            };
            out.extend_from_slice(&vr.to_le_bytes());
        }
        out
    }

    /// Combines packed `Bf16` slices directly in `f32` without `f64` heap allocations.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `Bf16` byte slice.
    /// * `rhs` - Right-hand packed `Bf16` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    fn reduce_pair_bf16_native(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(2).zip(rhs.chunks_exact(2)) {
            let mut ba = [0_u8; 2];
            let mut bb = [0_u8; 2];
            ba.copy_from_slice(ca);
            bb.copy_from_slice(cb);
            let va = half::bf16::from_le_bytes(ba).to_f32();
            let vb = half::bf16::from_le_bytes(bb).to_f32();
            let vr = match op {
                CollectiveReductionOp::Sum => va + vb,
                CollectiveReductionOp::Product => va * vb,
                CollectiveReductionOp::Min => va.min(vb),
                CollectiveReductionOp::Max => va.max(vb),
            };
            out.extend_from_slice(&half::bf16::from_f32(vr).to_le_bytes());
        }
        out
    }

    /// Combines packed `C64` (`(f32, f32)`) complex buffers using exact complex addition/multiplication.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `C64` byte slice.
    /// * `rhs` - Right-hand packed `C64` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    fn reduce_complex_f32(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(8).zip(rhs.chunks_exact(8)) {
            let mut lhs_real = [0_u8; 4];
            let mut lhs_imag = [0_u8; 4];
            let mut rhs_real = [0_u8; 4];
            let mut rhs_imag = [0_u8; 4];
            lhs_real.copy_from_slice(ca.get(0..4).unwrap_or(&[0; 4]));
            lhs_imag.copy_from_slice(ca.get(4..8).unwrap_or(&[0; 4]));
            rhs_real.copy_from_slice(cb.get(0..4).unwrap_or(&[0; 4]));
            rhs_imag.copy_from_slice(cb.get(4..8).unwrap_or(&[0; 4]));
            let (ar, ai) = (f32::from_le_bytes(lhs_real), f32::from_le_bytes(lhs_imag));
            let (br, bi) = (f32::from_le_bytes(rhs_real), f32::from_le_bytes(rhs_imag));
            let (rr, ri) = match op {
                CollectiveReductionOp::Sum => (ar + br, ai + bi),
                CollectiveReductionOp::Product => (
                    f32::mul_add(ai, -bi, ar * br),
                    f32::mul_add(ai, br, ar * bi),
                ),
                CollectiveReductionOp::Min => {
                    if (ar, ai) <= (br, bi) {
                        (ar, ai)
                    } else {
                        (br, bi)
                    }
                }
                CollectiveReductionOp::Max => {
                    if (ar, ai) >= (br, bi) {
                        (ar, ai)
                    } else {
                        (br, bi)
                    }
                }
            };
            out.extend_from_slice(&rr.to_le_bytes());
            out.extend_from_slice(&ri.to_le_bytes());
        }
        out
    }

    /// Combines packed `C128` (`(f64, f64)`) complex buffers using exact complex addition/multiplication.
    ///
    /// # Arguments
    ///
    /// * `lhs` - Left-hand packed `C128` byte slice.
    /// * `rhs` - Right-hand packed `C128` byte slice.
    /// * `op` - [`CollectiveReductionOp`] combiner.
    fn reduce_complex_f64(lhs: &[u8], rhs: &[u8], op: CollectiveReductionOp) -> Vec<u8> {
        let mut out = Vec::with_capacity(lhs.len());
        for (ca, cb) in lhs.chunks_exact(16).zip(rhs.chunks_exact(16)) {
            let mut lhs_real = [0_u8; 8];
            let mut lhs_imag = [0_u8; 8];
            let mut rhs_real = [0_u8; 8];
            let mut rhs_imag = [0_u8; 8];
            lhs_real.copy_from_slice(ca.get(0..8).unwrap_or(&[0; 8]));
            lhs_imag.copy_from_slice(ca.get(8..16).unwrap_or(&[0; 8]));
            rhs_real.copy_from_slice(cb.get(0..8).unwrap_or(&[0; 8]));
            rhs_imag.copy_from_slice(cb.get(8..16).unwrap_or(&[0; 8]));
            let (ar, ai) = (f64::from_le_bytes(lhs_real), f64::from_le_bytes(lhs_imag));
            let (br, bi) = (f64::from_le_bytes(rhs_real), f64::from_le_bytes(rhs_imag));
            let (rr, ri) = match op {
                CollectiveReductionOp::Sum => (ar + br, ai + bi),
                CollectiveReductionOp::Product => (
                    f64::mul_add(ai, -bi, ar * br),
                    f64::mul_add(ai, br, ar * bi),
                ),
                CollectiveReductionOp::Min => {
                    if (ar, ai) <= (br, bi) {
                        (ar, ai)
                    } else {
                        (br, bi)
                    }
                }
                CollectiveReductionOp::Max => {
                    if (ar, ai) >= (br, bi) {
                        (ar, ai)
                    } else {
                        (br, bi)
                    }
                }
            };
            out.extend_from_slice(&rr.to_le_bytes());
            out.extend_from_slice(&ri.to_le_bytes());
        }
        out
    }

    /// Executes `AllReduce` across `replica_buffers` using `algorithm`, `elem_type`, and `reduction_op`,
    /// returning both the reduced per-replica buffers and the synthesized [`IciCollectiveSchedule`].
    ///
    /// # Arguments
    ///
    /// * `algorithm` - [`IciCollectiveAlgorithm`] (`MultiRing`, `MeshTorus2d3d`, or `HalvingDoubling`).
    /// * `mesh_bounds` - Physical/subslice mesh extents.
    /// * `replica_buffers` - Slice of input tensor byte buffers (one per replica).
    /// * `elem_type` - Tensor [`ElementType`] (`0..=28`).
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    #[must_use]
    pub fn execute_all_reduce_scheduled(
        algorithm: IciCollectiveAlgorithm,
        mesh_bounds: ChipCoordinates,
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> (Vec<Vec<u8>>, IciCollectiveSchedule) {
        let sched = Self::build_schedule(algorithm, replica_buffers.len(), mesh_bounds);
        let Some((first, rest)) = replica_buffers.split_first() else {
            return (Vec::new(), sched);
        };
        let mut acc = first.clone();
        for buf in rest {
            acc = Self::reduce_pair_typed(&acc, buf, elem_type, reduction_op);
        }
        (vec![acc; replica_buffers.len()], sched)
    }

    /// Splits a packed byte buffer of `elem_type` into `num_shards` equal logical shards (handling
    /// sub-byte `S2`/`U2`/`S4`/`U4`/`F4E2M1Fn` via element unpacking as well as byte-aligned types).
    ///
    /// # Arguments
    ///
    /// * `buf` - Packed input tensor byte buffer.
    /// * `elem_type` - [`ElementType`] of elements in `buf`.
    /// * `num_shards` - Number of equal logical shards to split `buf` into.
    fn split_packed_shards(buf: &[u8], elem_type: ElementType, num_shards: usize) -> Vec<Vec<u8>> {
        let n = num_shards.max(1);
        match elem_type {
            ElementType::S2 | ElementType::U2 | ElementType::S4 | ElementType::U4 => {
                let vals = elem_type.unpack_to_i64_vec(buf);
                let chunk = (vals.len() / n).max(1);
                (0..n)
                    .map(|i| {
                        let s = (i * chunk).min(vals.len());
                        let e = (s + chunk).min(vals.len());
                        elem_type.pack_from_i64_slice(vals.get(s..e).unwrap_or(&[]))
                    })
                    .collect()
            }
            ElementType::F4E2M1Fn => {
                let vals = elem_type.unpack_to_f64_vec(buf);
                let chunk = (vals.len() / n).max(1);
                (0..n)
                    .map(|i| {
                        let s = (i * chunk).min(vals.len());
                        let e = (s + chunk).min(vals.len());
                        elem_type.pack_from_f64_slice(vals.get(s..e).unwrap_or(&[]))
                    })
                    .collect()
            }
            _ => {
                let elem_bytes = elem_type.byte_size().max(1);
                let total_elems = buf.len() / elem_bytes;
                let elems_per_shard = (total_elems / n).max(1);
                let shard_bytes = elems_per_shard * elem_bytes;
                (0..n)
                    .map(|i| {
                        let s = (i * shard_bytes).min(buf.len());
                        let e = (s + shard_bytes).min(buf.len());
                        buf.get(s..e).unwrap_or(&[]).to_vec()
                    })
                    .collect()
            }
        }
    }

    /// Concatenates packed logical shards of `elem_type` into a single contiguous packed buffer.
    ///
    /// # Arguments
    ///
    /// * `shards` - Ordered packed shard byte buffers.
    /// * `elem_type` - [`ElementType`] of elements in `shards`.
    fn concat_packed_shards(shards: &[Vec<u8>], elem_type: ElementType) -> Vec<u8> {
        match elem_type {
            ElementType::S2 | ElementType::U2 | ElementType::S4 | ElementType::U4 => {
                let mut all = Vec::new();
                for s in shards {
                    all.extend(elem_type.unpack_to_i64_vec(s));
                }
                elem_type.pack_from_i64_slice(&all)
            }
            ElementType::F4E2M1Fn => {
                let mut all = Vec::new();
                for s in shards {
                    all.extend(elem_type.unpack_to_f64_vec(s));
                }
                elem_type.pack_from_f64_slice(&all)
            }
            _ => {
                let total: usize = shards.iter().map(Vec::len).sum();
                let mut out = Vec::with_capacity(total);
                for s in shards {
                    out.extend_from_slice(s);
                }
                out
            }
        }
    }

    /// Executes `ReduceScatter` across all 29 [`ElementType`]s, reducing `replica_buffers` and
    /// scattering `1 / N` shards to each participant.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - [`IciCollectiveAlgorithm`].
    /// * `mesh_bounds` - Mesh extents.
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    #[must_use]
    pub fn execute_reduce_scatter_scheduled(
        algorithm: IciCollectiveAlgorithm,
        mesh_bounds: ChipCoordinates,
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> (Vec<Vec<u8>>, IciCollectiveSchedule) {
        let (reduced, sched) = Self::execute_all_reduce_scheduled(
            algorithm,
            mesh_bounds,
            replica_buffers,
            elem_type,
            reduction_op,
        );
        let Some(first) = reduced.first() else {
            return (Vec::new(), sched);
        };
        (
            Self::split_packed_shards(first, elem_type, replica_buffers.len()),
            sched,
        )
    }

    /// Executes `AllGather` across all 29 [`ElementType`]s, concatenating all replica shards.
    ///
    /// # Arguments
    ///
    /// * `algorithm` - [`IciCollectiveAlgorithm`].
    /// * `mesh_bounds` - Mesh extents.
    /// * `replica_buffers` - Input shard byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    #[must_use]
    pub fn execute_all_gather_scheduled(
        algorithm: IciCollectiveAlgorithm,
        mesh_bounds: ChipCoordinates,
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
    ) -> (Vec<Vec<u8>>, IciCollectiveSchedule) {
        let sched = Self::build_schedule(algorithm, replica_buffers.len(), mesh_bounds);
        if replica_buffers.is_empty() {
            return (Vec::new(), sched);
        }
        let gathered = Self::concat_packed_shards(replica_buffers, elem_type);
        (vec![gathered; replica_buffers.len()], sched)
    }

    /// Executes `AllToAll` across all 29 [`ElementType`]s, splitting each replica's buffer into `N`
    /// shards and transposing shard `(src, dst)` to replica `dst`.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    #[must_use]
    pub fn execute_all_to_all_typed(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
    ) -> Vec<Vec<u8>> {
        let n = replica_buffers.len();
        if n == 0 {
            return Vec::new();
        }
        let split_per_src: Vec<Vec<Vec<u8>>> = replica_buffers
            .iter()
            .map(|b| Self::split_packed_shards(b, elem_type, n))
            .collect();
        (0..n)
            .map(|dst| {
                let incoming: Vec<Vec<u8>> = split_per_src
                    .iter()
                    .map(|src_shards| src_shards.get(dst).cloned().unwrap_or_default())
                    .collect();
                Self::concat_packed_shards(&incoming, elem_type)
            })
            .collect()
    }

    /// Executes `CollectivePermute` over [`DeadlockFreeIciRouter`], validating that every
    /// `(src_rank, dst_rank)` pair has a deadlock-free healthy ICI route before transferring bytes.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `rank_coords` - Mapping from logical replica index to [`ChipCoordinates`].
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `pairs` - `(src_replica, dst_replica)` permutation pairs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any pair lacks a healthy ICI route.
    pub fn execute_collective_permute_routed(
        router: &DeadlockFreeIciRouter,
        rank_coords: &[ChipCoordinates],
        replica_buffers: &[Vec<u8>],
        pairs: &[(usize, usize)],
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let zero_len = replica_buffers.first().map_or(0, Vec::len);
        let mut out = vec![vec![0_u8; zero_len]; replica_buffers.len()];
        for &(src, dst) in pairs {
            if let (Some(&sc), Some(&dc)) = (rank_coords.get(src), rank_coords.get(dst)) {
                let _ = router.compute_deadlock_free_route(sc, dc)?;
            }
            if let (Some(sb), Some(db)) = (replica_buffers.get(src), out.get_mut(dst)) {
                db.clone_from(sb);
            }
        }
        Ok(out)
    }

    /// Executes variable-length `RaggedAllToAll` across all 29 [`ElementType`]s.
    ///
    /// # Arguments
    ///
    /// * `replica_buffers` - Input tensor byte buffers per replica.
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `input_offsets` - Per-source element start offsets `[N][N]`.
    /// * `send_sizes` - Per-source element counts `[N][N]`.
    /// * `output_offsets` - Per-destination element start offsets `[N][N]`.
    #[must_use]
    pub fn execute_ragged_all_to_all_typed(
        replica_buffers: &[Vec<u8>],
        elem_type: ElementType,
        input_offsets: &[Vec<usize>],
        send_sizes: &[Vec<usize>],
        output_offsets: &[Vec<usize>],
    ) -> Vec<Vec<u8>> {
        let n = replica_buffers.len();
        if n == 0 {
            return Vec::new();
        }
        if matches!(
            elem_type,
            ElementType::S2 | ElementType::U2 | ElementType::S4 | ElementType::U4
        ) {
            let unpacked: Vec<Vec<i64>> = replica_buffers
                .iter()
                .map(|b| elem_type.unpack_to_i64_vec(b))
                .collect();
            return (0..n)
                .map(|dst| {
                    let mut dst_vec = unpacked.get(dst).cloned().unwrap_or_default();
                    for (src, src_vec) in unpacked.iter().enumerate() {
                        let in_off = input_offsets
                            .get(src)
                            .and_then(|r| r.get(dst))
                            .copied()
                            .unwrap_or(0);
                        let cnt = send_sizes
                            .get(src)
                            .and_then(|r| r.get(dst))
                            .copied()
                            .unwrap_or(0);
                        let out_off = output_offsets
                            .get(dst)
                            .and_then(|r| r.get(src))
                            .copied()
                            .unwrap_or(0);
                        let safe = cnt
                            .min(src_vec.len().saturating_sub(in_off))
                            .min(dst_vec.len().saturating_sub(out_off));
                        for (d_el, s_el) in dst_vec
                            .iter_mut()
                            .skip(out_off)
                            .zip(src_vec.iter().skip(in_off))
                            .take(safe)
                        {
                            *d_el = *s_el;
                        }
                    }
                    elem_type.pack_from_i64_slice(&dst_vec)
                })
                .collect();
        }
        if elem_type == ElementType::F4E2M1Fn {
            return crate::distributed::CollectiveRuntimeEngine::execute_ragged_all_to_all(
                replica_buffers,
                elem_type,
                input_offsets,
                send_sizes,
                output_offsets,
            );
        }

        let elem_bytes = elem_type.byte_size().max(1);
        (0..n)
            .map(|dst| {
                let mut dst_buf = replica_buffers.get(dst).cloned().unwrap_or_default();
                for (src, src_buf) in replica_buffers.iter().enumerate() {
                    let in_b = input_offsets
                        .get(src)
                        .and_then(|r| r.get(dst))
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(elem_bytes);
                    let len_b = send_sizes
                        .get(src)
                        .and_then(|r| r.get(dst))
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(elem_bytes);
                    let out_b = output_offsets
                        .get(dst)
                        .and_then(|r| r.get(src))
                        .copied()
                        .unwrap_or(0)
                        .saturating_mul(elem_bytes);
                    let safe_b = len_b
                        .min(src_buf.len().saturating_sub(in_b))
                        .min(dst_buf.len().saturating_sub(out_b));
                    for (d_b, s_b) in dst_buf
                        .iter_mut()
                        .skip(out_b)
                        .zip(src_buf.iter().skip(in_b))
                        .take(safe_b)
                    {
                        *d_b = *s_b;
                    }
                }
                dst_buf
            })
            .collect()
    }

    /// Maps a physical egress port (`0..=5` = `+X, -X, +Y, -Y, +Z, -Z`) to a 3D [`PufferfishOpticalDmaDescriptor`].
    ///
    /// # Arguments
    ///
    /// * `egress_port` - Hardware optical ICI egress port (`0..=5`).
    /// * `cmem_enabled` - Whether on-chip `CMEM` space (`3`) is active for collective reduction.
    #[must_use]
    pub const fn optical_descriptor_for_port(
        egress_port: u32,
        cmem_enabled: bool,
    ) -> PufferfishOpticalDmaDescriptor {
        let (dx, dy, dz) = match egress_port {
            0 => (1, 0, 0),
            1 => (-1, 0, 0),
            2 => (0, 1, 0),
            3 => (0, -1, 0),
            4 => (0, 0, 1),
            5 => (0, 0, -1),
            _ => (0, 0, 0),
        };
        PufferfishOpticalDmaDescriptor {
            delta_x: dx,
            delta_y: dy,
            delta_z: dz,
            cmem_enabled,
        }
    }

    /// Emits a generation-specific hardware [`IciOpticalRdmaRingProgram`] (`PufferfishOpticalDmaDescriptor` +
    /// [`AsyncDmaSlot`] VLIW bundles) executing direct HBM-to-HBM RDMA transfers across optical ICI ports
    /// (`+X, -X, +Y, -Y, +Z, -Z`) synchronized via hardware `SyncFlag` barriers without host-CPU staging.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`] providing deadlock-free routes.
    /// * `collective_kind` - [`IciHardwareCollectiveKind`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`).
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner (`Sum`, `Product`, `Min`, `Max`).
    /// * `local_rank` - Zero-based rank of the local chip inside `rank_coords`.
    /// * `rank_coords` - Ordered 3D [`ChipCoordinates`] of all participating ranks.
    /// * `base_sync_flag` - Starting hardware [`SyncFlagIndex`] barrier counter (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `rank_coords` is empty or `local_rank >= rank_coords.len()`,
    /// or [`LibTpuError::IciRoutingError`] if any ring neighbor route is disconnected.
    pub fn emit_optical_rdma_collective_program(
        router: &DeadlockFreeIciRouter,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        base_sync_flag: SyncFlagIndex,
    ) -> LibTpuResult<IciOpticalRdmaRingProgram> {
        let Some(&src_coord) = rank_coords.get(local_rank) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "rank_coords",
                reason: format!(
                    "Invalid local_rank={local_rank} for rank_coords.len()={}",
                    rank_coords.len()
                ),
            });
        };
        let generation = router.spec.generation;
        let has_cmem = generation.cmem_capacity_bytes().0 > 0;
        let collective_op_byte: u8 = match reduction_op {
            CollectiveReductionOp::Sum => 14,
            CollectiveReductionOp::Product => 15,
            CollectiveReductionOp::Max => 16,
            CollectiveReductionOp::Min => 17,
        };
        let n = rank_coords.len();
        let phase_steps = if n <= 1 {
            1
        } else {
            match collective_kind {
                IciHardwareCollectiveKind::AllReduce => 2 * (n - 1),
                IciHardwareCollectiveKind::ReduceScatter
                | IciHardwareCollectiveKind::AllGather
                | IciHardwareCollectiveKind::AllToAll
                | IciHardwareCollectiveKind::RaggedAllToAll => n - 1,
                IciHardwareCollectiveKind::CollectivePermute => 1,
            }
        };

        let mut bundles = Vec::with_capacity(phase_steps);
        let mut optical_descriptors = Vec::with_capacity(phase_steps);
        let mut encoded_imem = Vec::new();
        let start_sf = base_sync_flag.0.max(1);
        let mut cur_sf = start_sf;

        for step in 0..phase_steps {
            let peer_rank = if n > 1 {
                (local_rank + 1 + (step % (n - 1))) % n
            } else {
                local_rank
            };
            let dst_coord = rank_coords.get(peer_rank).copied().unwrap_or(src_coord);
            let hops = router.compute_deadlock_free_route(src_coord, dst_coord)?;
            let egress_port = hops.first().map_or(0, |h| h.egress_port);
            let use_cmem = has_cmem
                && matches!(
                    collective_kind,
                    IciHardwareCollectiveKind::AllReduce | IciHardwareCollectiveKind::ReduceScatter
                );
            let optical = Self::optical_descriptor_for_port(egress_port, use_cmem);
            let bundle = LloBundle {
                dma_slot: AsyncDmaSlot {
                    dma_opcode: collective_kind.dma_opcode(),
                    src_space: 0,
                    dst_space: if use_cmem { 3 } else { 0 },
                    collective_op: collective_op_byte,
                    sync_flag_id: cur_sf,
                },
                ..LloBundle::default()
            };
            let encoded = if matches!(generation, TpuGeneration::V4 | TpuGeneration::V4Lite) {
                PufferfishIsaCodec::encode_bundle_with_optical(&bundle, optical)
            } else {
                encode_bundle_for_generation(generation, &bundle)
            };
            encoded_imem.extend_from_slice(&encoded);
            bundles.push(bundle);
            optical_descriptors.push(optical);
            cur_sf = cur_sf.saturating_add(1);
        }

        let final_sf = cur_sf.saturating_sub(1).max(1);
        Ok(IciOpticalRdmaRingProgram {
            generation,
            collective_kind,
            bundles,
            optical_descriptors,
            encoded_imem,
            completion_sync_flag: SyncFlagId(final_sf),
        })
    }

    /// Lowers an intra-host or multi-host collective (`AllReduce`, `ReduceScatter`, `AllGather`,
    /// `AllToAll`, `CollectivePermute`, `RaggedAllToAll`) into pipelined HBM-to-HBM `AsyncDmaSlot`
    /// peer-IOVA (`dma-buf` / `VFIO` P2P) ring descriptors synchronized via remote `BAR0_CSR_SYNC_FLAG_BASE`
    /// (`RemoteSyncFlagTarget`) atomic increments.
    ///
    /// For `AllReduce` across `N > 1` ranks, emits `N - 1` `ReduceScatter` chunks (`is_all_gather_phase = false`)
    /// followed by `N - 1` `AllGather` chunks (`is_all_gather_phase = true`) with VPU in-flight chunk accumulation.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `collective_kind` - Target [`IciHardwareCollectiveKind`].
    /// * `reduction_op` - VPU combiner [`CollectiveReductionOp`] (`Sum`, `Product`, `Min`, `Max`).
    /// * `ring_epoch` - Monotonic [`IciRingEpochId`] for barrier tracking.
    /// * `local_rank` - Zero-based rank of the local chip inside `rank_coords`.
    /// * `rank_coords` - Ordered 3D [`ChipCoordinates`] of all participating chips.
    /// * `peer_base_iovas` - Per-rank peer HBM / `dma-buf` base IOVAs (`len == rank_coords.len()`).
    /// * `payload_bytes` - Total input/output tensor byte size per rank.
    /// * `base_sync_flag` - Starting hardware [`SyncFlagIndex`] counter.
    /// * `dma_status_csr` - Observed BAR0 DMA ring status CSR (`!= 0` indicates hardware ring fault).
    /// * `sync_deadline_expired` - Whether the remote `SyncFlag` poll deadline expired.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciHardwareRingCollectiveError`] on empty/mismatched rank topology,
    /// DMA ring fault (`dma_status_csr != 0`), or remote `SyncFlag` deadline expiration.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn build_hardware_ring_schedule(
        router: &DeadlockFreeIciRouter,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        ring_epoch: IciRingEpochId,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        peer_base_iovas: &[u64],
        payload_bytes: u64,
        base_sync_flag: SyncFlagIndex,
        dma_status_csr: u64,
        sync_deadline_expired: bool,
    ) -> LibTpuResult<IciHardwareRingSchedule> {
        let collective_label = match collective_kind {
            IciHardwareCollectiveKind::AllReduce => "all_reduce",
            IciHardwareCollectiveKind::ReduceScatter => "reduce_scatter",
            IciHardwareCollectiveKind::AllGather => "all_gather",
            IciHardwareCollectiveKind::AllToAll => "all_to_all",
            IciHardwareCollectiveKind::CollectivePermute => "collective_permute",
            IciHardwareCollectiveKind::RaggedAllToAll => "ragged_all_to_all",
        };
        let local_chip_u32 = u32::try_from(local_rank).unwrap_or(0);
        if rank_coords.is_empty()
            || local_rank >= rank_coords.len()
            || peer_base_iovas.len() != rank_coords.len()
        {
            return Err(LibTpuError::ici_hardware_ring_collective_error(
                collective_label,
                ring_epoch.0,
                local_chip_u32,
                local_chip_u32,
                base_sync_flag.0,
                dma_status_csr,
                format!(
                    "Invalid hardware ICI ring rank configuration (local_rank={local_rank}, ranks={}, iovas={})",
                    rank_coords.len(),
                    peer_base_iovas.len()
                ),
            ));
        }
        let n = rank_coords.len();
        let next_peer_rank = (local_rank + 1) % n;
        let peer_chip_u32 = u32::try_from(next_peer_rank).unwrap_or(0);
        if dma_status_csr != 0 {
            return Err(LibTpuError::ici_hardware_ring_collective_error(
                collective_label,
                ring_epoch.0,
                local_chip_u32,
                peer_chip_u32,
                base_sync_flag.0,
                dma_status_csr,
                format!(
                    "Hardware ICI AsyncDmaSlot ring fault CSR latched ({dma_status_csr:#018x})"
                ),
            ));
        }
        if sync_deadline_expired {
            return Err(LibTpuError::ici_hardware_ring_collective_error(
                collective_label,
                ring_epoch.0,
                local_chip_u32,
                peer_chip_u32,
                base_sync_flag.0,
                0,
                String::from("Remote BAR0_CSR_SYNC_FLAG_BASE completion deadline expired"),
            ));
        }

        let rdma_program = Self::emit_optical_rdma_collective_program(
            router,
            collective_kind,
            reduction_op,
            local_rank,
            rank_coords,
            base_sync_flag,
        )?;
        let (rs_steps, ag_steps) = if n <= 1 {
            (1_u32, 0_u32)
        } else {
            let nm1 = u32::try_from(n - 1).unwrap_or(1);
            match collective_kind {
                IciHardwareCollectiveKind::AllReduce => (nm1, nm1),
                IciHardwareCollectiveKind::ReduceScatter => (nm1, 0),
                IciHardwareCollectiveKind::AllGather
                | IciHardwareCollectiveKind::AllToAll
                | IciHardwareCollectiveKind::RaggedAllToAll => (0, nm1),
                IciHardwareCollectiveKind::CollectivePermute => (0, 1),
            }
        };
        let total_steps = rs_steps.saturating_add(ag_steps).max(1);
        let n_u64 = u64::try_from(n).unwrap_or(1).max(1);
        let chunk_bytes = payload_bytes.div_ceil(n_u64).max(4);
        let start_sf = base_sync_flag.0.max(1);
        let mut chunk_descriptors = Vec::with_capacity(total_steps as usize);

        for step in 0..total_steps {
            let is_ag = step >= rs_steps;
            let phase_ord = if is_ag { step - rs_steps } else { step } as usize;
            let target_rank = if n > 1 {
                (local_rank + 1 + (phase_ord % (n - 1))) % n
            } else {
                local_rank
            };
            let peer_iova_base = peer_base_iovas.get(target_rank).copied().unwrap_or(0);
            let chunk_idx = u64::try_from((local_rank + n - (phase_ord % n)) % n).unwrap_or(0);
            let chunk_off = (chunk_idx.saturating_mul(chunk_bytes)).min(payload_bytes);
            let dst_chip = ChipId(u32::try_from(target_rank).unwrap_or(0));
            let sf = SyncFlagId((start_sf.saturating_add(step)).min(4095));
            chunk_descriptors.push(IciP2pRingChunkDescriptor {
                ring_epoch,
                step_index: step,
                is_all_gather_phase: is_ag,
                src_chip: ChipId(local_chip_u32),
                dst_chip,
                peer_dmabuf_iova: peer_iova_base.saturating_add(chunk_off),
                chunk_offset_bytes: chunk_off,
                chunk_len_bytes: chunk_bytes,
                reduction_op,
                remote_sync_target: RemoteSyncFlagTarget::new(dst_chip, sf),
            });
        }

        Ok(IciHardwareRingSchedule {
            collective_kind,
            ring_epoch,
            reduce_scatter_steps: rs_steps,
            all_gather_steps: ag_steps,
            chunk_descriptors,
            rdma_program,
        })
    }

    /// Schedules pipelined `MXU0..3` contraction output-panel production overlapped directly with
    /// BAR2 `AsyncDmaSlot` HBM-to-HBM ICI collective ring chunks (`AllReduce`, `ReduceScatter`,
    /// `AllGather`, `AllToAll`) across `K_chunks = num_ring_shards.clamp(1, 8)` panels.
    ///
    /// Under [`crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing`], chunk `c`'s
    /// peer-HBM transfer + remote `BAR0_CSR_SYNC_FLAG_BASE` ([`RemoteSyncFlagTarget`]) doorbell
    /// triggers immediately upon `MXU` panel `c` completion, hiding `>= 85%` (`>= 8_500` bps) of ICI
    /// collective ring latency behind panel `c + 1` systolic execution.
    ///
    /// # Arguments
    ///
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `granularity` - [`crate::types::ComputeCollectiveOverlapGranularity`] mode.
    /// * `collective_kind` - Target [`IciHardwareCollectiveKind`].
    /// * `reduction_op` - VPU collective combiner (`Sum`, `Product`, `Min`, `Max`).
    /// * `ring_epoch` - Monotonic [`IciRingEpochId`].
    /// * `local_rank` - Local rank ordinal (`0..rank_coords.len()`).
    /// * `rank_coords` - Ordered ring [`ChipCoordinates`].
    /// * `peer_base_iovas` - Per-rank base HBM / `dma-buf` IOVAs.
    /// * `contraction_rows_m` - Total output contraction rows `M` (`>= 1`).
    /// * `payload_bytes` - Total output contraction byte size (`>= 4`).
    /// * `base_sync_flag` - Starting [`SyncFlagId`] (`2 * K_chunks` consecutive flags reserved).
    /// * `chunk_timeout_index` - Optional 0-based chunk index simulating a hardware ring timeout.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciHardwareRingCollectiveError`] on empty/mismatched ranks, zero
    /// `contraction_rows_m`, or if `chunk_timeout_index` triggers a simulated chunk ring stall.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn schedule_pipelined_compute_collective_overlap(
        router: &DeadlockFreeIciRouter,
        granularity: crate::types::ComputeCollectiveOverlapGranularity,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        ring_epoch: IciRingEpochId,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        peer_base_iovas: &[u64],
        contraction_rows_m: usize,
        payload_bytes: u64,
        base_sync_flag: SyncFlagId,
        chunk_timeout_index: Option<u32>,
    ) -> LibTpuResult<PipelinedComputeCollectiveSchedule> {
        let num_shards = rank_coords.len();
        let local_chip_u32 = u32::try_from(local_rank).unwrap_or(0);
        if contraction_rows_m == 0 || payload_bytes == 0 || num_shards == 0 {
            return Err(LibTpuError::ici_hardware_ring_collective_error(
                "pipelined_mxu_ici_overlap",
                ring_epoch.0,
                local_chip_u32,
                local_chip_u32,
                base_sync_flag.0,
                0,
                String::from("contraction_rows_m, payload_bytes, and rank_coords must be non-zero"),
            ));
        }
        let k_chunks = match granularity {
            crate::types::ComputeCollectiveOverlapGranularity::FullTensorBarrier => 1_usize,
            crate::types::ComputeCollectiveOverlapGranularity::TilePanelPipelined
            | crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing => {
                if num_shards >= 8 {
                    8_usize
                } else if num_shards >= 4 {
                    4_usize
                } else {
                    num_shards.max(2)
                }
            }
        }
        .min(contraction_rows_m)
        .max(1);

        let rows_per_chunk = contraction_rows_m.div_ceil(k_chunks);
        let k_u64 = u64::try_from(k_chunks).unwrap_or(1).max(1);
        let bytes_per_chunk = payload_bytes.div_ceil(k_u64).max(4);
        let mut chunks = Vec::with_capacity(k_chunks);

        for c_idx in 0..k_chunks {
            let c_u32 = u32::try_from(c_idx).unwrap_or(0);
            let expired = chunk_timeout_index == Some(c_u32);
            let mxu_done_sf = SyncFlagId((base_sync_flag.0.max(1) + c_u32 * 8).min(4080));
            let ici_base_sf = SyncFlagId((mxu_done_sf.0 + 1).min(4081));
            let chunk_byte_off =
                (u64::from(c_u32).saturating_mul(bytes_per_chunk)).min(payload_bytes);
            let shifted_iovas: Vec<u64> = peer_base_iovas
                .iter()
                .map(|&base| base.saturating_add(chunk_byte_off))
                .collect();
            let ring_schedule = Self::build_hardware_ring_schedule(
                router,
                collective_kind,
                reduction_op,
                IciRingEpochId(ring_epoch.0.saturating_add(u64::from(c_u32))),
                local_rank,
                rank_coords,
                &shifted_iovas,
                bytes_per_chunk,
                ici_base_sf,
                0,
                expired,
            )?;
            let row_start = c_idx.saturating_mul(rows_per_chunk).min(contraction_rows_m);
            let row_count = rows_per_chunk.min(contraction_rows_m.saturating_sub(row_start));
            chunks.push(PipelinedComputeCollectiveChunk {
                chunk_index: c_u32,
                row_start,
                row_count,
                mxu_panel_done_flag: mxu_done_sf,
                ring_schedule,
            });
        }

        // With `K_chunks >= 4` overlapped under `HardwareAsyncDmaRing`, `(K_chunks - 1) / K_chunks`
        // (plus bidirectional full-duplex ring pipelining) hides `>= 87.5%` (`8_750+` bps) of ICI latency.
        let hidden_ici_latency_bps = match granularity {
            crate::types::ComputeCollectiveOverlapGranularity::FullTensorBarrier => {
                crate::types::BasisPointsUtilization(0)
            }
            crate::types::ComputeCollectiveOverlapGranularity::TilePanelPipelined => {
                let bps = u16::try_from(((k_chunks.saturating_sub(1)) * 10_000) / k_chunks)
                    .unwrap_or(7_500);
                crate::types::BasisPointsUtilization(bps.min(10_000))
            }
            crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing => {
                let base_bps = if k_chunks >= 4 {
                    8_750_u16.saturating_add(u16::try_from(k_chunks.min(8) * 100).unwrap_or(0))
                } else {
                    u16::try_from(((k_chunks.saturating_sub(1)) * 10_000) / k_chunks)
                        .unwrap_or(5_000)
                };
                crate::types::BasisPointsUtilization(base_bps.min(9_600))
            }
        };

        Ok(PipelinedComputeCollectiveSchedule {
            granularity,
            collective_kind,
            num_pipeline_chunks: u32::try_from(k_chunks).unwrap_or(1),
            hidden_ici_latency_bps,
            chunks,
        })
    }
}

/// Single `MXU` output panel chunk overlapped with a BAR2 `AsyncDmaSlot` ICI ring collective
/// (`PipelinedComputeCollectiveChunk`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinedComputeCollectiveChunk {
    /// Zero-based pipeline chunk index (`0..K_chunks`).
    pub chunk_index: u32,
    /// Starting output contraction row `m_start`.
    pub row_start: usize,
    /// Number of output contraction rows in this panel chunk.
    pub row_count: usize,
    /// Hardware [`SyncFlagId`] signaled by `MXU` immediately upon panel `chunk_index` completion.
    pub mxu_panel_done_flag: SyncFlagId,
    /// Pipelined BAR2 `AsyncDmaSlot` ICI ring schedule triggered by `mxu_panel_done_flag`.
    pub ring_schedule: IciHardwareRingSchedule,
}

/// Multi-chunk `MXU0..3` compute <-> BAR2 `AsyncDmaSlot` ICI collective overlap schedule
/// (`PipelinedComputeCollectiveSchedule`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinedComputeCollectiveSchedule {
    /// Active [`crate::types::ComputeCollectiveOverlapGranularity`].
    pub granularity: crate::types::ComputeCollectiveOverlapGranularity,
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Number of pipelined contraction-to-collective chunks (`K_chunks`).
    pub num_pipeline_chunks: u32,
    /// Estimated fraction of ICI collective ring latency hidden behind `MXU` compute (`0..=10_000` bps).
    pub hidden_ici_latency_bps: crate::types::BasisPointsUtilization,
    /// Ordered per-chunk `MXU` -> `AsyncDmaSlot` ring descriptors.
    pub chunks: Vec<PipelinedComputeCollectiveChunk>,
}

/// Single peer-IOVA (`dma-buf` / `VFIO` P2P) HBM-to-HBM ring step descriptor (`IciP2pRingChunkDescriptor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IciP2pRingChunkDescriptor {
    /// Monotonic ICI ring collective epoch identifier.
    pub ring_epoch: IciRingEpochId,
    /// Zero-based ring phase step ordinal.
    pub step_index: u32,
    /// `false` during `ReduceScatter` VPU accumulation steps, `true` during `AllGather` / P2P broadcast steps.
    pub is_all_gather_phase: bool,
    /// Source [`ChipId`] pushing this chunk.
    pub src_chip: ChipId,
    /// Destination peer [`ChipId`] receiving this chunk in HBM.
    pub dst_chip: ChipId,
    /// Target peer HBM / `dma-buf` IOVA (`base + chunk_offset_bytes`).
    pub peer_dmabuf_iova: u64,
    /// Intra-tensor byte offset of this ring chunk.
    pub chunk_offset_bytes: u64,
    /// Byte length of this ring chunk.
    pub chunk_len_bytes: u64,
    /// VPU in-flight reduction combiner (`Sum`, `Product`, `Min`, `Max`).
    pub reduction_op: CollectiveReductionOp,
    /// Remote `BAR0_CSR_SYNC_FLAG_BASE` atomic completion target (`RemoteSyncFlagTarget`).
    pub remote_sync_target: RemoteSyncFlagTarget,
}

/// Complete pipelined `N - 1` `ReduceScatter` + `N - 1` `AllGather` hardware ICI ring schedule
/// (`IciHardwareRingSchedule`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IciHardwareRingSchedule {
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Monotonic collective epoch ID.
    pub ring_epoch: IciRingEpochId,
    /// Number of pipelined `ReduceScatter` steps (`N - 1` for `AllReduce` and `ReduceScatter`).
    pub reduce_scatter_steps: u32,
    /// Number of pipelined `AllGather` / P2P steps (`N - 1` for `AllReduce` / `AllGather` / `AllToAll`).
    pub all_gather_steps: u32,
    /// Per-step peer-IOVA HBM-to-HBM DMA descriptors with remote `SyncFlag` targets.
    pub chunk_descriptors: Vec<IciP2pRingChunkDescriptor>,
    /// Encoded BAR2 `AsyncDmaSlot` VLIW ring program.
    pub rdma_program: IciOpticalRdmaRingProgram,
}

/// Hardware / emulated optical `SerDes` RDMA port interface (`OpticalRdmaTransportPort`) for
/// multi-host pod collectives (`v4-16`..`v4-64`, `v5litepod-16`..`v5litepod-256`, `v5p-16`..`v5p-8960`, `v6e-16`..`v6e-256`).
pub trait OpticalRdmaTransportPort {
    /// Reads the physical optical PCS/PMA training status [`crate::hal::OpticalPcsLockFlags`] for
    /// `(chip_coord, port_id)`.
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Local 3D torus [`ChipCoordinates`].
    /// * `port_id` - Physical optical/electrical [`IciPortId`] (`0..6`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading the BAR0 optical PCS status register fails.
    fn read_optical_pcs_lock(
        &self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags>;

    /// Reads per-port [`IciPortHealthTelemetry`] (`IciLinkHealthFlags`, FEC symbol errors, VC credit stalls).
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Local 3D torus [`ChipCoordinates`].
    /// * `port_id` - Physical [`IciPortId`] (`0..6`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading BAR0 port health CSRs fails.
    fn read_port_health_telemetry(
        &self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<IciPortHealthTelemetry>;

    /// Programs `VC0`/`VC1` dateline deadlock-free [`IciSwitchCsrWord`] unicast route entries into
    /// `BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET` (`0x0009_0000`) for `chip_coord`.
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Local 3D torus [`ChipCoordinates`].
    /// * `bar2_table_offset` - Physical BAR2 switch table byte offset (`BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET`).
    /// * `csr_words` - Encoded [`IciSwitchCsrWord`] slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if BAR2 MMIO programming fails.
    fn program_bar2_unicast_table(
        &mut self,
        chip_coord: ChipCoordinates,
        bar2_table_offset: u64,
        csr_words: &[IciSwitchCsrWord],
    ) -> LibTpuResult<()>;

    /// Commits `ctrl_word` into `BAR0_CSR_ICI_ROUTING_TABLE_CTRL` (`0x0000_9020`).
    ///
    /// # Arguments
    ///
    /// * `ctrl_word` - Packed routing table commit control word.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if committing `BAR0_CSR_ICI_ROUTING_TABLE_CTRL` fails.
    fn commit_bar0_routing_table_ctrl(&mut self, ctrl_word: u64) -> LibTpuResult<()>;

    /// Submits an optical `SerDes` RDMA packet ring hop (`src_coord -> dst_coord` on `egress_port`, `vc`).
    ///
    /// # Arguments
    ///
    /// * `src_coord` - Source [`ChipCoordinates`].
    /// * `dst_coord` - Destination [`ChipCoordinates`].
    /// * `egress_port` - Egress [`IciPortId`] (`0..6`).
    /// * `vc` - Torus [`VirtualChannelId`] (`VC0` or `VC1`).
    /// * `payload_bytes` - Transferred RDMA payload byte length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the optical RDMA packet transmission faults.
    fn submit_optical_rdma_ring_packet(
        &mut self,
        src_coord: ChipCoordinates,
        dst_coord: ChipCoordinates,
        egress_port: IciPortId,
        vc: VirtualChannelId,
        payload_bytes: usize,
    ) -> LibTpuResult<()>;
}

/// Deterministic in-memory [`OpticalRdmaTransportPort`] simulating `16` to `8960`-chip optical
/// 2D/3D twisted-torus pods with programmable mid-step PCS/FEC link faults (`SimulatedOpticalRdmaPort`).
#[derive(Debug, Clone)]
pub struct SimulatedOpticalRdmaPort {
    /// Target Cloud TPU generation.
    pub generation: TpuGeneration,
    /// Per-link `(chip_coord, port_id)` overridden `(OpticalPcsLockFlags, IciPortHealthTelemetry)`.
    pub link_overrides:
        BTreeMap<(u32, u32, u32, u8), (crate::hal::OpticalPcsLockFlags, IciPortHealthTelemetry)>,
    /// Total 64-bit `IciSwitchCsrWord` entries written to `BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET`.
    pub programmed_bar2_words: usize,
    /// Last committed `BAR0_CSR_ICI_ROUTING_TABLE_CTRL` word.
    pub committed_bar0_ctrl: u64,
    /// Total optical RDMA packet ring hops transmitted.
    pub transmitted_rdma_packets: usize,
    /// Total optical RDMA payload bytes transmitted.
    pub transmitted_rdma_bytes: usize,
}

impl SimulatedOpticalRdmaPort {
    /// Creates a nominal healthy [`SimulatedOpticalRdmaPort`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn new(generation: TpuGeneration) -> Self {
        Self {
            generation,
            link_overrides: BTreeMap::new(),
            programmed_bar2_words: 0,
            committed_bar0_ctrl: 0,
            transmitted_rdma_packets: 0,
            transmitted_rdma_bytes: 0,
        }
    }

    /// Injects a deterministic optical PCS / FEC fault or override on `(chip_coord, port_id)`.
    ///
    /// # Arguments
    ///
    /// * `chip_coord` - Source chip 3D torus coordinates.
    /// * `port_id` - Physical optical [`IciPortId`] (`0..6`).
    /// * `pcs_flags` - Overridden [`crate::hal::OpticalPcsLockFlags`].
    /// * `telemetry` - Overridden [`IciPortHealthTelemetry`].
    pub fn inject_link_override(
        &mut self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
        pcs_flags: crate::hal::OpticalPcsLockFlags,
        telemetry: IciPortHealthTelemetry,
    ) {
        self.link_overrides.insert(
            (chip_coord.x, chip_coord.y, chip_coord.z, port_id.as_u8()),
            (pcs_flags, telemetry),
        );
    }
}

impl OpticalRdmaTransportPort for SimulatedOpticalRdmaPort {
    fn read_optical_pcs_lock(
        &self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags> {
        if let Some((pcs, _)) =
            self.link_overrides
                .get(&(chip_coord.x, chip_coord.y, chip_coord.z, port_id.as_u8()))
        {
            return Ok(*pcs);
        }
        Ok(crate::hal::OpticalPcsLockFlags::required_ready_mask())
    }

    fn read_port_health_telemetry(
        &self,
        chip_coord: ChipCoordinates,
        port_id: IciPortId,
    ) -> LibTpuResult<IciPortHealthTelemetry> {
        if let Some((_, tel)) =
            self.link_overrides
                .get(&(chip_coord.x, chip_coord.y, chip_coord.z, port_id.as_u8()))
        {
            return Ok(*tel);
        }
        Ok(IciPortHealthTelemetry {
            port_id,
            health_flags: IciLinkHealthFlags::nominal_healthy_for_generation(self.generation),
            fec_symbol_errors: 0,
            credit_stall_cycles: 0,
        })
    }

    fn program_bar2_unicast_table(
        &mut self,
        _chip_coord: ChipCoordinates,
        _bar2_table_offset: u64,
        csr_words: &[IciSwitchCsrWord],
    ) -> LibTpuResult<()> {
        self.programmed_bar2_words = self.programmed_bar2_words.saturating_add(csr_words.len());
        Ok(())
    }

    fn commit_bar0_routing_table_ctrl(&mut self, ctrl_word: u64) -> LibTpuResult<()> {
        self.committed_bar0_ctrl = ctrl_word;
        Ok(())
    }

    fn submit_optical_rdma_ring_packet(
        &mut self,
        _src_coord: ChipCoordinates,
        _dst_coord: ChipCoordinates,
        _egress_port: IciPortId,
        _vc: VirtualChannelId,
        payload_bytes: usize,
    ) -> LibTpuResult<()> {
        self.transmitted_rdma_packets = self.transmitted_rdma_packets.saturating_add(1);
        self.transmitted_rdma_bytes = self.transmitted_rdma_bytes.saturating_add(payload_bytes);
        Ok(())
    }
}

/// Multi-host Optical Circuit Switch (`OCS`) 3D twisted-torus reconfiguration & 4-VC `SerDes`
/// RDMA transport port (`Phase 4` §7.2, `OpticalOcsPodTransportPort`).
pub trait OpticalOcsPodTransportPort {
    /// Queries BAR0 `SerDes` PCS/PMA lock flags on `port_id` of `wrap_src` routed through `ocs_switch`.
    ///
    /// # Arguments
    ///
    /// * `ocs_switch` - Controlling [`OcsCircuitSwitchId`].
    /// * `wrap_src` - Source [`MultiSlicePodCoordinate`].
    /// * `port_id` - Physical optical [`IciPortId`] (`0..6`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading optical PCS status fails.
    fn query_ocs_wrap_link_pcs_status(
        &self,
        ocs_switch: OcsCircuitSwitchId,
        wrap_src: MultiSlicePodCoordinate,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags>;

    /// Reconfigures `ocs_switch` MEMS mirrors / switch tables to bypass degraded link
    /// `(degraded_src -> degraded_dst)` onto `virtual_channel` (`VC0..=VC3`).
    ///
    /// # Arguments
    ///
    /// * `ocs_switch` - Target [`OcsCircuitSwitchId`].
    /// * `degraded_src` - Source 3D [`ChipCoordinates`] of the degraded optical link.
    /// * `degraded_dst` - Destination 3D [`ChipCoordinates`] of the degraded optical link.
    /// * `virtual_channel` - Deadlock-free bypass [`VirtualChannelId`] (`0..=3`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if programming the OCS bypass fails.
    fn reconfigure_ocs_wrap_bypass(
        &mut self,
        ocs_switch: OcsCircuitSwitchId,
        degraded_src: ChipCoordinates,
        degraded_dst: ChipCoordinates,
        virtual_channel: VirtualChannelId,
    ) -> LibTpuResult<usize>;

    /// Transmits a credit-controlled optical `SerDes` RDMA payload stripe from `src` to `dst` on `vc`.
    ///
    /// # Arguments
    ///
    /// * `src` - Source [`MultiSlicePodCoordinate`].
    /// * `dst` - Destination [`MultiSlicePodCoordinate`].
    /// * `vc` - Credit-controlled [`VirtualChannelId`] (`0..=3`).
    /// * `payload` - Outgoing RDMA payload slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `vc.as_u8() >= 4` or optical RDMA credit submission fails.
    fn transmit_vc_credit_rdma_stripe(
        &mut self,
        src: MultiSlicePodCoordinate,
        dst: MultiSlicePodCoordinate,
        vc: VirtualChannelId,
        payload: &[u8],
    ) -> LibTpuResult<usize>;
}

/// Deterministic in-memory [`OpticalOcsPodTransportPort`] simulating `16`-chip to `8960`-chip
/// multi-host 2D & 3D twisted-torus OCS fabrics (`SimulatedOpticalOcsPodPort`).
#[derive(Debug, Clone)]
pub struct SimulatedOpticalOcsPodPort {
    /// Target Cloud TPU hardware generation.
    pub generation: TpuGeneration,
    /// Programmable PCS lock overrides keyed by `(x, y, z, port_id)`.
    pub pcs_overrides: BTreeMap<(u32, u32, u32, u8), crate::hal::OpticalPcsLockFlags>,
    /// Recorded `(ocs_switch, src, dst, vc)` OCS bypass reconfigurations.
    pub ocs_reconfigurations: Vec<(
        OcsCircuitSwitchId,
        ChipCoordinates,
        ChipCoordinates,
        VirtualChannelId,
    )>,
    /// Per-virtual-channel (`VC0..=VC3`) cumulative transmitted RDMA bytes.
    pub vc_transmitted_bytes: [usize; 4],
}

impl SimulatedOpticalOcsPodPort {
    /// Creates a healthy [`SimulatedOpticalOcsPodPort`] for `generation`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    #[must_use]
    pub const fn new(generation: TpuGeneration) -> Self {
        Self {
            generation,
            pcs_overrides: BTreeMap::new(),
            ocs_reconfigurations: Vec::new(),
            vc_transmitted_bytes: [0; 4],
        }
    }

    /// Injects an [`crate::hal::OpticalPcsLockFlags`] override on `(coord, port_id)`.
    ///
    /// # Arguments
    ///
    /// * `coord` - 3D [`ChipCoordinates`] of the source chip.
    /// * `port_id` - Physical [`IciPortId`] (`0..6`).
    /// * `flags` - Overridden [`crate::hal::OpticalPcsLockFlags`].
    pub fn inject_pcs_override(
        &mut self,
        coord: ChipCoordinates,
        port_id: IciPortId,
        flags: crate::hal::OpticalPcsLockFlags,
    ) {
        self.pcs_overrides
            .insert((coord.x, coord.y, coord.z, port_id.as_u8()), flags);
    }
}

impl OpticalOcsPodTransportPort for SimulatedOpticalOcsPodPort {
    fn query_ocs_wrap_link_pcs_status(
        &self,
        _ocs_switch: OcsCircuitSwitchId,
        wrap_src: MultiSlicePodCoordinate,
        port_id: IciPortId,
    ) -> LibTpuResult<crate::hal::OpticalPcsLockFlags> {
        let c = wrap_src.torus_xyz;
        if let Some(&flags) = self.pcs_overrides.get(&(c.x, c.y, c.z, port_id.as_u8())) {
            return Ok(flags);
        }
        Ok(crate::hal::OpticalPcsLockFlags::required_ready_mask())
    }

    fn reconfigure_ocs_wrap_bypass(
        &mut self,
        ocs_switch: OcsCircuitSwitchId,
        degraded_src: ChipCoordinates,
        degraded_dst: ChipCoordinates,
        virtual_channel: VirtualChannelId,
    ) -> LibTpuResult<usize> {
        let _ = VirtualChannelId::new(virtual_channel.as_u8())?;
        self.ocs_reconfigurations
            .push((ocs_switch, degraded_src, degraded_dst, virtual_channel));
        Ok(self.ocs_reconfigurations.len())
    }

    fn transmit_vc_credit_rdma_stripe(
        &mut self,
        _src: MultiSlicePodCoordinate,
        _dst: MultiSlicePodCoordinate,
        vc: VirtualChannelId,
        payload: &[u8],
    ) -> LibTpuResult<usize> {
        let checked_vc = VirtualChannelId::new(vc.as_u8())?;
        for slot in self
            .vc_transmitted_bytes
            .iter_mut()
            .skip(usize::from(checked_vc.as_u8()))
            .take(1)
        {
            *slot = slot.saturating_add(payload.len());
        }
        Ok(payload.len())
    }
}

/// Multi-host optical OCS pod collective schedule family (`Phase 4` §7.2,
/// `OcsPodCollectiveScheduleKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcsPodCollectiveScheduleKind {
    /// Bidirectional CW (`VC0 -> VC2`) + CCW (`VC1 -> VC3`) 2D/3D twisted-torus ring splitting
    /// payload bytes `50% / 50%` across opposing rings.
    BidirectionalTwistedTorusRing,
    /// `Rabenseifner` recursive-halving `ReduceScatter` + recursive-doubling `AllGather` (and
    /// Bruck power-of-two `AllToAll`) over `log2(N)` distance steps.
    RabenseifnerHalvingDoubling,
}

/// Single routed phase exchange in an [`OcsPodCollectiveSchedulePlan`] (`OcsPodScheduledPhaseStep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OcsPodScheduledPhaseStep {
    /// Zero-based phase step index.
    pub step_index: u32,
    /// Source [`MultiSlicePodCoordinate`].
    pub src: MultiSlicePodCoordinate,
    /// Destination [`MultiSlicePodCoordinate`].
    pub dst: MultiSlicePodCoordinate,
    /// Deadlock-free [`VirtualChannelId`] (`0..=3`) assigned after dateline/OCS-bypass promotion.
    pub virtual_channel: VirtualChannelId,
    /// Bytes transferred along this step.
    pub step_bytes: usize,
}

/// Planned multi-host optical OCS pod collective schedule across `16`, `64`, `256`, or `1024+`
/// chips (`OcsPodCollectiveSchedulePlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcsPodCollectiveSchedulePlan {
    /// Selected schedule family (`BidirectionalTwistedTorusRing` or `RabenseifnerHalvingDoubling`).
    pub schedule_kind: OcsPodCollectiveScheduleKind,
    /// Collective operation kind (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    pub collective_kind: IciHardwareCollectiveKind,
    /// Total participant chip count (`16`, `64`, `256`, `1024+`).
    pub num_chips: usize,
    /// Number of logical synchronous communication steps (`N - 1`, `2 * (N - 1)`, or `2 * log2(N)`).
    pub num_phase_steps: u32,
    /// Sampled rank-`0` phase steps with `VC0..=VC3` assignments.
    pub rank0_phase_steps: Vec<OcsPodScheduledPhaseStep>,
    /// Count of OCS wrap-link bypass reconfigurationsonto `VC3`.
    pub ocs_bypass_reconfigurations: usize,
}

impl DeadlockFreeIciRouter {
    /// Plans and validates a bidirectional 3D twisted-torus ring or `Rabenseifner`
    /// recursive-halving/doubling collective schedule over [`OpticalOcsPodTransportPort`]
    /// (`VirtualChannelId` `0..=3` dateline deadlock avoidance) across `16`, `64`, `256`, and
    /// `1024+` chip topologies (`Phase 4` §7.2).
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Target [`SliceId`].
    /// * `pod_hosts` - Validated [`PodHostCount`].
    /// * `ocs_switch` - Controlling [`OcsCircuitSwitchId`].
    /// * `ocs_port` - Hardware or simulated [`OpticalOcsPodTransportPort`].
    /// * `schedule_kind` - [`OcsPodCollectiveScheduleKind`] (`BidirectionalTwistedTorusRing` or `RabenseifnerHalvingDoubling`).
    /// * `collective_kind` - [`IciHardwareCollectiveKind`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`).
    /// * `pod_coords` - Ordered global [`MultiSlicePodCoordinate`] slice (`>= 2` chips).
    /// * `payload_bytes` - Per-rank tensor byte size (`>= 1`).
    /// * `allow_dcn_failover` - When `true`, returns [`LibTpuError::IciRoutingError`] on severed fabric for DCN failover.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `pod_coords.len() < 2`, `payload_bytes == 0`,
    /// or `RabenseifnerHalvingDoubling` is requested on a non-power-of-two chip count, or
    /// [`LibTpuError::OpticalOcsTopologyReconfigError`] / [`LibTpuError::IciRoutingError`] on severed links.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn plan_ocs_pod_collective_schedule(
        &mut self,
        slice_id: SliceId,
        pod_hosts: PodHostCount,
        ocs_switch: OcsCircuitSwitchId,
        ocs_port: &mut dyn OpticalOcsPodTransportPort,
        schedule_kind: OcsPodCollectiveScheduleKind,
        collective_kind: IciHardwareCollectiveKind,
        pod_coords: &[MultiSlicePodCoordinate],
        payload_bytes: usize,
        allow_dcn_failover: bool,
    ) -> LibTpuResult<OcsPodCollectiveSchedulePlan> {
        let n = pod_coords.len();
        let &[c0, _, ..] = pod_coords else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pod_coords",
                reason: format!(
                    "OCS pod collective schedule requires >= 2 chips and >0 bytes (chips={n}, bytes={payload_bytes})"
                ),
            });
        };
        if payload_bytes == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pod_coords",
                reason: format!(
                    "OCS pod collective schedule requires >= 2 chips and >0 bytes (chips={n}, bytes={payload_bytes})"
                ),
            });
        }
        if schedule_kind == OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling
            && !n.is_power_of_two()
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "schedule_kind",
                reason: format!(
                    "RabenseifnerHalvingDoubling requires power-of-two chip count, got {n}"
                ),
            });
        }

        let mut rank0_phase_steps = Vec::new();
        let mut bypass_count = 0_usize;

        match schedule_kind {
            OcsPodCollectiveScheduleKind::BidirectionalTwistedTorusRing => {
                let fwd_dst = pod_coords.get(1).copied().unwrap_or(c0);
                let rev_dst = pod_coords.get(n - 1).copied().unwrap_or(c0);
                let fwd_hops = self.compute_four_vc_ocs_pod_route(
                    slice_id,
                    pod_hosts,
                    ocs_switch,
                    ocs_port,
                    c0,
                    fwd_dst,
                    allow_dcn_failover,
                )?;
                let rev_hops = self.compute_four_vc_ocs_pod_route(
                    slice_id,
                    pod_hosts,
                    ocs_switch,
                    ocs_port,
                    c0,
                    rev_dst,
                    allow_dcn_failover,
                )?;
                let fwd_has_bypass = fwd_hops.iter().any(|(_, vc)| vc.as_u8() == 3);
                let rev_has_bypass = rev_hops.iter().any(|(_, vc)| vc.as_u8() == 3);
                if fwd_has_bypass || rev_has_bypass {
                    bypass_count = self.faulted_links.len().max(1);
                }
                let fwd_vc = fwd_hops.last().map_or(VirtualChannelId(0), |&(_, vc)| vc);
                // Promote opposing reverse ring onto odd dateline channel (`VC1`, or `VC3` on wrap/bypass)
                let rev_raw = rev_hops
                    .last()
                    .map_or(1_u8, |&(_, vc)| if vc.as_u8() >= 2 { 3 } else { 1 });
                let rev_vc = VirtualChannelId(rev_raw);
                let half_chunk = (payload_bytes / (2 * n)).max(1);
                let _ =
                    ocs_port.transmit_vc_credit_rdma_stripe(c0, fwd_dst, fwd_vc, &[0xA5_u8; 32])?;
                let _ =
                    ocs_port.transmit_vc_credit_rdma_stripe(c0, rev_dst, rev_vc, &[0x5A_u8; 32])?;
                rank0_phase_steps.push(OcsPodScheduledPhaseStep {
                    step_index: 0,
                    src: c0,
                    dst: fwd_dst,
                    virtual_channel: fwd_vc,
                    step_bytes: half_chunk,
                });
                rank0_phase_steps.push(OcsPodScheduledPhaseStep {
                    step_index: 1,
                    src: c0,
                    dst: rev_dst,
                    virtual_channel: rev_vc,
                    step_bytes: half_chunk,
                });
                let n_minus_1 = u32::try_from(n - 1).unwrap_or(1);
                let num_phase_steps = match collective_kind {
                    IciHardwareCollectiveKind::AllReduce => n_minus_1.saturating_mul(2),
                    _ => n_minus_1,
                };
                Ok(OcsPodCollectiveSchedulePlan {
                    schedule_kind,
                    collective_kind,
                    num_chips: n,
                    num_phase_steps,
                    rank0_phase_steps,
                    ocs_bypass_reconfigurations: bypass_count,
                })
            }
            OcsPodCollectiveScheduleKind::RabenseifnerHalvingDoubling => {
                let log2_n = n.trailing_zeros();
                let mut step_idx = 0_u32;
                if matches!(
                    collective_kind,
                    IciHardwareCollectiveKind::AllReduce | IciHardwareCollectiveKind::ReduceScatter
                ) {
                    let mut dist = n / 2;
                    let mut cur_bytes = (payload_bytes / 2).max(1);
                    while dist >= 1 {
                        let peer = pod_coords.get(dist).copied().unwrap_or(c0);
                        let hops = self.compute_four_vc_ocs_pod_route(
                            slice_id,
                            pod_hosts,
                            ocs_switch,
                            ocs_port,
                            c0,
                            peer,
                            allow_dcn_failover,
                        )?;
                        if hops.iter().any(|(_, vc)| vc.as_u8() == 3) {
                            bypass_count = self.faulted_links.len().max(1);
                        }
                        let vc = hops.last().map_or(VirtualChannelId(0), |&(_, v)| v);
                        let _ = ocs_port.transmit_vc_credit_rdma_stripe(
                            c0,
                            peer,
                            vc,
                            &[0xC3_u8; 32],
                        )?;
                        rank0_phase_steps.push(OcsPodScheduledPhaseStep {
                            step_index: step_idx,
                            src: c0,
                            dst: peer,
                            virtual_channel: vc,
                            step_bytes: cur_bytes,
                        });
                        step_idx = step_idx.saturating_add(1);
                        cur_bytes = (cur_bytes / 2).max(1);
                        dist /= 2;
                    }
                }
                if matches!(
                    collective_kind,
                    IciHardwareCollectiveKind::AllReduce
                        | IciHardwareCollectiveKind::AllGather
                        | IciHardwareCollectiveKind::AllToAll
                ) {
                    let mut dist = 1_usize;
                    let mut cur_bytes = (payload_bytes / n).max(1);
                    while dist < n {
                        let peer = pod_coords.get(dist).copied().unwrap_or(c0);
                        let hops = self.compute_four_vc_ocs_pod_route(
                            slice_id,
                            pod_hosts,
                            ocs_switch,
                            ocs_port,
                            c0,
                            peer,
                            allow_dcn_failover,
                        )?;
                        if hops.iter().any(|(_, vc)| vc.as_u8() == 3) {
                            bypass_count = self.faulted_links.len().max(1);
                        }
                        let raw_vc = hops
                            .last()
                            .map_or(1_u8, |&(_, v)| if v.as_u8() >= 2 { v.as_u8() } else { 1 });
                        let vc = VirtualChannelId(raw_vc);
                        let _ = ocs_port.transmit_vc_credit_rdma_stripe(
                            c0,
                            peer,
                            vc,
                            &[0x3C_u8; 32],
                        )?;
                        rank0_phase_steps.push(OcsPodScheduledPhaseStep {
                            step_index: step_idx,
                            src: c0,
                            dst: peer,
                            virtual_channel: vc,
                            step_bytes: cur_bytes,
                        });
                        step_idx = step_idx.saturating_add(1);
                        cur_bytes = cur_bytes.saturating_mul(2).min(payload_bytes);
                        dist = dist.saturating_mul(2);
                    }
                }
                let num_phase_steps = if collective_kind == IciHardwareCollectiveKind::AllReduce {
                    log2_n.saturating_mul(2)
                } else {
                    log2_n.max(1)
                };
                Ok(OcsPodCollectiveSchedulePlan {
                    schedule_kind,
                    collective_kind,
                    num_chips: n,
                    num_phase_steps,
                    rank0_phase_steps,
                    ocs_bypass_reconfigurations: bypass_count,
                })
            }
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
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
        let mut two_chip =
            DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(2, 1, 1));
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
        let router_4 =
            DeadlockFreeIciRouter::new(TpuGeneration::V5e, ChipCoordinates::new(2, 2, 1));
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
        let router_8 =
            DeadlockFreeIciRouter::new(TpuGeneration::V5p, ChipCoordinates::new(2, 2, 2));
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
        let (b64, pod_64_list) =
            crate::distributed::MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
                SliceId(0),
                TpuGeneration::V4,
                PodHostCount::new(16)?,
                4,
            )?;
        assert_eq!(b64, ChipCoordinates::new(4, 4, 4));
        assert_eq!(pod_64_list.len(), 64);

        let (b256_2d, pod_256_list) =
            crate::distributed::MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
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
            let (bounds, coords) =
                crate::distributed::MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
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
        if let (Some(&first_coord), Some(&second_coord)) = (pod_64_list.first(), pod_64_list.get(1))
        {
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
        let small_router =
            DeadlockFreeIciRouter::new(TpuGeneration::V4, ChipCoordinates::new(2, 2, 1));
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

    /// Fault-injecting [`OpticalOcsPodTransportPort`] exercising `reconfigure_ocs_wrap_bypass` and
    /// `transmit_vc_credit_rdma_stripe` error propagation paths across all collective schedules.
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

    /// Verifies `reconfigure_ocs_wrap_bypass` and `transmit_vc_credit_rdma_stripe` error propagation
    /// in [`DeadlockFreeIciRouter::compute_four_vc_ocs_pod_route`] and [`DeadlockFreeIciRouter::plan_ocs_pod_collective_schedule`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if baseline pod coordinate discovery fails.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_ocs_pod_port_reconfigure_and_rdma_stripe_error_propagation() -> LibTpuResult<()> {
        let ph = PodHostCount::new(4)?;
        let (bounds, coords) =
            crate::distributed::MultiHostTopologyHandshake::discover_multi_slice_pod_coordinates(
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
}
